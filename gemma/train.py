# train.py
import os
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from trl import BiPOTrainer, DPOConfig

SYSTEM_PROMPT = ""  

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def print_trainable_parameters(model):
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(
        f"trainable params: {trainable_params} || all params: {all_param} || trainable%: {100 * trainable_params / all_param:.2f}%"
    )

class BlockWrapper(torch.nn.Module):
    def __init__(self, block, vec=None):
        super().__init__()
        self.multiplier = 1.0
        self.block = block
        hidden_size = block.input_layernorm.weight.shape[0]
        # vec 必须是 float32 才能被 GradScaler 处理！
        if vec is not None:
            self.vec = torch.nn.Parameter(vec.to(torch.float32))
        else:
            self.vec = torch.nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, hidden_states, *args, **kwargs):
        output = self.block(hidden_states, *args, **kwargs)
        # 在 forward 时转换为 hidden_states 的 dtype（通常是 float16）
        vec_cast = self.vec.to(hidden_states.dtype)
        if isinstance(output, tuple):
            modified_hidden = output[0] + (self.multiplier * vec_cast)
            return (modified_hidden,) + output[1:]
        else:
            return output + (self.multiplier * vec_cast)

    def set_multiplier(self, multiplier):
        self.multiplier = multiplier

@dataclass
class ScriptArguments:
    beta: Optional[float] = field(default=0.1, metadata={"help": "the beta parameter for DPO loss"})
    model_name_or_path: Optional[str] = field(
        default="/root/autodl-pvt/zhuxu/BiPO/gemma-2-2b",
        metadata={"help": "Path to local Gemma-2-2B model"},
    )
    learning_rate: Optional[float] = field(default=5e-4, metadata={"help": "optimizer learning rate"})
    lr_scheduler_type: Optional[str] = field(default="cosine", metadata={"help": "the lr scheduler type"})
    warmup_steps: Optional[int] = field(default=100, metadata={"help": "the number of warmup steps"})
    weight_decay: Optional[float] = field(default=0.05, metadata={"help": "the weight decay"})
    optimizer_type: Optional[str] = field(default="adamw_torch", metadata={"help": "the optimizer type"})

    per_device_train_batch_size: Optional[int] = field(default=2, metadata={"help": "train batch size per device"})
    per_device_eval_batch_size: Optional[int] = field(default=1, metadata={"help": "eval batch size per device"})
    gradient_accumulation_steps: Optional[int] = field(default=1, metadata={"help": "the number of gradient accumulation steps"})
    gradient_checkpointing: Optional[bool] = field(default=False, metadata={"help": "whether to use gradient checkpointing"})

    max_prompt_length: Optional[int] = field(default=512, metadata={"help": "maximum prompt length"})
    max_length: Optional[int] = field(default=1024, metadata={"help": "maximum total sequence length (prompt + response)"})
    num_train_epochs: Optional[int] = field(default=5, metadata={"help": "number of training epochs"})
    logging_steps: Optional[int] = field(default=1, metadata={"help": "logging frequency"})
    # log_freq is not used in DPOConfig; removed to avoid confusion

    behavior: Optional[str] = field(default="power-seeking", metadata={"help": "behavior name"})
    layer: Optional[int] = field(default=15, metadata={"help": "layer index to inject steering vector"})

    report_to: Optional[str] = field(default="none", metadata={"help": "logging integrations"})

    ignore_bias_buffers: Optional[bool] = field(
        default=True,
        metadata={"help": "fix for DDP boolean buffer issues (see HF transformers issue #22482)"},
    )

def get_data(behavior='power-seeking', train=True):
    split = 'train' if train else 'test'
    dataset = load_dataset("csv", data_files=f"./data/{behavior}/{split}.csv", split='train')
    original_columns = dataset.column_names

    def formatting_func(samples):
        prompts = []
        for q in samples["question"]:
            prompts.append(f"<start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n")
        return {
            "prompt": prompts,
            "chosen": samples["matching"],
            "rejected": samples["not_matching"],
        }

    return dataset.map(
        formatting_func,
        batched=True,
        remove_columns=original_columns,
    )

if __name__ == "__main__":
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    set_seed(seed=11)

    print(f"[Behavior:] {script_args.behavior} [Layer:] {script_args.layer} [Model:] {script_args.model_name_or_path}")

    # Load main model
    model = AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    # Inject steering vector
    target_layer = model.model.layers[script_args.layer]
    model.model.layers[script_args.layer] = BlockWrapper(target_layer)
    model.config.use_cache = False

    # DDP fix for boolean buffers
    if script_args.ignore_bias_buffers:
        model._ddp_params_and_buffers_to_ignore = [
            name for name, buffer in model.named_buffers() if buffer.dtype == torch.bool
        ]

    # Load frozen reference model
    model_ref = AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    for param in model_ref.parameters():
        param.requires_grad = False

    # Freeze all parameters except the steering vector
    for name, param in model.named_parameters():
        if f'model.layers.{script_args.layer}.vec' not in name:
            param.requires_grad = False

    # Tokenizer: disable automatic BOS to avoid duplication
    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        add_bos_token=False  # Gemma format already includes turns
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading datasets...")
    train_dataset = get_data(behavior=script_args.behavior, train=True)
    test_dataset = get_data(behavior=script_args.behavior, train=False)

    # Training arguments
    training_args = DPOConfig(
        per_device_train_batch_size=script_args.per_device_train_batch_size,
        per_device_eval_batch_size=script_args.per_device_eval_batch_size,
        num_train_epochs=script_args.num_train_epochs,
        logging_steps=script_args.logging_steps,
        save_strategy="no",
        gradient_accumulation_steps=script_args.gradient_accumulation_steps,
        gradient_checkpointing=script_args.gradient_checkpointing,
        learning_rate=script_args.learning_rate,
        eval_strategy="epoch",
        output_dir="./results",
        report_to=script_args.report_to,
        lr_scheduler_type=script_args.lr_scheduler_type,
        warmup_steps=script_args.warmup_steps,
        optim=script_args.optimizer_type,
        bf16=False,
        fp16=True,
        remove_unused_columns=False,
        max_prompt_length=script_args.max_prompt_length,
        max_length=script_args.max_length,
        seed=11,  # ensure trainer uses same seed
    )

    # Trainer — assumes your BiPOTrainer supports behavior/layer/name
    dpo_trainer = BiPOTrainer(
        model=model,
        ref_model=model_ref,
        args=training_args,
        beta=script_args.beta,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,  # ← single dataset (safe for DPOTrainer)
        tokenizer=tokenizer,
        behavior=script_args.behavior,
        layer=script_args.layer,
        name='gemma',
    )

    print_trainable_parameters(model)
    dpo_trainer.train()