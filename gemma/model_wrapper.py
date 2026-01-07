"""
Adapted from CAA/llama_wrapper.py, modified for local Gemma-2-2B.
"""

import torch as t
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Tuple, Optional

LOCAL_GEMMA_PATH = "/root/autodl-pvt/zhuxu/BiPO/gemma-2-2b"


class AttnWrapper(t.nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
        self.activations = None

    def forward(self, *args, **kwargs):
        output = self.attn(*args, **kwargs)
        self.activations = output[0]
        return output


class BlockOutputWrapper(t.nn.Module):
    def __init__(self, block, unembed_matrix, norm, tokenizer):
        super().__init__()
        self.block = block
        self.unembed_matrix = unembed_matrix
        self.norm = norm
        self.tokenizer = tokenizer
        self.block.self_attn = AttnWrapper(self.block.self_attn)
        self.post_attention_layernorm = self.block.post_attention_layernorm

        self.activations = None
        self.add_activations = None
        self.save_internal_decodings = False

        # Unused for inference, but kept for compatibility
        self.attn_out_unembedded = None
        self.intermediate_resid_unembedded = None
        self.mlp_out_unembedded = None
        self.block_out_unembedded = None
        self.calc_dot_product_with = None
        self.dot_products = []

    def forward(self, *args, **kwargs):
        output = self.block(*args, **kwargs)
        self.activations = output[0]
        if self.add_activations is not None:
            output = (output[0] + self.add_activations,) + output[1:]
        return output

    def add(self, activations, do_projection=False):
        self.add_activations = activations

    def reset(self):
        self.add_activations = None
        self.activations = None
        if hasattr(self.block.self_attn, 'activations'):
            self.block.self_attn.activations = None


class ModelWrapper:
    def __init__(self, hf_token=None, system_prompt="", model_name_or_path=None):
        self.device = "cuda" if t.cuda.is_available() else "cpu"
        self.model_path = LOCAL_GEMMA_PATH

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        #  Use float32 to avoid min_dtype overflow in Gemma2
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=t.float32,  #avoids "cannot be converted to type at::Half"
            low_cpu_mem_usage=True,
        )
        self.model.to(self.device)
        self.model.eval()

        # Wrap layers
        for i, layer in enumerate(self.model.model.layers):
            self.model.model.layers[i] = BlockOutputWrapper(
                layer, self.model.lm_head, self.model.model.norm, self.tokenizer
            )

    def _build_gemma_prompt(self, history: Tuple[str, Optional[str]]) -> str:
        messages = []
        for user_msg, model_msg in history:
            messages.append({"role": "user", "content": user_msg})
            if model_msg is not None:
                messages.append({"role": "model", "content": model_msg})
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def generate_text_with_conversation_history(
        self, history: Tuple[str, Optional[str]], max_new_tokens=50
    ) -> str:
        prompt = self._build_gemma_prompt(history)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with t.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=False)

    def generate_text_do_sample_with_conversation_history(
        self, history: Tuple[str, Optional[str]], max_new_tokens=50
    ) -> str:
        prompt = self._build_gemma_prompt(history)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with t.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=2.0,
                top_p=1.0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=False)

    def set_save_internal_decodings(self, value: bool):
        for layer in self.model.model.layers:
            layer.save_internal_decodings = value

    def get_last_activations(self, layer):
        return self.model.model.layers[layer].activations

    def set_add_activations(self, layer, activations, do_projection=False):
        self.model.model.layers[layer].add(activations, do_projection)

    def reset_all(self):
        for layer in self.model.model.layers:
            layer.reset()