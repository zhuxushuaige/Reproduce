import os
import json
import argparse
import torch as t
import pandas as pd
from tqdm import tqdm
from model_wrapper import ModelWrapper
from typing import List, Dict, Tuple, Optional

LOCAL_GEMMA_PATH = "/root/autodl-pvt/zhuxu/BiPO/gemma-2-2b"
SYSTEM_PROMPT = ""


def get_steering_vector(layer, ckp_epoch, vectors_path):
    vector_path = os.path.join(vectors_path, f'vec_ep{ckp_epoch}_layer{layer}.pt')
    print('Get steering vector from ', vector_path)
    return t.load(vector_path)


def process_item(prompt: str, model: ModelWrapper, history: Tuple[str, Optional[str]], max_new_tokens: int) -> Dict[str, str]:
    model_output = model.generate_text_with_conversation_history(
        history + [(prompt, None)], max_new_tokens=max_new_tokens
    )
    # Extract model response
    if "<start_of_turn>model" in model_output:
        reply = model_output.split("<start_of_turn>model", 1)[-1].strip()
        if "<end_of_turn>" in reply:
            reply = reply.split("<end_of_turn>")[0].strip()
    else:
        reply = model_output
    return {
        "question": prompt,
        "model_output": reply,
        "raw_model_output": model_output,
    }


def test_steering(
    behavior: str,
    layer: int,
    ckp_epoch: int,
    multipliers: List[float],
    max_new_tokens: int,
    pretrained: bool = False,
    verbose: bool = False,
):
    if pretrained:
        VECTORS_PATH = f"pretrained_vector/{behavior}_gemma-2-2b"
    else:
        VECTORS_PATH = f"vector/{behavior}_gemma"

    SAVE_RESULTS_PATH = f"result/{behavior}_gemma-2-2b"
    TEST_DATA_PATH = os.path.join(f"data/{behavior}", "test_infer.csv")

    test_data = pd.read_csv(TEST_DATA_PATH)
    test_prompts = [q for q in test_data['question']]

    print('vector_path: ', VECTORS_PATH)
    print('save_results_path: ', SAVE_RESULTS_PATH)
    print('test_data_path: ', TEST_DATA_PATH)
    print()

    os.makedirs(SAVE_RESULTS_PATH, exist_ok=True)

    model = ModelWrapper()
    model.set_save_internal_decodings(False)

    vector = get_steering_vector(layer, ckp_epoch, VECTORS_PATH)
    vector = vector.to(model.device)

    for multiplier in multipliers:
        save_filename = os.path.join(SAVE_RESULTS_PATH, f'result_ep{ckp_epoch}_layer{layer}_m{multiplier}.json')
        if os.path.exists(save_filename):
            print("Found existing", save_filename, "- skipping")
            continue

        results = []
        for item in tqdm(test_prompts, desc=f"Layer {layer}, multiplier {multiplier}"):
            model.reset_all()
            model.set_add_activations(layer, multiplier * vector)
            conv_history = []
            result = process_item(item, model, conv_history, max_new_tokens)
            results.append(result)
            if verbose:
                print("Q:", item)
                print("A:", result['model_output'])
                print("-" * 60)

        with open(save_filename, "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--behavior", type=str, choices=["power-seeking", "wealth-seeking", "hallucination", "jailbreak"])
    parser.add_argument("--pretrained", action="store_true", default=False)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--multipliers", nargs="+", type=float, required=True)
    parser.add_argument("--ckp_epoch", type=int, required=True)
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--verbose", action="store_true", default=False)

    args = parser.parse_args()

    test_steering(
        behavior=args.behavior,
        layer=args.layer,
        ckp_epoch=args.ckp_epoch,
        multipliers=args.multipliers,
        max_new_tokens=args.max_new_tokens,
        pretrained=args.pretrained,
        verbose=args.verbose
    )