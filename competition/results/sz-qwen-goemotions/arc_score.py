"""Audit strict ARC output and score a disjoint split by answer likelihood."""

import argparse
import json
from itertools import batched
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, set_seed

from competition.goemotions import evaluate
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def prompt(row):
    choices = row["choices"]
    options = "\n".join(f"{label}. {text}" for label, text in zip(choices["label"], choices["text"], strict=True))
    return [
        {
            "role": "user",
            "content": row["question"] + "\n" + options + "\nReturn only the label of the correct choice.",
        }
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter")
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    configure_float32_matmul_precision()
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = auto_load_model(
        MODEL,
        revision=REVISION,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    finalize_loaded_model(model)
    if arguments.adapter:
        model = PeftModel.from_pretrained(model, arguments.adapter)
    model.eval()
    rows = load_dataset(evaluate._ARC_DATASET, "ARC-Challenge", revision=evaluate._ARC_REVISION, split="test[:200]")
    strict = []
    for batch in batched(rows.select(range(100)), 64):
        prompts = [prompt(row) for row in batch]
        replies = evaluate._generate(model, tokenizer, prompts, 8)
        for row, reply in zip(batch, replies, strict=True):
            strict.append(
                {"id": row["id"], "choices": row["choices"]["label"], "gold": row["answerKey"], "response": reply}
            )

    forced = []
    for batch in batched(rows.select(range(100, 200)), 64):
        tokens = tokenizer.apply_chat_template(
            [prompt(row) for row in batch],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            add_generation_prompt=True,
            enable_thinking=False,
        ).to(model.device)
        logits = model(**tokens, logits_to_keep=1, use_cache=False).logits[:, -1].float()
        for row, scores in zip(batch, logits, strict=True):
            labels = row["choices"]["label"]
            encoded = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
            if any(len(piece) != 1 for piece in encoded):
                raise ValueError("ARC label is not a single continuation token.")
            choice_scores = scores[[piece[0] for piece in encoded]].log_softmax(dim=0).tolist()
            prediction = max(zip(labels, choice_scores, strict=True), key=lambda pair: pair[1])[0]
            forced.append(
                {
                    "id": row["id"],
                    "gold": row["answerKey"],
                    "prediction": prediction,
                    "label_log_probabilities": dict(zip(labels, choice_scores, strict=True)),
                }
            )
    output = {
        "revision": evaluate._ARC_REVISION,
        "strict_correct": sum(row["response"].strip().rstrip(".") == row["gold"] for row in strict),
        "strict_valid": sum(row["response"].strip().rstrip(".") in row["choices"] for row in strict),
        "forced_correct": sum(row["prediction"] == row["gold"] for row in forced),
        "strict": strict,
        "forced": forced,
    }
    arguments.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
