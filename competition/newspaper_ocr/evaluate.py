"""Evaluate the pinned Nemotron model or a Halo adapter on An Gaodhal."""

import argparse
import json
from itertools import batched
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, GenerationConfig, set_seed

from competition.newspaper_ocr.prepare import messages, sha256
from competition.newspaper_ocr.score import corrected_line, metrics
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config

_RECIPE = Path(__file__).with_name("train.yaml")
_ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


def _generate(model, tokenizer, prompts, limit: int) -> list[str]:
    inputs = tokenizer.apply_chat_template(
        prompts,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(model.device)
    generation = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        eos_token_id=[model.generation_config.eos_token_id, tokenizer.eos_token_id],
        pad_token_id=tokenizer.pad_token_id,
    )
    output = model.generate(**inputs, generation_config=generation)
    return tokenizer.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)


def _arc(model, tokenizer, batch_size: int) -> dict:
    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", revision=_ARC_REVISION, split="test[:100]")
    correct = 0
    for batch in batched(rows, batch_size):
        prompts = []
        for row in batch:
            choices = row["choices"]
            options = "\n".join(
                f"{label}. {text}" for label, text in zip(choices["label"], choices["text"], strict=True)
            )
            content = row["question"] + "\n" + options + "\nReturn only the label of the correct choice."
            prompts.append([{"role": "user", "content": content}])
        predictions = _generate(model, tokenizer, prompts, 8)
        correct += sum(
            answer.strip().rstrip(".") == row["answerKey"] for row, answer in zip(batch, predictions, strict=True)
        )
    return {"correct": correct, "total": len(rows), "revision": _ARC_REVISION}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}.")
    with args.data.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if not rows:
        parser.error("Evaluation requires at least one line.")

    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
    model_id, revision = recipe["model_name_or_path"], recipe["model_revision"]
    configure_float32_matmul_precision()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, padding_side="left", pad_token=recipe["pad_token"]
    )
    config = resolve_build_config(model_id, revision=revision, trust_remote_code=False)
    attention = apply_family_patches(config, recipe["attn_implementation"])
    model = auto_load_model(
        model_id,
        revision=revision,
        config=config,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        attn_implementation=attention,
    )
    finalize_loaded_model(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    order = sorted(range(len(rows)), key=lambda index: len(rows[index]["ocr"]))
    outputs = [""] * len(rows)
    for group in batched(order, args.batch_size):
        predictions = _generate(model, tokenizer, [messages(rows[index]["ocr"]) for index in group], 160)
        for index, response in zip(group, predictions, strict=True):
            outputs[index] = response
    replies = [corrected_line(row["ocr"], response) for row, response in zip(rows, outputs, strict=True)]
    scores = metrics(rows, replies)
    if args.arc:
        scores["arc_challenge"] = _arc(model, tokenizer, args.batch_size)
    result = {
        "model": model_id,
        "model_revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "data_sha256": sha256(args.data),
        "metrics": scores,
        "raw_ocr": metrics(rows, [row["ocr"] for row in rows]),
        "predictions": [
            {"id": row["id"], "response": raw, "corrected": text}
            for row, raw, text in zip(rows, outputs, replies, strict=True)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
        target.write("\n")
    temporary.rename(args.output)
    print(json.dumps({"seed": args.seed, "adapter": bool(args.adapter), "metrics": scores}))  # noqa: T201


if __name__ == "__main__":
    main()
