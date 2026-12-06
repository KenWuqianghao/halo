"""Generate Gemma recurrence rules and compare their dates with the reference."""

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, set_seed

from competition.calendar_recurrence.score import score_rule
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

_RECIPE = Path(__file__).with_name("train.yaml")
_ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


def _generate(model, tokenizer, device, prompts, max_tokens: int) -> list[str]:
    inputs = tokenizer.apply_chat_template(
        prompts,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
        enable_thinking=False,
    ).to(device)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
    return tokenizer.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)


def _score_arc(model, tokenizer, device, batch_size: int) -> dict:
    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", revision=_ARC_REVISION, split="test[:100]")
    correct = 0
    for batch in batched(rows, batch_size):
        prompts = []
        for row in batch:
            choices = row["choices"]
            options = "\n".join(
                f"{label}. {choice}" for label, choice in zip(choices["label"], choices["text"], strict=True)
            )
            prompt = row["question"] + "\n" + options + "\nReturn only the label of the correct choice."
            prompts.append([{"role": "user", "content": prompt}])
        responses = _generate(model, tokenizer, device, prompts, max_tokens=8)
        correct += sum(
            response.strip().rstrip(".") == row["answerKey"] for row, response in zip(batch, responses, strict=True)
        )
    return {"revision": _ARC_REVISION, "correct": correct, "total": len(rows)}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local JSONL path or Hugging Face dataset ID")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--data-revision")
    parser.add_argument("--adapter", help="Local adapter directory or Hugging Face model ID")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arc", action="store_true", help="Also run the frozen ARC-Challenge regression check")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if Path(args.data).is_file():
        rows = load_dataset("json", data_files={args.split: args.data}, split=args.split)
    else:
        rows = load_dataset(args.data, split=args.split, revision=args.data_revision)
    if not rows:
        parser.error("Evaluation needs at least one schedule.")

    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
    model_id, revision = recipe["model_name_or_path"], recipe["model_revision"]
    configure_float32_matmul_precision()
    device = torch.device("cuda:0")
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = auto_load_model(
        model_id,
        revision=revision,
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation=recipe["attn_implementation"],
    )
    finalize_loaded_model(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    correct = Counter()
    totals = Counter()
    details = []
    for batch in batched(rows, args.batch_size):
        prompts = [row["prompt"] for row in batch]
        responses = _generate(model, tokenizer, device, prompts, max_tokens=96)
        for row, response in zip(batch, responses, strict=True):
            match = score_rule(response, row["start"], row["dates"])
            family = row["family"]
            correct[family] += match
            totals[family] += 1
            details.append({"family": family, "response": response, "correct": match})
    metrics = {
        "correct": sum(correct.values()),
        "total": sum(totals.values()),
        "by_family": {name: {"correct": correct[name], "total": total} for name, total in totals.items()},
        "model": model_id,
        "model_revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "data": args.data,
        "data_revision": args.data_revision,
        "split": args.split,
        "batch_size": args.batch_size,
        "seed": args.seed,
    }
    if args.arc:
        metrics["arc_challenge"] = _score_arc(model, tokenizer, device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"metrics": metrics, "predictions": details}, output, indent=2)
        output.write("\n")
    print(json.dumps(metrics))  # noqa: T201  # Emit the same summary in job logs.


if __name__ == "__main__":
    main()
