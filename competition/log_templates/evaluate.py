"""Evaluate Inkling 2 Mini on the frozen log-template data."""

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

from competition.log_templates.cases import mask_patterns, score_template, validate_eval_rows
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config

_RECIPE = Path(__file__).with_name("train.yaml")
_ANSWER_PREFIX = "<|message_model|><|content_text|>"
_ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


def _generate(model, tokenizer, device, conversations, limit: int) -> list[str]:
    prompts = [
        tokenizer.apply_chat_template(conversation, tokenize=False, reasoning_effort="none") + _ANSWER_PREFIX
        for conversation in conversations
    ]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=limit)
    return tokenizer.batch_decode(outputs[:, inputs.input_ids.size(1) :], skip_special_tokens=True)


def _score_arc(model, tokenizer, device, batch_size: int) -> dict:
    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", revision=_ARC_REVISION, split="test[:100]")
    correct = 0
    for batch in batched(rows, batch_size):
        conversations = []
        for row in batch:
            options = "\n".join(
                f"{label}. {answer}"
                for label, answer in zip(row["choices"]["label"], row["choices"]["text"], strict=True)
            )
            content = row["question"] + "\n" + options + "\nReturn only the label of the correct choice."
            conversations.append([{"role": "user", "content": content}])
        answers = _generate(model, tokenizer, device, conversations, 8)
        correct += sum(
            answer.strip().rstrip(".") == row["answerKey"] for row, answer in zip(batch, answers, strict=True)
        )
    return {"correct": correct, "total": len(rows), "revision": _ARC_REVISION}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local JSONL path or Hub dataset ID")
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data-revision")
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if Path(args.data).is_file():
        with Path(args.data).open(encoding="utf-8") as source:
            rows = [json.loads(line) for line in source]
    else:
        rows = list(load_dataset(args.data, split=args.split, revision=args.data_revision))
    if not rows:
        parser.error("Evaluation needs at least one case.")
    validate_eval_rows(rows)

    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
    model_id, revision = recipe["model_name_or_path"], recipe["model_revision"]
    configure_float32_matmul_precision()
    set_seed(args.seed)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    if tokenizer.decode(tokenizer.encode("<*>", add_special_tokens=False), skip_special_tokens=True) != "<*>":
        raise RuntimeError("The tokenizer must preserve the canonical placeholder in generated output.")
    config = resolve_build_config(model_id, revision=revision, trust_remote_code=False)
    attention = apply_family_patches(config, recipe["attn_implementation"])
    model = auto_load_model(
        model_id,
        revision=revision,
        config=config,
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation=attention,
    )
    finalize_loaded_model(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    by_project = {}
    predictions = []
    for batch in batched(rows, args.batch_size):
        answers = _generate(model, tokenizer, device, [row["prompt"] for row in batch], 72)
        for row, answer in zip(batch, answers, strict=True):
            answer = answer.strip()
            project = "/".join(row["source"].split("/", 2)[:2])
            counts = by_project.setdefault(project, Counter())
            matches, predicted = score_template(row["message"], answer, row["spans"])
            counts.update(
                total=1,
                exact=int(answer == row["expected"]),
                regex_exact=int(mask_patterns(row["message"]) == row["expected"]),
                true_spans=len(row["spans"]),
                correct_spans=matches,
                predicted_spans=predicted,
            )
            predictions.append({"source": row["source"], "response": answer})
    tally = Counter()
    for counts in by_project.values():
        tally.update(counts)
    total_spans = tally["true_spans"] + tally["predicted_spans"]
    metrics = {
        "model": model_id,
        "revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "split": args.split,
        "data": args.data,
        "data_revision": args.data_revision,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "reasoning_effort": "none",
        "counts": dict(tally),
        "span_f1": 2 * tally["correct_spans"] / total_spans if total_spans else 1.0,
        "by_project": by_project,
    }
    if args.arc:
        metrics["arc_challenge"] = _score_arc(model, tokenizer, device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"metrics": metrics, "predictions": predictions}, output, indent=2)
        output.write("\n")
    print(json.dumps(metrics))  # noqa: T201


if __name__ == "__main__":
    main()
