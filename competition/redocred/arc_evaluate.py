"""Run the Re-DocRED ARC guard with the model runtime in the Halo image."""

import json
import logging
from hashlib import sha256

import torch

from competition.redocred import arc_guard
from competition.redocred import evaluate as redocred


def _summarize(results: list[dict]) -> dict:
    correct = sum(row["correct"] for row in results)
    return {
        "count": len(results),
        "correct": correct,
        "accuracy": correct / len(results),
        "ties": sum(row["tied"] for row in results),
    }


def _paired(base: list[dict], adapter: list[dict]) -> dict:
    counts = {"both_correct": 0, "adapter_only": 0, "base_only": 0, "both_wrong": 0}
    for left, right in zip(base, adapter, strict=True):
        if left["id"] != right["id"]:
            raise ValueError("ARC reports do not share the same question order")
        outcome = {
            (True, True): "both_correct",
            (False, True): "adapter_only",
            (True, False): "base_only",
            (False, False): "both_wrong",
        }[left["correct"], right["correct"]]
        counts[outcome] += 1
    counts["net_correct_delta"] = counts["adapter_only"] - counts["base_only"]
    return counts


def main() -> None:
    args = arc_guard.parse_args()
    cases, data = arc_guard.load_cases(args.source)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if redocred.FINAL != arc_guard.FINAL:
        raise RuntimeError("The relation evaluator and ARC guard must use the same Harmony final-channel marker")
    identity = redocred.adapter_identity(args.adapter) if args.adapter else None
    model, tokenizer = redocred.load_model_and_tokenizer()
    model.eval()
    prompts = [
        arc_guard.build_final_context(tokenizer, redocred.render_prompt(tokenizer, case.messages)) for case in cases
    ]
    option_ids = [arc_guard.choice_token_ids(tokenizer, case.labels) for case in cases]
    data["prompt_tokens_sha256"] = arc_guard.json_sha256(prompts)
    data["choice_tokens_sha256"] = arc_guard.json_sha256(option_ids)
    data["chat_template_sha256"] = sha256(tokenizer.chat_template.encode()).hexdigest()
    data["choices"] = sum(map(len, option_ids))
    model_info = {
        "id": redocred.MODEL_ID,
        "revision": redocred.MODEL_REVISION,
        "reasoning_effort": redocred.REASONING_EFFORT,
        "attention": model.config._attn_implementation,
        "gpu": torch.cuda.get_device_name(model.device),
    }
    base = arc_guard.evaluate(model, tokenizer, cases, prompts, option_ids, batch_size=args.batch_size)
    post = None
    if identity is not None:
        model = redocred.load_adapter(model, "arc-paired", identity).eval()
        post = arc_guard.evaluate(model, tokenizer, cases, prompts, option_ids, batch_size=args.batch_size)
    report = {
        "data": data,
        "model": model_info,
        "adapter": identity,
        "scoring": {
            "batch_size": args.batch_size,
            "method": "rank displayed one-token labels by conditional next-token logits after Harmony final header",
            "tie_break": "first displayed option in official order",
        },
        "metrics": {
            "base": _summarize(base),
            "adapter": _summarize(post) if post is not None else None,
            "paired": _paired(base, post) if post is not None else None,
        },
        "cases": {"base": base, "adapter": post},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
