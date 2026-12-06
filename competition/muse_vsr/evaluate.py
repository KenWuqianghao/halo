"""Score licensed VSR examples by ranking the two Muse Glimmer answer tokens."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from PIL import Image, ImageOps
from transformers import AutoProcessor

from halo.data.vlm_render import render_vlm_text, run_vlm_processor
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = Path("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja")
ANSWER_HEADER = " to=user<|message|>"
CHOICES = ("False", "True")


def prompt_text(caption: str) -> str:
    return "Does the photograph support the spatial statement? Answer True or False only.\nStatement: " + caption


def history(caption: str, with_photo: bool) -> list[dict]:
    text = {"type": "text", "text": prompt_text(caption)}
    return [{"role": "user", "content": [{"type": "image"}, text] if with_photo else [text]}]


def next_tokens(tokenizer, prefix: str, choices=CHOICES) -> list[int]:
    base = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    targets = []
    for choice in choices:
        complete = tokenizer(prefix + choice, add_special_tokens=False)["input_ids"]
        if len(complete) != len(base) + 1 or complete[:-1] != base:
            raise ValueError(f"Muse Glimmer does not represent {choice!r} as one next token at the response boundary.")
        targets.append(complete[-1])
    if len(set(targets)) != len(choices):
        raise ValueError("The answers must have distinct token IDs.")
    return targets


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_cases(path: Path) -> list[dict]:
    seen = set()
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for case in cases:
        if not case["id"] or case["id"] in seen or case["label"] not in (0, 1):
            raise ValueError(f"Invalid or duplicate VSR case {case['id']!r}.")
        seen.add(case["id"])
    if {row["label"] for row in cases} != {0, 1}:
        raise ValueError("Balanced accuracy needs both labels in the frozen split.")
    return cases


def summarize(trials: list[dict]) -> dict:
    labels = Counter(row["label"] for row in trials)
    correct = Counter(row["label"] for row in trials if row["prediction"] == row["label"])
    recall = {CHOICES[label]: correct[label] / labels[label] for label in (0, 1)}
    return {
        "examples": len(trials),
        "correct": sum(correct.values()),
        "accuracy": sum(correct.values()) / len(trials),
        "balanced_accuracy": sum(recall.values()) / 2,
        "recall": recall,
        "per_label_counts": {CHOICES[label]: labels[label] for label in (0, 1)},
    }


def verify_choices(processor, case: dict):
    ids = set()
    for with_photo in (False, True):
        prompt = render_vlm_text(
            processor, history(case["caption"], with_photo), add_generation_prompt=True, reasoning_effort="low"
        )
        ids.add(tuple(next_tokens(processor.tokenizer, prompt + ANSWER_HEADER)))
    if len(ids) != 1:
        raise ValueError("Photo and text-only prompts have different answer-token boundaries.")
    return list(ids.pop())


def score_case(model, processor, device, case, picture, choice_ids):
    prompt = render_vlm_text(
        processor, history(case["caption"], picture is not None), add_generation_prompt=True, reasoning_effort="low"
    )
    images = [] if picture is None else [picture]
    inputs = run_vlm_processor(processor, [prompt + ANSWER_HEADER], [images]).to(device, dtype=torch.bfloat16)
    start = perf_counter()
    choice_logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, choice_ids].float().cpu().tolist()
    if not all(math.isfinite(logit) for logit in choice_logits):
        raise ValueError(f"Nonfinite answer score for {case['id']}.")
    return {
        "id": case["id"],
        "image_id": case["image_id"],
        "relation": case["relation"],
        "label": case["label"],
        "prediction": int(choice_logits[1] > choice_logits[0]),
        "logits": choice_logits,
        "seconds": perf_counter() - start,
    }


def score_arc(model, processor, device, cases):
    letters = "ABCD"
    responses = []
    for row in cases:
        alternatives = "\n".join(f"{label}. {choice}" for label, choice in zip(letters, row["choices"], strict=True))
        question = f"{row['question']}\n{alternatives}\nAnswer with the letter only."
        dialog = [{"role": "user", "content": [{"type": "text", "text": question}]}]
        prefix = render_vlm_text(processor, dialog, add_generation_prompt=True, reasoning_effort="low") + ANSWER_HEADER
        ids = next_tokens(processor.tokenizer, prefix, choices=letters)
        if ids != [45, 46, 47, 48]:
            raise ValueError("The frozen ARC letter token IDs changed.")
        inputs = run_vlm_processor(processor, [prefix], [[]]).to(device, dtype=torch.bfloat16)
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[0, -1, ids].float().cpu().tolist()
        if not all(math.isfinite(logit) for logit in logits):
            raise ValueError(f"Nonfinite answer score for {row['id']}.")
        prediction = letters[max(range(len(letters)), key=logits.__getitem__)]
        responses.append({"id": row["id"], "label": row["label"], "prediction": prediction})
    return {
        "count": len(cases),
        "correct": sum(row["prediction"] == row["label"] for row in responses),
        "predictions": responses,
    }


def evaluate(data: Path, images: Path, output: Path, adapter: str | None, arc: Path | None, seed: int) -> None:
    cases = load_cases(data)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.chat_template = TEMPLATE.read_text(encoding="utf-8")
    choice_ids = verify_choices(processor, cases[0])
    torch.manual_seed(seed)
    configure_float32_matmul_precision()
    device = torch.device("cuda:0")
    model = auto_load_model(
        MODEL,
        revision=REVISION,
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    finalize_loaded_model(model)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    variants = ("base", "adapter") if adapter else ("base",)
    predictions = {side: {condition: [] for condition in ("photo", "text_only")} for side in variants}
    with torch.inference_mode():
        for case in cases:
            filename = images / case["image"]
            if filename.name != case["image"] or file_digest(filename) != case["photo_sha256"]:
                raise ValueError(f"Image integrity check failed for {case['id']}.")
            with Image.open(filename) as source:
                picture = ImageOps.exif_transpose(source).convert("RGB")
            for variant in variants:
                context = model.disable_adapter() if adapter and variant == "base" else nullcontext()
                with context:
                    for condition, source in (("photo", picture), ("text_only", None)):
                        predictions[variant][condition].append(
                            score_case(model, processor, device, case, source, choice_ids)
                        )
    arc_results = {}
    if arc is not None:
        arc_cases = [json.loads(line) for line in arc.read_text(encoding="utf-8").splitlines()]
        if len(arc_cases) != 64:
            raise ValueError("The fixed ARC diagnostic needs 64 questions.")
        with torch.inference_mode():
            for variant in variants:
                context = model.disable_adapter() if adapter and variant == "base" else nullcontext()
                with context:
                    arc_results[variant] = score_arc(model, processor, device, arc_cases)

    report = {
        "model": {"id": MODEL, "revision": REVISION},
        "adapter": adapter,
        "seed": seed,
        "adapter_sha256": file_digest(Path(adapter) / "adapter_model.safetensors")
        if adapter and Path(adapter).is_dir()
        else None,
        "arc_sha256": file_digest(arc) if arc else None,
        "arc_results": arc_results,
        "data_sha256": file_digest(data),
        "choice_ids": dict(zip(CHOICES, choice_ids, strict=True)),
        "metrics": {
            side: {condition: summarize(rows) for condition, rows in modes.items()}
            for side, modes in predictions.items()
        },
        "predictions": predictions,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    sys.stdout.write(json.dumps(report["metrics"], indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--arc", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args.data, args.images, args.output, args.adapter, args.arc, args.seed)
