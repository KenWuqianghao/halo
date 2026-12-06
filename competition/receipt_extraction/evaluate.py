"""Score pinned Gemma 4 receipt extraction with or without the trained adapter."""

import argparse
import hashlib
import json
from collections import Counter
from io import BytesIO
from itertools import batched
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from PIL import Image, ImageOps
from transformers import AutoProcessor, set_seed

from competition.receipt_extraction.labels import PROMPT, compare, parse_output
from halo.data.vlm_render import render_vlm_text, run_vlm_processor
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config

RECIPE = Path(__file__).with_name("train.yaml")
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


def _image(root: Path, row: dict) -> Image.Image:
    path = (root / row["image"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid local image path on receipt {row['id']}.")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image digest mismatch on receipt {row['id']}.")
    with Image.open(BytesIO(content)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def _generate(model, processor, device, histories, images, max_tokens: int) -> list[str]:
    prompts = [
        render_vlm_text(processor, history, add_generation_prompt=True, enable_thinking=False) for history in histories
    ]
    inputs = run_vlm_processor(processor, prompts, images, padding=True).to(device, dtype=torch.bfloat16)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
    return processor.batch_decode(output[:, inputs.input_ids.size(1) :], skip_special_tokens=True)


def _arc(model, processor, device, batch_size: int) -> dict:
    rows = load_dataset("allenai/ai2_arc", "ARC-Challenge", revision=ARC_REVISION, split="test[:100]")
    correct = 0
    for batch in batched(rows, batch_size):
        prompts = []
        for row in batch:
            choices = row["choices"]
            options = "\n".join(
                f"{label}. {choice}" for label, choice in zip(choices["label"], choices["text"], strict=True)
            )
            question = row["question"] + "\n" + options + "\nReturn only the label of the correct choice."
            prompts.append([{"role": "user", "content": question}])
        outputs = _generate(model, processor, device, prompts, [[] for _ in prompts], 8)
        correct += sum(
            output.strip().rstrip(".") == row["answerKey"] for row, output in zip(batch, outputs, strict=True)
        )
    return {"revision": ARC_REVISION, "correct": correct, "total": len(rows)}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    if not rows or any(not row["id"].startswith(args.split + "-") for row in rows):
        parser.error("The evaluation requires prepared rows from the named held-out split.")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        parser.error("The evaluation split must have unique receipt IDs.")

    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    model_id, revision = recipe["model_name_or_path"], recipe["model_revision"]
    configure_float32_matmul_precision()
    set_seed(args.seed)
    device = torch.device("cuda:0")
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, padding_side="left")
    processor.tokenizer.padding_side = "left"
    model_config = resolve_build_config(model_id, revision=revision, trust_remote_code=False)
    attention = apply_family_patches(model_config, recipe["attn_implementation"])
    model = auto_load_model(
        model_id,
        revision=revision,
        config=model_config,
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation=attention,
    )
    finalize_loaded_model(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    request = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    counts = Counter()
    predictions = []
    for batch in batched(rows, args.batch_size):
        images = [[_image(args.data.parent, row)] for row in batch]
        outputs = _generate(model, processor, device, [request] * len(batch), images, 512)
        for row, output in zip(batch, outputs, strict=True):
            score = compare(parse_output(output), row["target"])
            counts.update(score)
            predictions.append({"id": row["id"], "response": output.strip(), "counts": score})
    item_total = counts["reference_items"] + counts["predicted_items"]
    metrics = {
        "model": model_id,
        "model_revision": revision,
        "adapter": args.adapter,
        "adapter_revision": args.adapter_revision,
        "split": args.split,
        "receipts": len(rows),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "counts": counts,
        "item_micro_f1": 2 * counts["correct_items"] / item_total if item_total else 1.0,
    }
    if args.arc:
        metrics["arc_challenge"] = _arc(model, processor, device, args.batch_size)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump({"metrics": metrics, "predictions": predictions}, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(metrics))  # noqa: T201


if __name__ == "__main__":
    main()
