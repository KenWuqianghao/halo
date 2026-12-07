"""Score frozen road sign choices with the pinned Ministral vision-language model."""

import argparse
import json
import logging
import math
from base64 import b64decode
from binascii import Error
from hashlib import file_digest, sha256
from itertools import batched
from pathlib import Path

import halo  # noqa: F401  configure the runtime before modeling imports

# isort: split

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from PIL import Image
from transformers import AutoProcessor

from halo.data.vlm_render import extract_conversation_images, render_vlm_text, run_vlm_processor
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

logger = logging.getLogger(__name__)

MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
LABELS = ("A", "B", "C", "D")
CHOICE_IDS = (1065, 1066, 1067, 1068)
BOUNDARY = "[/INST]"
BOUNDARY_ID = 4
ATTENTION = "sdpa"
ARC_REPO = "allenai/ai2_arc"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_FILE = "ARC-Challenge/test-00000-of-00001.parquet"
ARC_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
ARC_COUNT = 100
ARC_SYSTEM = "You answer multiple-choice science questions."


def load_rows(path: Path, split: str) -> tuple[list[dict], str]:
    """Load a frozen split and verify one reference for each distinct row ID."""
    data = path.read_bytes()
    rows = []
    seen = set()
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        row_id, messages, label = row["id"], row["messages"], row["label"]
        if not isinstance(row_id, str) or not row_id or row_id in seen or row["split"] != split:
            raise ValueError(f"Invalid or duplicate row {row_id!r} for the {split} split.")
        if [turn["role"] for turn in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"Expected one system, user and reference assistant turn for {row_id!r}.")
        if label not in LABELS or messages[-1]["content"] != label:
            raise ValueError(f"Invalid or mismatched reference letter for {row_id!r}.")
        seen.add(row_id)
        rows.append(row)
    if not rows:
        raise ValueError(f"The {split} split is empty.")
    return rows, sha256(data).hexdigest()


def prepare_history(row: dict, *, image_free: bool) -> tuple[list[dict], list[Image.Image]]:
    """Verify the inline image and extract the system/user history without the reference."""
    system, user = row["messages"][:2]
    content = user["content"]
    if len(content) != 2 or sorted(part["type"] for part in content) != ["image", "text"]:
        raise ValueError(f"Expected one image and one text part in row {row['id']!r}.")
    image = next(part for part in content if part["type"] == "image")
    source, _, encoded = image["image"].partition(",")
    if source != "data:image/png;base64":
        raise ValueError(f"Expected an inline PNG in row {row['id']!r}.")
    try:
        pixels = b64decode(encoded, validate=True)
    except Error as error:
        raise ValueError(f"Invalid inline PNG data in row {row['id']!r}.") from error
    if sha256(pixels).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image bytes differ from the manifest in row {row['id']!r}.")

    if image_free:
        content = [part for part in content if part["type"] != "image"]
    else:
        content = [dict(part, image=pixels) if part is image else part for part in content]
    return extract_conversation_images([system, {**user, "content": content}])


def resolve_choice_tokens(tokenizer, prompt: str) -> list[int]:
    """Require each answer option to append one distinct token."""
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = []
    for label in LABELS:
        complete = tokenizer(prompt + label, add_special_tokens=False)["input_ids"]
        if len(complete) != len(prefix) + 1 or complete[:-1] != prefix:
            raise ValueError(f"{label!r} must append as one token at the final Ministral answer boundary.")
        ids.append(complete[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("The answer choices must append distinct token IDs.")
    return ids


def render_prompt(processor, history: list[dict], *, label: str | None = None) -> str:
    """Render and verify a prompt ending immediately before the assistant answer."""
    prompt = render_vlm_text(processor, history, add_generation_prompt=True)
    if not prompt.endswith(BOUNDARY) or tuple(resolve_choice_tokens(processor.tokenizer, prompt)) != CHOICE_IDS:
        raise ValueError("The pinned Ministral answer token boundary changed.")
    if label is not None:
        complete = render_vlm_text(processor, [*history, {"role": "assistant", "content": label}])
        if complete != prompt + label + processor.tokenizer.eos_token:
            raise ValueError("The inference answer boundary must match the training chat render.")
    return prompt


def score_processed_batch(model, inputs: dict, choice_ids: list[int], boundary_id: int) -> list[dict[str, float]]:
    """Score the last attended token position in every left-padded row."""
    attention = inputs["attention_mask"]
    ids = inputs["input_ids"]
    if (
        not bool(attention[:, -1].all())
        or bool((attention[:, 1:] < attention[:, :-1]).any())
        or not bool((ids[:, -1] == boundary_id).all())
    ):
        raise ValueError("Every left-padded row must have its final token at the answer boundary.")
    position_ids = attention.long().cumsum(dim=-1).sub(1).clamp_min(0)
    logits = model(**inputs, position_ids=position_ids, logits_to_keep=1, use_cache=False).logits
    if logits.shape[:2] != (len(ids), 1):
        raise ValueError("Expected only the final position's logits in each row.")
    scores = logits[:, 0, choice_ids].float().cpu().tolist()
    if not all(math.isfinite(value) for row in scores for value in row):
        raise ValueError("Received nonfinite choice logits.")
    return [dict(zip(LABELS, row, strict=True)) for row in scores]


def score_cases(model, processor, device, cases, batch_size: int) -> list[dict]:
    """Score rows in frozen order and retain their raw choice logits."""
    scores = []
    for batch in batched(cases, batch_size):
        prompts = [case["prompt"] for case in batch]
        images = [case["images"] for case in batch]
        inputs = run_vlm_processor(processor, prompts, images, padding=True)
        contains_image = inputs["input_ids"] == processor.image_token_id
        if any(images):
            pixels = inputs["pixel_values"]
            sizes = inputs["image_sizes"]
            merge_patch = processor.patch_size * processor.spatial_merge_size
            expected_tokens = (sizes // merge_patch).prod(dim=-1)
            if (
                pixels.ndim != 4
                or pixels.shape[0] != len(batch)
                or sizes.shape != (len(batch), 2)
                or not bool((expected_tokens == contains_image.sum(dim=-1)).all())
                or not bool((expected_tokens > 0).all())
            ):
                raise ValueError("Pixtral pixel values and image placeholders must agree for every row.")
        elif "pixel_values" in inputs or bool(contains_image.any()):
            raise ValueError("Image-free inputs cannot contain pixels or image tokens.")

        inputs = inputs.to(device, dtype=torch.bfloat16)
        logits = score_processed_batch(model, inputs, list(CHOICE_IDS), BOUNDARY_ID)
        scores.extend(
            {
                "id": case["id"],
                "label": case["label"],
                "prediction": max(choices, key=choices.__getitem__),
                "logits": choices,
            }
            for case, choices in zip(batch, logits, strict=True)
        )
        logger.info("Scored %d/%d rows", len(scores), len(cases))
    return scores


def summarize(scores: list[dict]) -> dict:
    correct = sum(row["label"] == row["prediction"] for row in scores)
    return {"correct": correct, "total": len(scores), "accuracy": correct / len(scores)}


def adapter_identity(path: Path) -> dict:
    """Verify that the adapter names the pinned base and fingerprint both files."""
    config = (path / "adapter_config.json").read_bytes()
    settings = json.loads(config)
    if settings["base_model_name_or_path"] != MODEL or settings.get("revision") not in (None, REVISION):
        raise ValueError("The adapter must name the pinned Ministral base.")
    with (path / "adapter_model.safetensors").open("rb") as stream:
        return {
            "config_sha256": sha256(config).hexdigest(),
            "weights_sha256": file_digest(stream, "sha256").hexdigest(),
        }


def load_model(device: torch.device, adapter: Path | None):
    configure_float32_matmul_precision()
    model = auto_load_model(
        MODEL, revision=REVISION, device_map={"": device}, dtype=torch.bfloat16, attn_implementation=ATTENTION
    )
    finalize_loaded_model(model)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), strict_adapter_check="error")
    return model.eval()


def score_arc(model, processor, device, batch_size: int) -> dict:
    """Evaluate the first 100 questions of the pinned ARC-Challenge test shard."""
    path = hf_hub_download(ARC_REPO, ARC_FILE, revision=ARC_REVISION, repo_type="dataset")
    with Path(path).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARC_SHA256:
            raise ValueError("The ARC-Challenge test shard differs from the pinned bytes.")
    parquet = pq.ParquetFile(path)
    rows = next(parquet.iter_batches(batch_size=ARC_COUNT, columns=["id", "question", "choices", "answerKey"]))
    cases = []
    for row in rows.to_pylist():
        choices, labels = row["choices"]["text"], row["choices"]["label"]
        if len(choices) != len(LABELS) or len(labels) != len(LABELS) or row["answerKey"] not in labels:
            raise ValueError(f"Invalid ARC choices for {row['id']!r}.")
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LABELS, choices, strict=True))
        text = f"{row['question']}\n{options}\nAnswer with the letter only."
        prompt = render_prompt(
            processor, [{"role": "system", "content": ARC_SYSTEM}, {"role": "user", "content": text}]
        )
        cases.append(
            {"id": row["id"], "label": LABELS[labels.index(row["answerKey"])], "prompt": prompt, "images": []}
        )
    if len(cases) != ARC_COUNT or len({case["id"] for case in cases}) != ARC_COUNT:
        raise ValueError("The ARC diagnostic requires 100 distinct questions.")
    predictions = score_cases(model, processor, device, cases, batch_size)
    return {
        **summarize(predictions),
        "dataset": ARC_REPO,
        "revision": ARC_REVISION,
        "source": ARC_FILE,
        "source_sha256": ARC_SHA256,
        "split": "test[:100]",
        "predictions": predictions,
    }


def evaluate(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(args.output)
    rows, data_sha256 = load_rows(args.input, args.split)
    identity = adapter_identity(args.adapter) if args.adapter else None
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.convert_tokens_to_ids(BOUNDARY) != BOUNDARY_ID:
        raise ValueError("The pinned Ministral final instruction token changed.")
    protocol = {
        "data_sha256": data_sha256,
        "model": MODEL,
        "revision": REVISION,
        "split": args.split,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "image_free": args.image_free,
        "template_sha256": sha256(processor.chat_template.encode()).hexdigest(),
        "tokenizer_sha256": sha256(processor.tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
        "image_processor_sha256": sha256(processor.image_processor.to_json_string().encode()).hexdigest(),
        "choice_token_ids": dict(zip(LABELS, CHOICE_IDS, strict=True)),
        "attention": ATTENTION,
        "dtype": "bfloat16",
        "padding_side": "left",
    }
    cases = []
    for row in rows:
        history, images = prepare_history(row, image_free=args.image_free)
        prompt = render_prompt(processor, history, label=row["label"])
        if prompt.count(processor.image_token) != len(images):
            raise ValueError(f"Image marker count disagrees with payload for {row['id']!r}.")
        cases.append({"id": row["id"], "label": row["label"], "prompt": prompt, "images": images})
    protocol["prompt_sha256"] = sha256(json.dumps([case["prompt"] for case in cases]).encode()).hexdigest()

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    model = load_model(device, args.adapter)
    with torch.inference_mode():
        predictions = score_cases(model, processor, device, cases, args.batch_size)
        report = {
            "metrics": summarize(predictions),
            "protocol": protocol,
            "adapter": identity,
            "predictions": predictions,
        }
        if args.arc:
            report["arc"] = score_arc(model, processor, device, args.batch_size)
    serialized = json.dumps(report, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
    logger.info(
        "Exact accuracy %.4f (%d/%d)",
        report["metrics"]["accuracy"],
        report["metrics"]["correct"],
        report["metrics"]["total"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--image-free", action="store_true")
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    logging.basicConfig(level=logging.INFO)
    evaluate(args)


if __name__ == "__main__":
    main()
