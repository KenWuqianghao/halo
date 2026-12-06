"""Evaluate Muse Glimmer on a frozen CLEVR-CoGenT counting split."""

import argparse
import json
import logging
import math
import re
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import batched
from pathlib import Path, PurePosixPath

import torch
from PIL import Image

from competition.muse_cogent_counting.score import ANSWER_LABELS, predict_count, question_prompt, summarize

logger = logging.getLogger(__name__)

MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
TEMPLATE = Path(__file__).resolve().parents[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
REASONING_EFFORT = "low"
ASSISTANT_HEADER = "<|start|>assistant"
ANSWER_HEADER = " to=user<|message|>"
ANSWER_TOKEN_IDS = tuple(range(45, 56))
IMAGE_TOKEN = "<|patch|>"
SPLIT_CONDITIONS = {"dev": "A", "holdout-a": "A", "holdout-b": "B"}
ARC_REPO = "allenai/ai2_arc"
ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"
ARC_FILE = "ARC-Challenge/test-00000-of-00001.parquet"
ARC_FILE_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
ARC_COUNT = 100
ARC_LABELS = ("A", "B", "C", "D")


def read_cases(path: Path, split: str) -> tuple[list[dict], str]:
    """Read and fingerprint the exact JSONL bytes used for scoring."""
    data = path.read_bytes()
    cases = []
    seen = set()
    for line in data.decode("utf-8").splitlines():
        row = json.loads(line)
        row_id = row.get("id")
        answer = row.get("answer")
        if (
            not isinstance(row_id, str)
            or not row_id.startswith(f"{split}-")
            or row_id in seen
            or row.get("condition") != SPLIT_CONDITIONS[split]
            or type(answer) is not int
            or not 0 <= answer < len(ANSWER_LABELS)
            or any(not isinstance(row.get(key), str) or not row[key].strip() for key in ("question", "program_family"))
            or any(type(row.get(key)) is not int or row[key] < 0 for key in ("question_index", "image_index"))
            or not isinstance(row.get("image"), str)
            or not row["image"]
            or not isinstance(row.get("image_sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", row["image_sha256"])
        ):
            raise ValueError(f"Invalid or duplicate row {row_id!r} for the {split} split.")
        seen.add(row_id)
        cases.append(row)
    if not cases:
        raise ValueError(f"The {split} split is empty.")
    return cases, sha256(data).hexdigest()


def read_image(root: Path, row: dict) -> bytes:
    """Read verified source bytes from a relative path inside the frozen dataset."""
    relative = PurePosixPath(row["image"])
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError(f"Invalid image path for {row['id']!r}.")
    content = path.read_bytes()
    if sha256(content).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image bytes differ from the manifest for {row['id']!r}.")
    return content


def next_tokens(tokenizer, prefix: str, choices: tuple[str, ...]) -> list[int]:
    """Require each option to append one distinct token without retokenizing the prefix."""
    base = tokenizer(prefix, add_special_tokens=False)["input_ids"]
    tokens = []
    for choice in choices:
        complete = tokenizer(prefix + choice, add_special_tokens=False)["input_ids"]
        if len(complete) != len(base) + 1 or complete[:-1] != base:
            raise ValueError(f"{choice!r} must append as one next token at the Muse Glimmer answer boundary.")
        tokens.append(complete[-1])
    if len(set(tokens)) != len(tokens):
        raise ValueError("Each answer letter must append a distinct token.")
    return tokens


def render_prefix(processor, text: str, with_image: bool) -> str:
    """Render the Halo chat template up to the first visible assistant token."""
    from halo.data.vlm_render import render_vlm_text  # noqa: PLC0415

    content = [{"type": "image"}] if with_image else []
    content.append({"type": "text", "text": text})
    rendered = render_vlm_text(
        processor,
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
    )
    if not rendered.endswith(ASSISTANT_HEADER) or rendered.count(IMAGE_TOKEN) != int(with_image):
        raise ValueError("The pinned Muse Glimmer template changed its assistant or image markers.")
    return rendered + ANSWER_HEADER


def score_processed_batch(
    model, inputs: dict, answer_token_ids: list[int], boundary_token_id: int
) -> list[list[float]]:
    """Validate left padding and extract the model's transformed last-token logits."""
    attention_mask = inputs["attention_mask"]
    input_ids = inputs["input_ids"]
    if (
        not bool(attention_mask[:, -1].all())
        or bool((attention_mask[:, 1:] < attention_mask[:, :-1]).any())
        or not bool((input_ids[:, -1] == boundary_token_id).all())
    ):
        raise ValueError("The batch must be left padded and end at the real Muse Glimmer answer boundary.")

    # Positions match an unpadded forward, including in batches of differently sized images or questions.
    position_ids = attention_mask.long().cumsum(dim=-1).sub(1).clamp_min(0)
    logits = model(**inputs, position_ids=position_ids, logits_to_keep=1, use_cache=False).logits
    if logits.shape[:2] != (len(input_ids), 1):
        raise ValueError("Muse Glimmer must return one logit position per input in the batch.")
    return logits[:, 0, answer_token_ids].float().cpu().tolist()


def adapter_identity(adapter: Path) -> dict:
    """Validate the declared base and fingerprint the exact adapter config and weights."""
    config = (adapter / "adapter_config.json").read_bytes()
    settings = json.loads(config)
    if settings["base_model_name_or_path"] != MODEL or settings.get("revision") not in (None, REVISION):
        raise ValueError("The adapter must name the pinned Muse Glimmer base.")
    config_sha256 = sha256(config).hexdigest()
    with (adapter / "adapter_model.safetensors").open("rb") as stream:
        weights_sha256 = file_digest(stream, "sha256").hexdigest()
    return {
        "config_sha256": config_sha256,
        "weights_sha256": weights_sha256,
        "sha256": sha256(bytes.fromhex(config_sha256 + weights_sha256)).hexdigest(),
    }


def load_model(adapter: Path | None, device: torch.device):
    from peft import PeftModel  # noqa: PLC0415

    from halo.model_loading.dtype import configure_float32_matmul_precision  # noqa: PLC0415
    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import auto_load_model  # noqa: PLC0415

    configure_float32_matmul_precision()
    model = auto_load_model(
        MODEL, revision=REVISION, device_map={"": device}, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    finalize_loaded_model(model)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter), strict_adapter_check="error")
    return model.eval()


def score_batches(model, processor, device, prompts, answer_token_ids, batch_size, *, images=None):
    """Score one prompt batch at a time through Halo's multimodal processor."""
    from halo.data.vlm_render import run_vlm_processor  # noqa: PLC0415

    boundary_id = processor.tokenizer.convert_tokens_to_ids("<|message|>")
    outputs = []
    for batch in batched(enumerate(prompts), batch_size):
        start = batch[0][0]
        end = start + len(batch)
        row_images = [[] for _ in batch] if images is None else images[start:end]
        inputs = run_vlm_processor(processor, [prompt for _, prompt in batch], row_images, padding=True)
        if images is None:
            if "pixel_values" in inputs or bool((inputs["input_ids"] == processor.image_token_id).any()):
                raise ValueError("Text-only inputs cannot contain image pixels or placeholder tokens.")
        elif "pixel_values" not in inputs or not bool((inputs["input_ids"] == processor.image_token_id).any(-1).all()):
            raise ValueError("Each vision input must contain the processed image and its placeholder tokens.")
        inputs = inputs.to(device, dtype=torch.bfloat16)
        outputs.extend(score_processed_batch(model, inputs, answer_token_ids, boundary_id))
        logger.info("Scored %d of %d prompts", end, len(prompts))
    return outputs


def read_arc(path: Path) -> list[dict]:
    """Read the first 100 questions of the separately pinned ARC-Challenge test shard."""
    import pyarrow.parquet as pq  # noqa: PLC0415

    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != ARC_FILE_SHA256:
            raise ValueError("The ARC-Challenge test shard differs from the pinned bytes.")
    parquet = pq.ParquetFile(path)
    source = next(parquet.iter_batches(batch_size=ARC_COUNT, columns=["id", "question", "choices", "answerKey"]))
    cases = []
    for row in source.to_pylist():
        labels = row["choices"]["label"]
        choices = row["choices"]["text"]
        if len(choices) != len(ARC_LABELS) or len(labels) != len(ARC_LABELS) or row["answerKey"] not in labels:
            raise ValueError(f"Invalid ARC choices for {row['id']!r}.")
        alternatives = "\n".join(f"{letter}. {choice}" for letter, choice in zip(ARC_LABELS, choices, strict=True))
        question = f"{row['question']}\n{alternatives}\nAnswer with the letter only."
        cases.append({"id": row["id"], "question": question, "label": labels.index(row["answerKey"])})
    if len(cases) != ARC_COUNT or len({row["id"] for row in cases}) != ARC_COUNT:
        raise ValueError("The ARC-Challenge diagnostic must have 100 distinct questions.")
    return cases


def score_arc(model, processor, device, answer_token_ids, batch_size) -> dict:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = Path(hf_hub_download(ARC_REPO, ARC_FILE, repo_type="dataset", revision=ARC_REVISION))
    cases = read_arc(path)
    prompts = [render_prefix(processor, row["question"], False) for row in cases]
    tokens = answer_token_ids[: len(ARC_LABELS)]
    if any(next_tokens(processor.tokenizer, prefix, ARC_LABELS) != tokens for prefix in prompts):
        raise ValueError("ARC uses a different answer-token boundary from the counting task.")
    responses = []
    for row, logits in zip(cases, score_batches(model, processor, device, prompts, tokens, batch_size), strict=True):
        if not all(math.isfinite(logit) for logit in logits):
            raise ValueError(f"Nonfinite ARC logits for {row['id']!r}.")
        prediction = max(range(len(logits)), key=logits.__getitem__)
        responses.append({"id": row["id"], "label": row["label"], "prediction": prediction, "logits": logits})
    correct = sum(row["label"] == row["prediction"] for row in responses)
    return {
        "dataset": ARC_REPO,
        "revision": ARC_REVISION,
        "source": ARC_FILE,
        "source_sha256": ARC_FILE_SHA256,
        "split": "test[:100]",
        "answer_labels": ARC_LABELS,
        "answer_token_ids": tokens,
        "total": ARC_COUNT,
        "correct": correct,
        "accuracy": correct / ARC_COUNT,
        "predictions": responses,
    }


def write_report(path: Path, report: dict) -> None:
    """Serialize the complete report and write it to a fresh path."""
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def evaluate(args: argparse.Namespace) -> None:
    from transformers import AutoProcessor  # noqa: PLC0415

    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = args.data / f"{args.split}.jsonl" if args.data.is_dir() else args.data
    cases, data_sha256 = read_cases(manifest, args.split)
    adapter = adapter_identity(args.adapter) if args.adapter else None
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    template = TEMPLATE.read_bytes()
    processor.chat_template = template.decode("utf-8")
    processor.tokenizer.padding_side = "left"
    tokenizer_sha256 = sha256(processor.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    image_processor_sha256 = sha256(processor.image_processor.to_json_string().encode()).hexdigest()
    prompts = []
    answer_token_ids = list(ANSWER_TOKEN_IDS)
    for row in cases:
        prompt = question_prompt(row["question"])
        text_prefix = render_prefix(processor, prompt, False)
        vision_prefix = render_prefix(processor, prompt, True)
        for prefix in (text_prefix, vision_prefix):
            if next_tokens(processor.tokenizer, prefix, ANSWER_LABELS) != answer_token_ids:
                raise ValueError(f"The pinned Muse Glimmer answer token IDs changed at {row['id']!r}.")
        prompts.append(text_prefix if args.text_only else vision_prefix)

    manifest_root = manifest.parent.resolve()
    images = None if args.text_only else []
    for row in cases:
        content = read_image(manifest_root, row)
        if images is not None:
            with Image.open(BytesIO(content)) as image:
                images.append([image.convert("RGB")])

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    model = load_model(args.adapter, device)
    with torch.inference_mode():
        logits = score_batches(model, processor, device, prompts, answer_token_ids, args.batch_size, images=images)
        arc = score_arc(model, processor, device, answer_token_ids, args.batch_size) if args.arc else None
    predictions = [
        {
            "id": row["id"],
            "condition": row["condition"],
            "image": row["image"],
            "image_sha256": row["image_sha256"],
            "question_index": row["question_index"],
            "image_index": row["image_index"],
            "program_family": row["program_family"],
            "label": row["answer"],
            "prediction": predict_count(scores),
            "logits": scores,
        }
        for row, scores in zip(cases, logits, strict=True)
    ]
    protocol = {
        "model": MODEL,
        "revision": REVISION,
        "split": args.split,
        "data_sha256": data_sha256,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "text_only": args.text_only,
        "prompt_sha256": sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
        "prompt_format_sha256": sha256(
            render_prefix(processor, question_prompt("{question}"), False).encode()
        ).hexdigest(),
        "template_sha256": sha256(template).hexdigest(),
        "tokenizer_sha256": tokenizer_sha256,
        "image_processor_sha256": image_processor_sha256,
        "reasoning_effort": REASONING_EFFORT,
        "answer_header": ASSISTANT_HEADER + ANSWER_HEADER,
        "answer_labels": ANSWER_LABELS,
        "answer_token_ids": answer_token_ids,
        "attention": "sdpa",
        "dtype": "bfloat16",
        "padding_side": "left",
        "tie_break": "first_letter",
    }
    metrics = summarize(predictions)
    report = {"metrics": metrics, "predictions": predictions, "protocol": protocol, "adapter": adapter}
    if arc is not None:
        report["arc"] = arc
    write_report(args.output, report)
    logger.info("Exact count accuracy %.4f (%d/%d)", metrics["accuracy"], metrics["correct"], metrics["total"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=SPLIT_CONDITIONS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    logging.basicConfig(level=logging.INFO)
    evaluate(args)


if __name__ == "__main__":
    main()
