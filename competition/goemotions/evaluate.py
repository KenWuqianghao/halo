"""Score the pinned Qwen3 base or its Halo LoRA adapter on frozen GoEmotions cases."""

import argparse
import json
from hashlib import file_digest, sha256
from itertools import batched
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import yaml
from datasets import load_dataset
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoTokenizer, GenerationConfig, set_seed

from competition.goemotions.cases import LABELS, SOURCE_FILES, SOURCE_REVISION
from competition.goemotions.score import load_cases, score_predictions
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

_RECIPE = Path(__file__).with_name("train.yaml")
_DATASET = "google-research-datasets/go_emotions"
_ARC_DATASET = "allenai/ai2_arc"
_ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


def _generate(model, tokenizer, prompts: list[list[dict]], limit: int) -> list[str]:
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
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    output = model.generate(**inputs, generation_config=generation)
    return tokenizer.batch_decode(
        output[:, inputs.input_ids.size(1) :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def _evaluate(model, tokenizer, rows: list[dict], batch_size: int) -> tuple[list[str], int]:
    # The budget covers the complete label vocabulary and leaves room for whitespace and an optional fence.
    limit = len(tokenizer.encode(json.dumps(list(LABELS)), add_special_tokens=False)) + 32
    order = sorted(range(len(rows)), key=lambda index: len(rows[index]["messages"][0]["content"]))
    responses = [""] * len(rows)
    for group in batched(order, batch_size):
        replies = _generate(model, tokenizer, [rows[index]["messages"] for index in group], limit)
        for index, reply in zip(group, replies, strict=True):
            responses[index] = reply
    return responses, limit


def _score_arc(model, tokenizer, batch_size: int) -> dict:
    rows = load_dataset(_ARC_DATASET, "ARC-Challenge", revision=_ARC_REVISION, split="test[:100]")
    correct = 0
    reference = sha256()
    for batch in batched(rows, batch_size):
        prompts = []
        for row in batch:
            choices = row["choices"]
            options = "\n".join(
                f"{label}. {text}" for label, text in zip(choices["label"], choices["text"], strict=True)
            )
            content = row["question"] + "\n" + options + "\nReturn only the label of the correct choice."
            reference.update(json.dumps([content, row["answerKey"]], ensure_ascii=False).encode("utf-8") + b"\n")
            prompts.append([{"role": "user", "content": content}])
        predictions = _generate(model, tokenizer, prompts, 8)
        correct += sum(
            answer.strip().rstrip(".") == row["answerKey"] for row, answer in zip(batch, predictions, strict=True)
        )
    return {
        "correct": correct,
        "total": len(rows),
        "revision": _ARC_REVISION,
        "reference_sha256": reference.hexdigest(),
    }


def _resolve_adapter(adapter: str, revision: str | None) -> dict:
    directory = Path(adapter)
    if not directory.is_dir():
        resolved = HfApi().model_info(adapter, revision=revision).sha
        if not resolved:
            raise ValueError(f"No Hub revision for adapter {adapter!r}")
        return {"id": adapter, "revision": resolved}
    if revision is not None:
        raise ValueError("A local adapter directory cannot take --adapter-revision")
    files = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        with (directory / name).open("rb") as source:
            files[name] = file_digest(source, "sha256").hexdigest()
    return {"id": adapter, "files_sha256": files}


def _write_result(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(result, temporary, ensure_ascii=False, indent=2, allow_nan=False)
            temporary.write("\n")
            temporary.close()
            if path.exists():
                raise FileExistsError(path)
            temporary_path.rename(path)
        finally:
            temporary_path.unlink(missing_ok=True)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--split", required=True, choices=("dev", "test"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.adapter_revision and not args.adapter:
        parser.error("--adapter-revision requires --adapter")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    rows, file_hash, reference_hash = load_cases(args.data, args.split)
    adapter = _resolve_adapter(args.adapter, args.adapter_revision) if args.adapter else None
    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
    model_id, revision = recipe["model_name_or_path"], recipe["model_revision"]
    configure_float32_matmul_precision()
    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = auto_load_model(
        model_id,
        revision=revision,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        attn_implementation=recipe["attn_implementation"],
    )
    finalize_loaded_model(model)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter["id"], revision=adapter.get("revision"))
    model.eval()

    responses, limit = _evaluate(model, tokenizer, rows, args.batch_size)
    scores, neutral, predictions = score_predictions(rows, responses)
    source_split = "validation" if args.split == "dev" else args.split
    source_hash = next(digest for split, _, digest in SOURCE_FILES if split == source_split)
    scores.update(
        neutral_only=neutral,
        model=model_id,
        model_revision=revision,
        adapter=adapter,
        seed=args.seed,
        batch_size=args.batch_size,
        max_new_tokens=limit,
        split=args.split,
        dataset=_DATASET,
        dataset_revision=SOURCE_REVISION,
        dataset_config="simplified",
        dataset_split=source_split,
        dataset_source_sha256=source_hash,
        data_sha256=file_hash,
        reference_sha256=reference_hash,
    )
    if args.arc:
        scores["arc_challenge"] = _score_arc(model, tokenizer, args.batch_size)
    _write_result(args.output, {"metrics": scores, "predictions": predictions})
    print(json.dumps(scores, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
