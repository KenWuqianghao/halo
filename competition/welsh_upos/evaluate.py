"""Evaluate Nemotron or its Halo adapter on a frozen Welsh UPOS split."""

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

from competition.welsh_upos.cases import UPOS_TAGS
from competition.welsh_upos.score import load_cases, score_predictions
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config

_RECIPE = Path(__file__).with_name("train.yaml")
_ARC_DATASET = "allenai/ai2_arc"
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
    model_eos = model.generation_config.eos_token_id
    candidates = (
        [*model_eos, tokenizer.eos_token_id] if isinstance(model_eos, list) else [model_eos, tokenizer.eos_token_id]
    )
    stops = list(dict.fromkeys(token_id for token_id in candidates if token_id is not None))
    generation = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        eos_token_id=stops,
        pad_token_id=tokenizer.pad_token_id,
    )
    output = model.generate(**inputs, generation_config=generation)
    return tokenizer.batch_decode(
        output[:, inputs.input_ids.size(1) :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def _evaluate(model, tokenizer, rows: list[dict], batch_size: int) -> list[str]:
    tokens_per_tag = max(
        len(tokenizer.encode(prefix + tag, add_special_tokens=False)) for tag in UPOS_TAGS for prefix in ("", " ")
    )
    if any(row.get("answer_format") == "corrections" for row in rows):
        tokens_per_tag += 4  # A space, a short index and an equals sign may each occupy tokens.
    order = sorted(range(len(rows)), key=lambda index: len(rows[index]["tokens"]))
    responses = [""] * len(rows)
    for group in batched(order, batch_size):
        prompts = [rows[index]["messages"] for index in group]
        max_tags = len(rows[group[-1]]["tokens"])
        replies = _generate(model, tokenizer, prompts, max_tags * tokens_per_tag + 16)
        for index, reply in zip(group, replies, strict=True):
            responses[index] = reply
    return responses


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
    parser.add_argument("--batch-size", type=int, default=16)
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
    if adapter:
        model = PeftModel.from_pretrained(model, adapter["id"], revision=adapter.get("revision"))
    model.eval()

    responses = _evaluate(model, tokenizer, rows, args.batch_size)
    scores, lookup = score_predictions(rows, responses)
    scores.update(
        lookup=lookup,
        model=model_id,
        model_revision=revision,
        adapter=adapter,
        seed=args.seed,
        batch_size=args.batch_size,
        split=args.split,
        data_sha256=file_hash,
        reference_sha256=reference_hash,
    )
    if args.arc:
        scores["arc_challenge"] = _score_arc(model, tokenizer, args.batch_size)
    predictions = [{"id": row["id"], "response": response} for row, response in zip(rows, responses, strict=True)]
    _write_result(args.output, {"metrics": scores, "predictions": predictions})
    print(json.dumps(scores, allow_nan=False))  # noqa: T201


if __name__ == "__main__":
    main()
