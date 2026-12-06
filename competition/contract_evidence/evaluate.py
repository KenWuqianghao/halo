"""Score the pinned Qwen3 base or a Halo LoRA adapter on ContractNLI."""

import argparse
import json
from itertools import batched
from pathlib import Path

import torch
import yaml
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer, GenerationConfig, set_seed

from competition.contract_evidence.score import metrics
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

_RECIPE = Path(__file__).with_name("train.yaml")
_ARC_REVISION = "210d026faf9955653af8916fad021475a3f00453"


def _generate(model, tokenizer, prompts: list[list[dict]], limit: int) -> list[str]:
    inputs = tokenizer.apply_chat_template(
        prompts,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
        add_generation_prompt=True,
    ).to(model.device)
    generation = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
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
                f"{label}. {answer}" for label, answer in zip(choices["label"], choices["text"], strict=True)
            )
            prompt = row["question"] + "\n" + options + "\nReturn only the label of the correct choice."
            prompts.append([{"role": "user", "content": prompt}])
        answers = _generate(model, tokenizer, prompts, 8)
        correct += sum(
            answer.strip().rstrip(".") == row["answerKey"] for answer, row in zip(answers, batch, strict=True)
        )
    return {"correct": correct, "total": len(rows), "revision": _ARC_REVISION}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--arc", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    with args.data.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    if not rows:
        parser.error("Evaluation requires at least one contract.")
    if args.output.exists():
        parser.error(f"Output file already exists: {args.output}.")

    recipe = yaml.safe_load(_RECIPE.read_text(encoding="utf-8"))
    model_id = recipe["model_name_or_path"]
    revision = recipe["model_revision"]
    set_seed(args.seed)
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = auto_load_model(
        model_id, revision=revision, device_map={"": "cuda:0"}, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    finalize_loaded_model(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    ordered = sorted(enumerate(rows), key=lambda item: len(item[1]["prompt"][-1]["content"]))
    responses = [""] * len(rows)
    for batch in batched(ordered, args.batch_size):
        outputs = _generate(model, tokenizer, [row["prompt"] for _, row in batch], 768)
        for (index, _), answer in zip(batch, outputs, strict=True):
            responses[index] = answer

    measurements = metrics(rows, responses)
    if args.arc:
        measurements["arc_challenge"] = _arc(model, tokenizer, args.batch_size)
    result = {
        "model": model_id,
        "revision": revision,
        "adapter": args.adapter,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "metrics": measurements,
        "predictions": [
            {"document_id": row["document_id"], "response": answer}
            for row, answer in zip(rows, responses, strict=True)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".partial")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(result, target, indent=2)
        target.write("\n")
    temporary.rename(args.output)
    print(json.dumps(measurements))  # noqa: T201


if __name__ == "__main__":
    main()
