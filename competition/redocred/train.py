"""Train GPT-OSS 20B on document relation triples with Halo SFT."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[2]
RECIPE = Path(__file__).with_name("train.yaml")
PROMPT_DATE = "2026-12-06"
REASONING_EFFORT = "low"


def load_training_recipe() -> tuple[dict, str]:
    """Freeze the Harmony date so that training and inference render the same prologue."""
    config = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    template = (REPO / config["chat_template"]).read_text(encoding="utf-8")
    clock = 'strftime_now("%Y-%m-%d")'
    response = '"<|start|>assistant<|message|>" + message.content + "<|return|>"'
    if template.count(clock) != 1 or template.count(response) != 1:
        raise ValueError("Expected one date expression and one terminal assistant branch in the Harmony template.")
    final = response.replace("<|start|>assistant<|message|>", "<|start|>assistant<|channel|>final<|message|>")
    return config, template.replace(clock, json.dumps(PROMPT_DATE)).replace(response, final)


def validate_training_data(data: Path, config: dict, template: str) -> dict:
    """Assert that all prepared examples retain the assistant target under the recipe's length limit."""
    tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"], revision=config["model_revision"])
    row_count = max_tokens = total_tokens = 0
    with data.open(encoding="utf-8") as source:
        for row_count, line in enumerate(source, start=1):
            row = json.loads(line)
            messages = row["messages"]
            if [message["role"] for message in messages] != ["system", "user", "assistant"]:
                raise ValueError(f"Expected one supervised assistant turn in training row {row_count}.")
            if row.get("reasoning_effort") != REASONING_EFFORT or not isinstance(
                json.loads(messages[-1]["content"]), list
            ):
                raise ValueError(f"Expected a low-reasoning conversation with a JSON triple list in row {row_count}.")
            ids = tokenizer.apply_chat_template(
                messages, tokenize=True, return_dict=False, chat_template=template, reasoning_effort=REASONING_EFFORT
            )
            if row_count == 1:
                prompt = tokenizer.apply_chat_template(
                    messages[:-1],
                    tokenize=True,
                    return_dict=False,
                    chat_template=template,
                    add_generation_prompt=True,
                    reasoning_effort=REASONING_EFFORT,
                )
                final = tokenizer.encode("<|channel|>final<|message|>", add_special_tokens=False)
                if ids[: len(prompt) + len(final)] != prompt + final:
                    raise ValueError(
                        "The training target must start with the inference prompt and native final channel."
                    )
            if len(ids) > config["max_length"]:
                raise ValueError(f"Training row {row_count} has {len(ids)} tokens for a {config['max_length']} cap.")
            total_tokens += len(ids)
            max_tokens = max(max_tokens, len(ids))
    if not row_count:
        raise ValueError(f"No training rows in {data}.")
    return {"rows": row_count, "maximum_tokens": max_tokens, "total_tokens": total_tokens}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=0, type=int, help="Use a fixed small number of steps for a smoke run.")
    parser.add_argument(
        "--check-only", action="store_true", help="Verify all input lengths without loading the model."
    )
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be non-negative")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config, template = load_training_recipe()
    audit = validate_training_data(args.data, config, template)
    with (root / "training-inputs.json").open("x", encoding="utf-8") as output:
        json.dump(audit, output, indent=2)
        output.write("\n")
    sys.stdout.write(json.dumps(audit) + "\n")
    if args.check_only:
        return
    frozen_template = root / "chat_template.jinja"
    with frozen_template.open("x", encoding="utf-8") as output:
        output.write(template)
    config.update(
        dataset=[str(args.data.resolve())],
        output_dir=str(root / "checkpoint"),
        chat_template=str(frozen_template),
    )
    if args.steps:
        config.update(
            max_steps=args.steps,
            gradient_accumulation_steps=1,
            save_strategy="steps",
            save_steps=args.steps,
            warmup_steps=0,
        )
    effective = root / "train.yaml"
    with effective.open("x", encoding="utf-8") as output:
        yaml.safe_dump(config, output, sort_keys=False)
    subprocess.run([sys.executable, "scripts/training/sft.py", str(effective)], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
