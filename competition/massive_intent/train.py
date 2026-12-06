"""Train the MASSIVE intent and slot adapter on the prepared training split."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

CHECKOUT = Path(__file__).resolve().parents[2]
RECIPE = Path(__file__).with_name("train.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", default=0, type=int, help="Positive step limit for a smoke test")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps must be non-negative")

    with args.data.open(encoding="utf-8") as source:
        row_count = 0
        for row_count, line in enumerate(source, start=1):
            row = json.loads(line)
            roles = [message["role"] for message in row["messages"]]
            if roles != ["system", "user", "assistant"] or "answer" in row:
                raise ValueError(f"Expected one supervised conversation at line {row_count} in {args.data}")
        if not row_count:
            raise ValueError(f"Empty training data: {args.data}")

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    config.update(dataset=[str(args.data.resolve())], output_dir=str(root / "checkpoint"))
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
    subprocess.run([sys.executable, "scripts/training/sft.py", str(effective)], cwd=CHECKOUT, check=True)


if __name__ == "__main__":
    main()
