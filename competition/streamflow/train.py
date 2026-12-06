"""Train the streamflow adapter on one local Parquet file or a Hub dataset."""

import argparse
import subprocess
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
RECIPE = Path(__file__).with_name("train.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to train.parquet or a Hub dataset ID")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the effective recipe and checkpoint")
    parser.add_argument("--steps", type=int, default=0, help="Positive step limit for an adapter smoke test")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps cannot be negative")

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = Path(args.data)
    data = str(source.resolve()) if source.is_file() else args.data
    config = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    config.update(dataset=[data], output_dir=str(root / "checkpoint"))
    if args.steps:
        config.update(
            max_steps=args.steps, gradient_accumulation_steps=1, save_strategy="steps", save_steps=args.steps
        )
    effective = root / "train.yaml"
    with effective.open("x", encoding="utf-8") as output:
        yaml.safe_dump(config, output, sort_keys=False)
    subprocess.run(["python", "scripts/training/sft.py", str(effective)], cwd=REPO, check=True)


if __name__ == "__main__":
    main()
