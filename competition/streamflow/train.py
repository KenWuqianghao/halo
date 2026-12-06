"""Train the streamflow adapter on one local Parquet file or a Hub dataset."""

import argparse
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import yaml

REPO = Path(__file__).resolve().parents[2]
RECIPE = Path(__file__).with_name("train.yaml")


def resolve_training_data(argument: str) -> str:
    """Select the train split and reject any held-out rows in local data."""
    source = Path(argument)
    if source.is_file():
        splits = pq.read_table(source, columns=["split"])["split"].unique().to_pylist()
        if splits != ["train"]:
            raise ValueError(f"Expected only train rows in {source}, got {splits!r}")
        return str(source.resolve())
    dataset, marker, split = argument.rpartition("@")
    if marker and split != "train":
        raise ValueError(f"Expected the train split, got {split!r}")
    return f"{dataset if marker else argument}@train"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Path to train.parquet or a Hub dataset ID")
    parser.add_argument("--output", required=True, type=Path, help="Directory for the effective recipe and checkpoint")
    parser.add_argument("--steps", type=int, default=0, help="Positive step limit for an adapter smoke test")
    args = parser.parse_args()
    if args.steps < 0:
        parser.error("--steps cannot be negative")

    data = resolve_training_data(args.data)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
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
