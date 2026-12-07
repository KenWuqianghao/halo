"""Train Muse Glimmer on the frozen VSR training annotations."""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml
from datasets import Dataset, Image

from competition.muse_vsr.evaluate import CHOICES, file_digest, load_cases, prompt_text

RECIPE = Path(__file__).with_name("train.yaml")
TRAIN_DATA_SHA256 = "73f15b21742a31d963f0a226bb8e310651de43aba52330268b3f9eeab9de6c03"


def train(annotations: Path, images: Path, output: Path) -> None:
    if file_digest(annotations) != TRAIN_DATA_SHA256:
        raise ValueError("Halo training needs the frozen VSR training split.")
    examples = load_cases(annotations)
    if len(examples) != 556 or any(not row["id"].startswith("vsr-train-") for row in examples):
        raise ValueError("The input has to contain exactly the frozen VSR training rows.")

    rows = []
    for row in examples:
        path = images / row["image"]
        if path.name != row["image"] or file_digest(path) != row["photo_sha256"]:
            raise ValueError(f"VSR training image did not match the audit for {row['id']}.")
        rows.append(
            {
                "id": row["id"],
                "messages": [
                    {"role": "user", "content": prompt_text(row["caption"])},
                    {"role": "assistant", "content": CHOICES[row["label"]]},
                ],
                "image": {"bytes": path.read_bytes(), "path": None},
                "split": "train",
            }
        )
    output.mkdir(exist_ok=False, parents=True)
    data = output / "train.parquet"
    Dataset.from_list(rows).cast_column("image", Image()).to_parquet(str(data))
    settings = yaml.safe_load(RECIPE.read_bytes())
    settings["dataset"] = [str(data)]
    settings["output_dir"] = str(output / "checkpoint")
    effective = output / "effective.yaml"
    with effective.open("x", encoding="utf-8") as stream:
        yaml.safe_dump(settings, stream, sort_keys=False)
    subprocess.run([sys.executable, "scripts/training/sft.py", str(effective)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.data, args.images, args.output)
