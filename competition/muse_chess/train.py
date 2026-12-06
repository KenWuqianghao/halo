"""Train a Muse Glimmer LoRA on the frozen chessboard training split."""

import argparse
import subprocess
from pathlib import Path

import yaml
from datasets import Dataset, Image

from competition.muse_chess.boards import PROMPT, board_image_bytes, load_manifest

REPO = Path(__file__).resolve().parents[2]
RECIPE = Path(__file__).with_name("train.yaml")
CHAT_TEMPLATE = REPO / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"


def train(annotations: Path, output: Path) -> None:
    rows = [
        {
            "id": row["id"],
            "messages": [
                {"role": "user", "content": PROMPT},
                {"role": "assistant", "content": row["piece_placement"]},
            ],
            "image": {"bytes": board_image_bytes(annotations.parent, row), "path": None},
            "reasoning_effort": "low",
        }
        for row in load_manifest(annotations, "train")
    ]
    output.mkdir(parents=True, exist_ok=False)
    data = output / "train.parquet"
    Dataset.from_list(rows).cast_column("image", Image()).to_parquet(str(data))
    settings = yaml.safe_load(RECIPE.read_bytes())
    settings.update(dataset=[str(data)], output_dir=str(output / "checkpoint"), chat_template=str(CHAT_TEMPLATE))
    effective = output / "effective.yaml"
    effective.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    subprocess.run(["halo", "launch", "sft", str(effective), "-n", "1"], cwd=REPO, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train(args.data.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
