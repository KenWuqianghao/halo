"""Prepare CORD v2 training rows and frozen image tests from the public parquet files."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from io import BytesIO
from pathlib import Path
from random import Random

import pyarrow as pa
from datasets import Features, Image, Value
from huggingface_hub import hf_hub_download
from PIL import Image as PILImage
from PIL import ImageOps
from pyarrow import parquet

from competition.receipt_extraction.labels import PROMPT, receipt_target

DATASET = "naver-clova-ix/cord-v2"
REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
SHARDS = {
    "test": ("test-00000-of-00001-9c204eb3f4e11791.parquet",),
    "validation": ("validation-00000-of-00001-cc3c5779fe22e8ca.parquet",),
    "train": (
        "train-00000-of-00004-b4aaeceff1d90ecb.parquet",
        "train-00001-of-00004-7dbbe248962764c5.parquet",
        "train-00002-of-00004-688fe1305a55e5cc.parquet",
        "train-00003-of-00004-2d0cd200555ed7fd.parquet",
    ),
}
COUNTS = {"test": 100, "validation": 100, "train": 800}
SAMPLE = {"test": 100, "validation": 48, "train": 512}
SCHEMA = Features(
    {
        "image": Image(),
        "messages": [{"role": Value("string"), "content": Value("string")}],
    }
).arrow_schema


def _source_rows(split: str):
    for shard in SHARDS[split]:
        path = hf_hub_download(
            DATASET,
            f"data/{shard}",
            repo_type="dataset",
            revision=REVISION,
            token=False,
        )
        source = parquet.ParquetFile(path)
        for batch in source.iter_batches(batch_size=4, columns=["image", "ground_truth"]):
            yield from batch.to_pylist()


def _image_signature(content: bytes) -> tuple[str, int]:
    sha = hashlib.sha256(content).hexdigest()
    with PILImage.open(BytesIO(content)) as original:
        corrected = ImageOps.exif_transpose(original)
        vertical = corrected.convert("L").resize((8, 9), PILImage.Resampling.LANCZOS)
        horizontal = corrected.convert("L").resize((9, 8), PILImage.Resampling.LANCZOS)
        pixels = list(horizontal.getdata())
        vertical_pixels = list(vertical.getdata())
        mask = 0
        for row in range(8):
            for col in range(8):
                index = 8 * row + col
                mask |= int(pixels[9 * row + col] > pixels[9 * row + col + 1]) << index
                mask |= int(vertical_pixels[index] > vertical_pixels[index + 8]) << (64 + index)
    return sha, mask


def _overlap(sha: str, visual: int, target: str, previous: list[tuple[str, int, str]]) -> bool:
    return any(
        sha == prior_sha or (target == prior_target and (visual ^ prior_visual).bit_count() <= 4)
        for prior_sha, prior_visual, prior_target in previous
    )


def _training_row(content: bytes, target: str) -> dict:
    return {
        "image": {"bytes": content, "path": None},
        "messages": [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": target}],
    }


def _prepare(root: Path) -> dict:
    stats = {}
    prior_receipts = []
    with parquet.ParquetWriter(root / "train.parquet", SCHEMA) as train:
        for split, expected in COUNTS.items():
            chosen = set(Random(42).sample(range(expected), SAMPLE[split]))
            count = Counter()
            seen = []
            records = []
            with (root / f"{split}.jsonl").open("x", encoding="utf-8") as metadata:
                for index, row in enumerate(_source_rows(split)):
                    count["source_rows"] += 1
                    content = row["image"]["bytes"]
                    if not isinstance(content, bytes) or not content:
                        raise ValueError(f"Missing image bytes for {split} receipt {index}.")
                    target = receipt_target(row["ground_truth"])
                    encoded = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
                    sha, visual = _image_signature(content)
                    seen.append((sha, visual, encoded))
                    if _overlap(sha, visual, encoded, prior_receipts):
                        count["cross_split_overlaps"] += 1
                        continue
                    if index not in chosen:
                        continue
                    receipt_id = f"{split}-{index:03d}"
                    count["selected"] += 1
                    count["selected_items"] += len(target["items"])
                    count["known_totals"] += target["total"] is not None
                    record = {"id": receipt_id, "image_sha256": sha, "target": target}
                    if split == "train":
                        records.append(_training_row(content, encoded))
                        if len(records) == 8:
                            train.write_table(pa.Table.from_pylist(records, schema=SCHEMA))
                            records.clear()
                    else:
                        relative = Path("images") / receipt_id
                        (root / relative).write_bytes(content)
                        record["image"] = relative.as_posix()
                    metadata.write(json.dumps(record, ensure_ascii=False) + "\n")
            if records:
                train.write_table(pa.Table.from_pylist(records, schema=SCHEMA))
            if count["source_rows"] != expected or not count["selected"]:
                raise ValueError(f"Unexpected CORD split size for {split}: {dict(count)}.")
            prior_receipts.extend(seen)
            stats[split] = dict(count)
    return stats


def prepare(output: Path) -> dict:
    """Create the dataset atomically so an interrupted build cannot be used for training."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cord-", dir=output.parent) as directory:
        disk = Path(directory)
        root = disk / "data"
        root.mkdir()
        (root / "images").mkdir()
        if shutil.disk_usage(root).free < 12 * 2**30:
            raise RuntimeError("The CORD parquet cache and output need at least 12 GiB free.")
        result = {"dataset": DATASET, "revision": REVISION, "counts": _prepare(root)}
        files = ("train.parquet", "train.jsonl", "validation.jsonl", "test.jsonl")
        result["sha256"] = {}
        for name in files:
            with (root / name).open("rb") as stream:
                result["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
        (root / "data.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        root.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output)))  # noqa: T201


if __name__ == "__main__":
    main()
