"""Freeze a license-filtered, image-disjoint VSR dataset."""

import argparse
import hashlib
import json
import re
import ssl
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import certifi
import pyarrow.parquet as pq
from PIL import Image, ImageOps

VSR_REVISION = "148b3777ceef4a1bfe46377614980836db7d12f2"
COCO_REVISION = "036f3f8291db64d17faad9b09e59dd30bb65c4d7"
SPLITS = ("test", "dev", "train")
COCO_FILES = (
    "data/train-00000-of-00001-0084e041f1902997.parquet",
    "data/validation-00000-of-00001-e3c37e369512a3aa.parquet",
)
SOURCE_HOST = "https://s3.amazonaws.com/images.cocodataset.org"
TLS = ssl.create_default_context(cafile=certifi.where())
SOURCE_DIGESTS = {
    "train-00000-of-00001-0084e041f1902997.parquet": "b9d8b200f1cec4f7398519001d5c9c732e2d5e9eb7e6263a3de53a6798e1d520",
    "validation-00000-of-00001-e3c37e369512a3aa.parquet": "9f3d4cb8ef3f54f1d7b3ae6e023f753d5d2320185f6bf2348236dbbe2af23182",
    "raw-test.jsonl": "914d9156723b912d8f794b179248af865a68c5f81c9d8e3a21d007778cacaad4",
    "raw-dev.jsonl": "0abda42fe9333ab6a8671b32886738b5cfa6d37a8c277b56d8368c339c8dffce",
    "raw-train.jsonl": "62daf2c5d573667038f88feaf1d26a1154c892083a72d83ed5c7551666ed3066",
}
PHOTO = re.compile(r"/(train2017|val2017)/(\d{12}\.jpg)")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(url: str, destination: Path) -> Path:
    if destination.exists():
        return destination
    staging = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30, context=TLS) as response, staging.open("wb") as stream:
                while data := response.read(1024 * 1024):
                    stream.write(data)
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)
    return staging.replace(destination)


def pinned_download(url: str, destination: Path) -> Path:
    source = download(url, destination)
    if digest(source) != SOURCE_DIGESTS[destination.name]:
        raise ValueError(f"Source bytes differ from the pinned dataset in {destination.name}.")
    return source


def read_metadata(source_dir: Path) -> tuple[dict, dict]:
    by_image, checksums = {}, {}
    for filename in COCO_FILES:
        source = pinned_download(
            f"https://huggingface.co/datasets/phiyodr/coco2017/resolve/{COCO_REVISION}/{filename}",
            source_dir / Path(filename).name,
        )
        columns = ("license", "file_name", "coco_url", "flickr_url", "image_id")
        for batch in pq.ParquetFile(source).iter_batches(columns=list(columns)):
            for record in batch.to_pylist():
                name = Path(record["file_name"]).name
                if name in by_image:
                    raise ValueError(f"Duplicate COCO metadata for {name}.")
                by_image[name] = record
        checksums[Path(filename).name] = digest(source)
    return by_image, checksums


def annotations(source_dir: Path, metadata: dict) -> tuple[dict, dict, dict]:
    rows, counts, checksums = {}, {}, {}
    for split in SPLITS:
        source = pinned_download(
            f"https://huggingface.co/datasets/cambridgeltl/vsr_zeroshot/resolve/{VSR_REVISION}/{split}.jsonl",
            source_dir / f"raw-{split}.jsonl",
        )
        full = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        selected = []
        for index, row in enumerate(full):
            photo = metadata[row["image"]]
            if photo["license"] != 4:
                continue
            coco_path = urlparse(photo["coco_url"]).path
            if PHOTO.fullmatch(coco_path) is None or Path(coco_path).name != row["image"]:
                raise ValueError(f"Unexpected COCO metadata path for {row['image']}.")
            if row["label"] not in (0, 1):
                raise ValueError(f"Invalid VSR label in {split} row {index}.")
            selected.append(
                {
                    "id": f"vsr-{split}-{index:04d}",
                    "image": row["image"],
                    "image_id": photo["image_id"],
                    "photo_url": SOURCE_HOST + coco_path,
                    "flickr_source": photo["flickr_url"],
                    "license": "CC BY 2.0",
                    "caption": row["caption"],
                    "relation": row["relation"],
                    "label": row["label"],
                }
            )
        rows[split] = selected
        counts[split] = {"original": len(full), "cc_by": len(selected)}
        checksums[source.name] = digest(source)
    return rows, counts, checksums


def photo_identity(photo: dict, target: Path) -> tuple[str, dict]:
    filename = photo["image"]
    image_path = download(photo["photo_url"], target / filename)
    with Image.open(image_path) as image:
        rgb = ImageOps.exif_transpose(image)
        reduced = rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(reduced.getdata())
        bits = [pixels[row * 9 + column] > pixels[row * 9 + column + 1] for row in range(8) for column in range(8)]
        signature = int("".join("1" if value else "0" for value in bits), 2)
    return filename, {"sha256": digest(image_path), "dhash": signature}


def freeze(rows: dict, signatures: dict) -> tuple[dict, list]:
    owner, kept, rejected = {}, {}, []
    for split in SPLITS:
        next_rows = []
        for row in rows[split]:
            name = row["image"]
            source = signatures[name]
            collision = next(
                (
                    (other, prior_split)
                    for other, prior_split in owner.items()
                    if split != prior_split
                    and (
                        source["sha256"] == signatures[other]["sha256"]
                        or (source["dhash"] ^ signatures[other]["dhash"]).bit_count() <= 4
                    )
                ),
                None,
            )
            if collision:
                rejected.append({"id": row["id"], "image": name, "overlap": collision[0], "other_split": collision[1]})
                continue
            owner[name] = split
            next_rows.append({**row, "photo_sha256": source["sha256"]})
        kept[split] = next_rows
    return kept, rejected


def prepare(source_dir: Path, destination: Path) -> dict:
    source_dir.mkdir(parents=True, exist_ok=True)
    images = destination / "images"
    images.mkdir(parents=True, exist_ok=True)
    metadata, meta_hashes = read_metadata(source_dir)
    rows, counts, annotation_hashes = annotations(source_dir, metadata)
    photos = {row["image"]: row for values in rows.values() for row in values}
    with ThreadPoolExecutor(max_workers=12) as workers:
        signatures = dict(workers.map(lambda photo: photo_identity(photo, images), photos.values()))
    result, rejected = freeze(rows, signatures)
    summary = {
        "vsr_revision": VSR_REVISION,
        "coco_revision": COCO_REVISION,
        "metadata_sha256": meta_hashes,
        "annotations_sha256": annotation_hashes,
        "filter": {"photo_license": "CC BY 2.0", "near_duplicate_dhash_distance": 4, "priority": list(SPLITS)},
        "counts": counts,
        "removed": rejected,
    }
    for split, values in result.items():
        labels = Counter(row["label"] for row in values)
        if set(labels) != {0, 1}:
            raise ValueError(f"Expected both labels in {split}.")
        document = destination / f"{split}.jsonl"
        document.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in values), encoding="utf-8")
        counts[split].update(
            {
                "kept": len(values),
                "images": len({row["image"] for row in values}),
                "labels": labels,
                "sha256": digest(document),
            }
        )
    (destination / "audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    observation = prepare(args.sources, args.destination)
    sys.stdout.write(json.dumps(observation["counts"], indent=2) + "\n")
