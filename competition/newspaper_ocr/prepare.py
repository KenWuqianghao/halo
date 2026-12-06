"""Prepare audited An Gaodhal OCR partitions without changing the official test rows."""

import argparse
import hashlib
import json
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from competition.newspaper_ocr.score import UNCHANGED, normalize

DATA_ID = "ancatmara/an-gaodhal-ocr-correction"
DATA_REVISION = "db839248875fd87c5a533ccb4e9f9d6cfd8ca2a6"
SOURCE_SHA256 = {
    "train": "696e14d93699c426d48f81f59ba9045624b8a90a25578e25aa28aace60fe9216",
    "test": "baec96ef94a373b781affe02bfca43db50d63015b25941f2df557d77a19d0e08",
}
DEV_SIZE = 256
_INSTRUCTION = (
    "Correct OCR errors in this historical Irish-English newspaper line. Preserve the language, period spelling, "
    "case, punctuation and accents whenever they are correct. Return only the corrected line. "
    f"If no edits are needed, return {UNCHANGED} on its own."
)


def _texts(row: dict) -> set[str]:
    return {" ".join(unicodedata.normalize("NFKC", row[key]).casefold().split()) for key in ("ocr", "corrected")} - {
        ""
    }


def _grams(text: str) -> set[str]:
    return {text[index : index + 4] for index in range(len(text) - 3)}


class _OverlapIndex:
    def __init__(self, rows: list[dict]):
        self._grams: dict[str, set[str]] = {}
        self._references: defaultdict[str, set[str]] = defaultdict(set)
        for row in rows:
            for text in _texts(row):
                if text not in self._grams:
                    grams = self._grams[text] = _grams(text)
                    for gram in grams:
                        self._references[gram].add(text)

    def matches(self, row: dict) -> bool:
        for text in _texts(row):
            if text in self._grams:
                return True
            grams = _grams(text)
            counts = Counter(neighbor for gram in grams for neighbor in self._references.get(gram, ()))
            if any(
                count >= 12 and 5 * count >= 4 * (len(grams) + len(self._grams[neighbor]) - count)
                for neighbor, count in counts.items()
            ):
                return True
        return False


def split_rows(train: list[dict], test: list[dict], dev_size: int = DEV_SIZE) -> tuple[dict[str, list[dict]], dict]:
    """Keep all test rows, then select development and remove its overlaps from training."""
    test_index = _OverlapIndex(test)
    candidates, against_test = [], []
    for row in train:
        if test_index.matches(row):
            against_test.append(row["id"])
        else:
            candidates.append(row)
    if not 0 <= dev_size <= len(candidates):
        raise ValueError(f"Cannot reserve {dev_size} development lines from {len(candidates)} eligible rows.")
    dev = sorted(candidates, key=lambda row: hashlib.sha256(f"an-gaodhal-dev-v1:{row['id']}".encode()).digest())[
        :dev_size
    ]
    dev_ids = {row["id"] for row in dev}
    dev_index = _OverlapIndex(dev)
    training, against_dev = [], []
    for row in candidates:
        if row["id"] in dev_ids:
            continue
        if dev_index.matches(row):
            against_dev.append(row["id"])
        else:
            training.append(row)
    return {"train": training, "dev": dev, "test": test}, {
        "dropped_against_test": against_test,
        "dropped_against_dev": against_dev,
    }


def messages(ocr: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": _INSTRUCTION}, {"role": "user", "content": normalize(ocr)}]


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download_source(source: Path) -> None:
    source.mkdir(exist_ok=True)
    for split, digest in SOURCE_SHA256.items():
        path = source / f"{split}.parquet"
        if path.exists() and sha256(path) == digest:
            continue
        url = f"https://huggingface.co/datasets/{DATA_ID}/resolve/{DATA_REVISION}/data/{split}-00000-of-00001.parquet"
        temporary = path.with_suffix(".partial")
        subprocess.run(["curl", "-fsSL", "--max-time", "60", "--retry", "1", url, "-o", str(temporary)], check=True)
        if sha256(temporary) != digest:
            raise RuntimeError(f"Source {split} differs from the pinned release.")
        temporary.replace(path)


def _read(source: Path, split: str) -> list[dict]:
    path = source / f"{split}.parquet"
    actual_hash = sha256(path)
    if actual_hash != SOURCE_SHA256[split]:
        raise ValueError(f"The {split} Parquet has SHA-256 {actual_hash}, different from the pinned source.")
    dataset = pq.read_table(path, columns=["ocr_output", "corrected_text"])
    return [
        {"id": f"{split}:{index}", "ocr": normalize(row["ocr_output"]), "corrected": normalize(row["corrected_text"])}
        for index, row in enumerate(dataset.to_pylist())
    ]


def prepare(source: Path, output: Path, include_test: bool = False) -> dict:
    """Write training conversations, evaluation pairs and their provenance."""
    partitions, audit = split_rows(_read(source, "train"), _read(source, "test"))
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for split, rows in partitions.items():
        if split == "test" and not include_test:
            continue
        path = output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as target:
            for row in rows:
                if split == "train":
                    corrected = row["corrected"]
                    answer = UNCHANGED if row["ocr"] == corrected else corrected
                    prompt = messages(row["ocr"]) + [{"role": "assistant", "content": answer}]
                    record = {"prompt": prompt}
                else:
                    record = row
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
        hashes[split] = sha256(path)
    audit.update(
        {
            "dataset": DATA_ID,
            "revision": DATA_REVISION,
            "source_sha256": SOURCE_SHA256,
            "counts": {split: len(rows) for split, rows in partitions.items()},
            "split_sha256": hashes,
        }
    )
    with (output / "audit.json").open("x", encoding="utf-8") as target:
        json.dump(audit, target, indent=2)
        target.write("\n")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--download", action="store_true", help="Fetch the pinned source files into --source")
    args = parser.parse_args()
    if args.download:
        download_source(args.source)
    prepare(args.source, args.output, args.include_test)


if __name__ == "__main__":
    main()
