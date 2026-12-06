"""Freeze image-disjoint CLEVR-CoGenT v1.0 counting cases."""

import argparse
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from .ranged_zip import ArchiveSource, RangedZip
from .score import ANSWER_LABELS, question_prompt

RELEASE = "CLEVR_CoGenT_v1.0"
DATASET_URL = "https://cs.stanford.edu/people/jcjohns/clevr/"
LICENSE = "CC BY 4.0"
SOURCE_URL = "https://dl.fbaipublicfiles.com/clevr/"
QUESTIONS_FILE = f"{RELEASE}_no_images.zip"
QUESTIONS_SHA256 = "1b3a7de7624e4204cea9eb91c9125ebcebea8e92a9088606f6114ab39cedb9e5"
INDEX_START = 24_702_295_247
INDEX_SIZE = 17_359_846
INDEX_SHA256 = "a75d525e2953a0448754591b45557c942764d20345e4a41a6eda70642bb45517"
SELECTION_SALT = "halo-cogent-count-v1"
MAX_DHASH_DISTANCE = 3
SPLITS = (("holdout-a", "valA", 360), ("holdout-b", "valB", 360), ("dev", "trainA", 200), ("train", "trainA", 1200))
QUESTION_DOCUMENT = re.compile(r'\s*\{\s*"questions"\s*:\s*\[')
WHITESPACE = re.compile(r"\s*")
QUESTION_CHUNK_SIZE = 64 * 1024


IMAGE_ARCHIVE = ArchiveSource(f"{SOURCE_URL}{RELEASE}.zip", 24_719_655_191, '"a2125a3153354b3b09849befcdd79ad1-1572"')


@dataclass(frozen=True)
class SourceCase:
    source_split: str
    image_index: int
    question_index: int
    question: str
    answer: int
    program_family: str

    @property
    def image_path(self) -> str:
        return f"images/{self.source_split}/CLEVR_{self.source_split}_{self.image_index:06d}.png"

    @property
    def archive_member(self) -> str:
        return f"{RELEASE}/{self.image_path}"


@dataclass(frozen=True)
class ImageIdentity:
    split: str
    id: str
    image: str
    sha256: str
    dhash: int


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sample_key(kind: str, split: str, index: int) -> bytes:
    return hashlib.sha256(f"{SELECTION_SALT}:{kind}:{split}:{index}".encode()).digest()


def _program_family(program: list[dict]) -> str:
    functions = {node["function"] for node in program}
    if functions & {"intersect", "union"}:
        return "set_operation"
    if any(function.startswith("same_") for function in functions):
        return "same_attribute"
    if "relate" in functions:
        return "relational"
    if any(function.startswith("filter_") for function in functions):
        return "attribute_filter"
    return "scene_count"


def build_candidates(rows: Iterable[dict], source_split: str) -> tuple[list[SourceCase], dict]:
    """Pick one eligible question per scene and order scenes by salted SHA-256."""
    by_image = {}
    counts = dict.fromkeys(
        ("input_questions", "non_count_questions", "out_of_range_answers", "eligible_questions", "eligible_images"), 0
    )
    valid_answers = {str(answer): answer for answer in range(len(ANSWER_LABELS))}
    for row in rows:
        counts["input_questions"] += 1
        if not row["program"] or row["program"][-1]["function"] != "count":
            counts["non_count_questions"] += 1
            continue
        answer = valid_answers.get(str(row["answer"]))
        if answer is None:
            counts["out_of_range_answers"] += 1
            continue
        counts["eligible_questions"] += 1
        image_index = row["image_index"]
        question_index = row["question_index"]
        case = SourceCase(
            source_split, image_index, question_index, row["question"], answer, _program_family(row["program"])
        )
        if row["split"] != source_split or case.image_path.rsplit("/", 1)[1] != row["image_filename"]:
            raise ValueError(f"Mismatched CLEVR image identity for {source_split} question {question_index}.")
        key = _sample_key("question", source_split, question_index)
        previous = by_image.get(image_index)
        if previous is None or key < previous[0]:
            by_image[image_index] = (key, case)
    counts["eligible_images"] = len(by_image)
    order = sorted(by_image, key=lambda index: _sample_key("image", source_split, index))
    return [by_image[index][1] for index in order], counts


def read_questions(stream: BinaryIO, source_split: str) -> Iterator[dict]:
    """Stream the official question array and verify the release metadata."""
    reader = io.TextIOWrapper(stream, encoding="utf-8")
    decoder = json.JSONDecoder()
    buffer = reader.read(QUESTION_CHUNK_SIZE)
    header = QUESTION_DOCUMENT.match(buffer)
    if header is None:
        raise ValueError(f"Unexpected CLEVR question document for {source_split}.")
    position = header.end()
    separator = ""
    while True:
        if len(buffer) - position < 4096:
            buffer = buffer[position:] + reader.read(QUESTION_CHUNK_SIZE)
            position = 0
        position = WHITESPACE.match(buffer, position).end()
        if buffer[position : position + 1] == "]":
            tail = (buffer[position + 1 :] + reader.read()).strip()
            if not tail.startswith(","):
                raise ValueError(f"CLEVR question metadata is missing for {source_split}.")
            info = json.loads("{" + tail[1:])["info"]
            if info["split"] != source_split or info["version"] != "1.0" or LICENSE not in info["license"]:
                raise ValueError(f"CLEVR annotation metadata does not match the pinned release for {source_split}.")
            return
        if separator and buffer[position : position + 1] != separator:
            raise ValueError(f"Missing question separator for {source_split}.")
        position = WHITESPACE.match(buffer, position + len(separator)).end()
        while True:
            try:
                row, position = decoder.raw_decode(buffer, position)
                break
            except json.JSONDecodeError:
                chunk = reader.read(QUESTION_CHUNK_SIZE)
                if not chunk:
                    raise
                buffer = buffer[position:] + chunk
                position = 0
        yield row
        separator = ","


def _question_archive(client: httpx.Client, source_dir: Path) -> Path:
    source_dir.mkdir(parents=True, exist_ok=True)
    path = source_dir / QUESTIONS_FILE
    if not path.exists():
        with TemporaryDirectory(dir=source_dir) as tmp:
            staged = Path(tmp) / QUESTIONS_FILE
            with client.stream("GET", SOURCE_URL + QUESTIONS_FILE) as response, staged.open("wb") as stream:
                response.raise_for_status()
                for chunk in response.iter_bytes():
                    stream.write(chunk)
            if _file_sha256(staged) != QUESTIONS_SHA256:
                raise ValueError("Downloaded CLEVR question ZIP differs from the pinned release.")
            staged.rename(path)
    elif _file_sha256(path) != QUESTIONS_SHA256:
        raise ValueError(f"Cached CLEVR question ZIP differs from the pinned release. Remove {path} and retry.")
    return path


def _image_dhash(data: bytes) -> int:
    with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
        reduced = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = reduced.tobytes()
    signature = 0
    for row in range(8):
        for column in range(8):
            left = row * 9 + column
            signature = (signature << 1) | (pixels[left] > pixels[left + 1])
    return signature


def find_overlap(candidate: ImageIdentity, accepted: list[ImageIdentity]) -> tuple[str, ImageIdentity] | None:
    for prior in accepted:
        if candidate.sha256 == prior.sha256:
            return "exact-sha256", prior
    for prior in accepted:
        if candidate.split != prior.split and (candidate.dhash ^ prior.dhash).bit_count() <= MAX_DHASH_DISTANCE:
            return "near-dhash", prior
    return None


def _freeze_split(
    split: str,
    count: int,
    cases: Iterator[SourceCase],
    archive: RangedZip,
    target: Path,
    accepted: list[ImageIdentity],
    exclusions: list[dict],
    workers: int,
) -> list[dict]:
    rows = []
    while len(rows) < count:
        batch = list(islice(cases, min(48, count - len(rows))))
        if not batch:
            raise ValueError(f"Only {len(rows)} independent images for {split}; expected {count}.")
        data = archive.read_many([case.archive_member for case in batch], workers=workers)
        for case, png in zip(batch, data, strict=True):
            record_id = f"{split}-{case.question_index:06d}"
            identity = ImageIdentity(split, record_id, case.image_path, _sha256(png), _image_dhash(png))
            overlap = find_overlap(identity, accepted)
            if overlap is not None:
                reason, prior = overlap
                exclusions.append(
                    {
                        "id": record_id,
                        "image": case.image_path,
                        "reason": reason,
                        "prior_id": prior.id,
                        "prior_image": prior.image,
                    }
                )
                continue
            image_path = target / case.image_path
            image_path.parent.mkdir(parents=True, exist_ok=True)
            image_path.write_bytes(png)
            accepted.append(identity)
            rows.append(
                {
                    "id": record_id,
                    "condition": case.source_split[-1],
                    "image": case.image_path,
                    "image_sha256": identity.sha256,
                    "question": case.question,
                    "answer": case.answer,
                    "question_index": case.question_index,
                    "image_index": case.image_index,
                    "program_family": case.program_family,
                }
            )
    return rows


def save_train_parquet(target: Path, rows: list[dict]) -> None:
    schema = pa.schema([("messages", pa.string()), ("image", pa.binary()), ("reasoning_effort", pa.string())])
    with pq.ParquetWriter(target / "train.parquet", schema, compression="snappy") as writer:
        iterator = iter(rows)
        while batch := list(islice(iterator, 48)):
            records = []
            for row in batch:
                messages = [
                    {"role": "user", "content": question_prompt(row["question"])},
                    {"role": "assistant", "content": ANSWER_LABELS[row["answer"]]},
                ]
                records.append(
                    {
                        "messages": json.dumps(messages, ensure_ascii=False),
                        "image": (target / row["image"]).read_bytes(),
                        "reasoning_effort": "low",
                    }
                )
            writer.write_table(pa.Table.from_pylist(records, schema=schema))


def prepare(sources: Path, destination: Path, workers: int) -> dict:
    """Create all split files and their audit in a new output directory."""
    if destination.exists():
        raise FileExistsError(f"Use a new output directory: {destination} already exists.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=60, follow_redirects=True) as client, TemporaryDirectory(dir=destination.parent) as temp:
        target = Path(temp) / "dataset"
        target.mkdir()
        candidates = {}
        source_counts = {}
        with zipfile.ZipFile(_question_archive(client, sources)) as questions:
            for _, source_split, _ in SPLITS:
                if source_split in candidates:
                    continue
                member = f"{RELEASE}/questions/CLEVR_{source_split}_questions.json"
                with questions.open(member) as stream:
                    rows, source_counts[source_split] = build_candidates(
                        read_questions(stream, source_split), source_split
                    )
                candidates[source_split] = iter(rows)
        accepted = []
        exclusions = []
        sha256 = {}
        counts = {}
        with RangedZip(client, IMAGE_ARCHIVE, INDEX_START) as archive:
            if _sha256(archive.index[:INDEX_SIZE]) != INDEX_SHA256:
                raise ValueError("Image ZIP64 central directory differs from the pinned release.")
            for split, source_split, count in SPLITS:
                rows = _freeze_split(
                    split, count, candidates[source_split], archive, target, accepted, exclusions, workers
                )
                path = target / f"{split}.jsonl"
                with path.open("w", encoding="utf-8", newline="\n") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                sha256[path.name] = _file_sha256(path)
                counts[split] = {
                    "source_split": source_split,
                    "rows": len(rows),
                    "answers": Counter(str(row["answer"]) for row in rows),
                    "program_families": Counter(row["program_family"] for row in rows),
                }
                if split == "train":
                    save_train_parquet(target, rows)
                    sha256["train.parquet"] = _file_sha256(target / "train.parquet")
        summary = {
            "source": {
                "dataset": RELEASE,
                "url": DATASET_URL,
                "license": LICENSE,
                "annotations": {"url": SOURCE_URL + QUESTIONS_FILE, "sha256": QUESTIONS_SHA256},
                "images": {
                    "url": IMAGE_ARCHIVE.url,
                    "size_bytes": IMAGE_ARCHIVE.size,
                    "etag": IMAGE_ARCHIVE.etag,
                    "central_directory_sha256": INDEX_SHA256,
                },
            },
            "filter": {
                "order": [split for split, _, _ in SPLITS],
                "selection_salt": SELECTION_SALT,
                "near_duplicate_dhash_distance": MAX_DHASH_DISTANCE,
            },
            "source_counts": source_counts,
            "counts": counts,
            "exclusions": exclusions,
            "sha256": sha256,
            "image_manifest": [
                {
                    "id": identity.id,
                    "split": identity.split,
                    "image": identity.image,
                    "archive_member": f"{RELEASE}/{identity.image}",
                    "sha256": identity.sha256,
                    "dhash": f"{identity.dhash:016x}",
                }
                for identity in accepted
            ],
        }
        (target / "audit.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        target.rename(destination)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    audit = prepare(args.sources, args.destination, args.workers)
    sys.stdout.write(json.dumps(audit["counts"], indent=2) + "\n")
