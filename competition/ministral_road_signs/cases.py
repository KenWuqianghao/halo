"""Freeze class-balanced GTSRB sign recognition cases with physical track separation."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import struct
import sys
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import chain
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps
from PIL import __version__ as pillow_version

SOURCE_PAGE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html"
BENCHMARK = "https://github.com/houbensebastian/GermanTrafficSignBenchmarks"
TRAIN_SHA256 = "d32ac4b5fa9a1cbd1994768413902e8193599d9434cf0a8eb9cfd00a6d3a290c"
TRAIN_NAME = "GTSRB_Final_Training_Images.zip"
TEST_NAME = "GTSRB_Final_Test_Images.zip"
TRUTH_NAME = "GTSRB_Final_Test_GT.zip"
# The torchvision loader records these digests for the benchmark authors' archives.
TEST_MD5 = "c7e4e6327067d32654124b0fe9e82185"
TRUTH_MD5 = "fe31e9c9270bbcd7b84b7f21a9d9d9e5"
SEED = "halo-gtsrb-42-v1"
TRAIN_PATTERN = re.compile(r"GTSRB/Final_Training/Images/([0-9]{5})/([0-9]{5})_([0-9]{5})\.ppm")
TEST_PATTERN = re.compile(r"GTSRB/Final_Test/Images/[0-9]{5}\.ppm")
PILOT_SIZES = (("dev", 2, 2), ("train", 5, 6))
TEST_PER_CLASS = 20
LETTERS = "ABCD"
IMAGE_SIZE = (112, 112)
PAD_COLOR = (128, 128, 128)
SYSTEM_PROMPT = "Identify the traffic sign in the image. Reply with exactly one option letter."
DESCRIPTIONS = (
    "Speed limit 20 km/h",
    "Speed limit 30 km/h",
    "Speed limit 50 km/h",
    "Speed limit 60 km/h",
    "Speed limit 70 km/h",
    "Speed limit 80 km/h",
    "End of the 80 km/h speed limit",
    "Speed limit 100 km/h",
    "Speed limit 120 km/h",
    "No overtaking",
    "No overtaking by vehicles over 3.5 tonnes",
    "Priority at the next intersection",
    "Priority road",
    "Give way",
    "Stop",
    "No vehicles permitted",
    "No vehicles over 3.5 tonnes",
    "No entry",
    "General danger warning",
    "Dangerous bend to the left",
    "Dangerous bend to the right",
    "Dangerous double bend",
    "Uneven road",
    "Slippery road",
    "Road narrows on the right",
    "Road works",
    "Traffic signals ahead",
    "Pedestrian crossing ahead",
    "Children crossing",
    "Bicycle crossing",
    "Ice or snow warning",
    "Wild animals crossing",
    "End of all speed and overtaking restrictions",
    "Turn right ahead",
    "Turn left ahead",
    "Straight ahead only",
    "Straight ahead or turn right",
    "Straight ahead or turn left",
    "Keep right",
    "Keep left",
    "Roundabout",
    "End of the no overtaking restriction",
    "End of the no overtaking restriction for vehicles over 3.5 tonnes",
)
DISTRACTOR_GROUPS = (
    (0, 1, 2, 3, 4, 5, 7, 8),
    (6, 32, 41, 42),
    (9, 10, 15, 16, 17),
    (11, 12, 13, 14),
    (19, 20, 21, 22, 23, 24),
    (18, 25, 26, 27, 28, 29, 30, 31),
    (33, 34, 35, 36, 37, 38, 39, 40),
)
DISTRACTORS = tuple(next(group for group in DISTRACTOR_GROUPS if cls in group) for cls in range(len(DESCRIPTIONS)))


@dataclass(frozen=True)
class SourceImage:
    member: str
    class_id: int
    track: str | None


def _rank(domain: str, *parts: str) -> bytes:
    return hashlib.sha256(":".join((SEED, domain, *parts)).encode()).digest()


def _sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _load_training_images(archive: zipfile.ZipFile) -> list[SourceImage]:
    images = []
    for name in archive.namelist():
        match = TRAIN_PATTERN.fullmatch(name)
        if match is not None:
            cls, track, _ = match.groups()
            images.append(SourceImage(name, int(cls), f"{cls}/{track}"))
    if len({image.member for image in images}) != len(images):
        raise ValueError("Training ZIP contains duplicate image members.")
    return images


def load_test_images(archive: zipfile.ZipFile, truth: zipfile.ZipFile) -> list[SourceImage]:
    """Join official held-out images to ground truth by full filename."""
    names = [name for name in archive.namelist() if TEST_PATTERN.fullmatch(name)]
    members = {PurePosixPath(name).name: name for name in names}
    tables = [name for name in truth.namelist() if PurePosixPath(name).name.lower() == "gt-final_test.csv"]
    if len(tables) != 1 or len(names) != len(members):
        raise ValueError("Expected one test ground truth CSV and unique filenames in the test images ZIP.")
    records = csv.DictReader(
        io.StringIO(truth.read(tables[0]).decode("utf-8-sig")), delimiter=";", skipinitialspace=True
    )
    if not {"Filename", "ClassId"}.issubset(records.fieldnames or ()):
        raise ValueError("Test ground truth CSV must contain Filename and ClassId columns.")
    images = []
    for row in records:
        filename = row["Filename"]
        member = members.pop(filename, None)
        if member is None:
            raise ValueError(f"Missing or repeated test image for {filename}.")
        images.append(SourceImage(member, int(row["ClassId"]), None))
    if members:
        raise ValueError(f"{len(members)} test images have no matching ground truth.")
    return images


def select_pilot(images: Iterable[SourceImage]) -> dict[str, list[SourceImage]]:
    """Allocate whole physical tracks within each class, then select frames."""
    by_class = defaultdict(lambda: defaultdict(list))
    for image in images:
        by_class[image.class_id][image.track].append(image)
    selected = {split: [] for split, _, _ in PILOT_SIZES}
    for cls, tracks in sorted(by_class.items()):
        ranked_tracks = sorted(tracks, key=lambda track: _rank("track", track))
        start = 0
        for split, track_count, frame_count in PILOT_SIZES:
            selected_tracks = ranked_tracks[start : start + track_count]
            if len(selected_tracks) != track_count:
                raise ValueError(f"Not enough disjoint physical tracks for class {cls} in {split}.")
            start += track_count
            for track in selected_tracks:
                frames = sorted(tracks[track], key=lambda image: _rank("frame", image.member))
                if len(frames) < frame_count:
                    raise ValueError(f"Not enough frames in selected physical track {track}.")
                selected[split].extend(frames[:frame_count])
    return selected


def select_test(images: Iterable[SourceImage]) -> list[SourceImage]:
    """Choose the first twenty held-out images per class in salted SHA-256 order."""
    by_class = defaultdict(list)
    for image in images:
        by_class[image.class_id].append(image)
    selected = []
    for cls, rows in sorted(by_class.items()):
        if len(rows) < TEST_PER_CLASS:
            raise ValueError(f"Not enough test rows for class {cls}; need {TEST_PER_CLASS}.")
        selected.extend(sorted(rows, key=lambda image: _rank("test-sample", image.member))[:TEST_PER_CLASS])
    return selected


def _pixel_sha256(image: Image.Image) -> str:
    return hashlib.sha256(struct.pack(">II", *image.size) + image.tobytes()).hexdigest()


def _encode_image(source: bytes) -> tuple[bytes, str, str]:
    with Image.open(io.BytesIO(source), formats=["PPM"]) as image:
        if image.mode != "RGB":
            raise ValueError("Expected an RGB PPM image.")
        source_pixels = _pixel_sha256(image)
        normalized = ImageOps.pad(image, IMAGE_SIZE, method=Image.Resampling.LANCZOS, color=PAD_COLOR)
        png = io.BytesIO()
        normalized.save(png, format="PNG", compress_level=6)
        return png.getvalue(), _pixel_sha256(normalized), source_pixels


def build_rows(archive: zipfile.ZipFile, selected: list[SourceImage], split: str) -> list[dict]:
    rows = []
    positions = Counter()
    classes = sorted({image.class_id for image in selected}, key=lambda cls: _rank("class-rotation", str(cls)))
    class_rotation = {cls: idx for idx, cls in enumerate(classes)}
    for image in sorted(selected, key=lambda image: _rank("answer-position", image.member)):
        cls = image.class_id
        position = (class_rotation[cls] + positions[cls]) % len(LETTERS)
        positions[cls] += 1
        row_id = f"gtsrb-{split}-{cls:05d}-{PurePosixPath(image.member).stem.replace('_', '-')}"
        alternatives = sorted(
            (candidate for candidate in DISTRACTORS[cls] if candidate != cls),
            key=lambda candidate: _rank("distractor", image.member, str(candidate)),
        )[: len(LETTERS) - 1]
        alternatives.insert(position, cls)
        answer = LETTERS[position]
        options = "\n".join(
            f"{letter}. {DESCRIPTIONS[candidate]}" for letter, candidate in zip(LETTERS, alternatives, strict=True)
        )
        question = f"Which German traffic sign is shown?\n{options}"
        source = archive.read(image.member)
        png, pixels, source_pixels = _encode_image(source)
        payload = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        rows.append(
            {
                "id": row_id,
                "split": split,
                "class_id": cls,
                "track": image.track,
                "label": answer,
                "source_member": image.member,
                "source_sha256": hashlib.sha256(source).hexdigest(),
                "image_sha256": hashlib.sha256(png).hexdigest(),
                "pixel_sha256": pixels,
                "source_pixel_sha256": source_pixels,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [{"type": "image", "image": payload}, {"type": "text", "text": question}],
                    },
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    return rows


def verify_split_images(splits: dict[str, list[dict]]) -> dict:
    """Reject images shared across splits, checking PNG bytes and dimension-prefixed RGB pixels."""
    result = {}
    for field in ("image_sha256", "pixel_sha256", "source_pixel_sha256"):
        seen = {}
        within_split = Counter()
        for split, rows in splits.items():
            for row in rows:
                prior = seen.get(row[field])
                if prior is not None:
                    other_split, other_id = prior
                    if other_split != split:
                        raise ValueError(f"Cross-split {field} overlap: {other_id} and {row['id']}.")
                    within_split[split] += 1
                else:
                    seen[row[field]] = (split, row["id"])
        result[field] = {"cross_split": 0, "within_split": dict(within_split)}
    return result


def _source(path: Path, name: str, *, expected_md5: str | None = None) -> dict:
    if expected_md5 is not None:
        with path.open("rb") as stream:
            md5 = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
        if md5 != expected_md5:
            raise ValueError(f"Archive does not match the official GTSRB release of {name}.")
    return {"official_name": name, "sha256": _sha256(path), "size_bytes": path.stat().st_size}


def _verify_classes(images: list[SourceImage], name: str) -> None:
    if {image.class_id for image in images} != set(range(len(DESCRIPTIONS))):
        raise ValueError(f"{name} does not contain all 43 GTSRB classes.")


def prepare(train_path: Path, output: Path, test_path: Path | None = None, gt_path: Path | None = None) -> dict:
    """Prepare the pilot or held-out split from separately supplied local archives."""
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output} already exists.")
    if (test_path is None) != (gt_path is None):
        raise ValueError("Test preparation requires both the official image and ground truth ZIPs.")
    sources = {"train": _source(train_path, TRAIN_NAME)}
    if sources["train"]["sha256"] != TRAIN_SHA256:
        raise ValueError("Training ZIP SHA-256 does not match the official GTSRB final training release.")
    if test_path is not None:
        sources.update(
            {
                "test": _source(test_path, TEST_NAME, expected_md5=TEST_MD5),
                "test_gt": _source(gt_path, TRUTH_NAME, expected_md5=TRUTH_MD5),
            }
        )
    with zipfile.ZipFile(train_path) as archive:
        training = _load_training_images(archive)
        _verify_classes(training, TRAIN_NAME)
        splits = {split: build_rows(archive, images, split) for split, images in select_pilot(training).items()}
    if test_path is not None:
        with zipfile.ZipFile(test_path) as archive, zipfile.ZipFile(gt_path) as truth:
            test = load_test_images(archive, truth)
            _verify_classes(test, TEST_NAME)
            splits["test"] = build_rows(archive, select_test(test), "test")
    comparison = verify_split_images(splits)
    pilot_tracks = {split: {row["track"] for row in splits[split]} for split, _, _ in PILOT_SIZES}
    if pilot_tracks["train"] & pilot_tracks["dev"]:
        raise ValueError("A physical training track appears in both train and development.")
    audit = {
        "dataset": "German Traffic Sign Recognition Benchmark (GTSRB), final IJCNN 2011 release",
        "benchmark": BENCHMARK,
        "archive_page": SOURCE_PAGE,
        "source": sources,
        "seed": SEED,
        "selection": {
            "pilot": "Rank tracks within class by salted SHA-256, reserve dev tracks first, then rank frames by salted SHA-256.",
            "pilot_sizes": {
                split: {"tracks_per_class": tracks, "frames_per_track": frames}
                for split, tracks, frames in PILOT_SIZES
            },
            "test": f"Join official filenames to GT and take {TEST_PER_CLASS} per class by salted SHA-256 filename order.",
            "answer_positions": "Rank member IDs by salted SHA-256 within each class and cycle the four positions.",
            "distractor_groups": DISTRACTOR_GROUPS,
        },
        "image_encoding": {
            "method": "Resize the whole RGB PPM crop with Lanczos, preserving aspect ratio; center on neutral gray and encode as PNG.",
            "size": IMAGE_SIZE,
            "padding_rgb": PAD_COLOR,
            "pixel_hash": "Big-endian width and height followed by RGB bytes, for the source and normalized image.",
            "pillow": pillow_version,
            "zlib": zlib.ZLIB_RUNTIME_VERSION,
        },
        "overlap": comparison | {"train_dev_tracks": 0},
        "counts": {
            split: {
                "rows": len(rows),
                "classes": Counter(row["class_id"] for row in rows),
                "answer_letters": Counter(row["label"] for row in rows),
                "tracks": len(pilot_tracks.get(split, ())),
            }
            for split, rows in splits.items()
        },
        "images": {
            row["id"]: {
                field: row[field]
                for field in ("source_member", "source_sha256", "image_sha256", "pixel_sha256", "source_pixel_sha256")
            }
            for row in chain.from_iterable(splits.values())
        },
        "sha256": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp) / "data"
        target.mkdir()
        output_splits = ("test",) if test_path is not None else ("train", "dev")
        for split in output_splits:
            with (target / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
                for row in splits[split]:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
            audit["sha256"][f"{split}.jsonl"] = _sha256(target / f"{split}.jsonl")
        (target / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        target.rename(output)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("pilot", "test"):
        subparser = modes.add_parser(mode)
        subparser.add_argument("--train-zip", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        if mode == "test":
            subparser.add_argument("--test-zip", type=Path, required=True)
            subparser.add_argument("--gt-zip", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.train_zip, args.output, getattr(args, "test_zip", None), getattr(args, "gt_zip", None))
    summary = {
        "rows": {split: counts["rows"] for split, counts in result["counts"].items()},
        "sha256": result["sha256"],
    }
    sys.stdout.write(json.dumps(summary) + "\n")
