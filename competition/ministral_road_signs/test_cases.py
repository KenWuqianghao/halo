"""Check GTSRB track assignment, option rendering and leakage detection."""

import base64
import hashlib
import io
import zipfile
from collections import Counter

import pytest
from PIL import Image

from competition.ministral_road_signs import cases
from competition.ministral_road_signs.cases import (
    DESCRIPTIONS,
    DISTRACTOR_GROUPS,
    SourceImage,
    build_rows,
    load_test_images,
    select_pilot,
    select_test,
    verify_split_images,
)


def ppm(color):
    red, green, blue = color
    return b"P6\n2 2\n255\n" + bytes((red, green, blue)) * 4


def training_images(classes=(0, 1)):
    return [
        SourceImage(
            f"GTSRB/Final_Training/Images/{cls:05d}/{track:05d}_{frame:05d}.ppm", cls, f"{cls:05d}/{track:05d}"
        )
        for cls in classes
        for track in range(8)
        for frame in range(7)
    ]


def test_pilot_samples_are_class_balanced_and_tracks_do_not_cross_splits():
    samples = training_images()
    picks = select_pilot(samples)
    assert picks == select_pilot(reversed(samples))

    train, dev = picks["train"], picks["dev"]
    assert Counter(image.class_id for image in train) == {0: 30, 1: 30}
    assert Counter(image.class_id for image in dev) == {0: 4, 1: 4}
    assert set(Counter(image.track for image in train).values()) == {6}
    assert set(Counter(image.track for image in dev).values()) == {2}
    assert {image.track for image in train}.isdisjoint(image.track for image in dev)


def test_options_map_to_meanings_and_png_hash_covers_embedded_bytes(tmp_path):
    source = training_images()[0]
    path = tmp_path / "train.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(source.member, b"P6\n4 2\n255\n" + bytes((12, 34, 56)) * 8)
    with zipfile.ZipFile(path) as archive:
        row = build_rows(archive, [source], "train")[0]

    assert len(DESCRIPTIONS) == len(set(DESCRIPTIONS)) == 43
    assert sorted(cls for group in DISTRACTOR_GROUPS for cls in group) == list(range(43))
    assert DESCRIPTIONS[0] == "Speed limit 20 km/h"
    assert row["id"] == "gtsrb-train-00000-00000-00000"
    assert row["track"] == "00000/00000"
    assert row["class_id"] == 0
    assert row["messages"][-1] == {"role": "assistant", "content": row["label"]}
    image, text = row["messages"][1]["content"]
    prefix, encoded = image["image"].split(",", 1)
    assert prefix == "data:image/png;base64"
    data = base64.b64decode(encoded, validate=True)
    assert hashlib.sha256(data).hexdigest() == row["image_sha256"]
    with Image.open(io.BytesIO(data)) as png:
        assert png.size == (112, 112)
        assert png.getpixel((0, 27)) == png.getpixel((0, 84)) == (128, 128, 128)
        assert png.getpixel((0, 28)) == png.getpixel((111, 83)) == (12, 34, 56)
    options = dict(line.split(". ", 1) for line in text["text"].splitlines()[1:])
    assert list(options) == list("ABCD")
    assert len(set(options.values())) == 4
    assert options[row["label"]] == "Speed limit 20 km/h"
    assert all(option.startswith("Speed limit ") for option in options.values())


def test_development_answer_letters_are_balanced_for_each_class(tmp_path):
    images = select_pilot(training_images())["dev"]
    path = tmp_path / "train.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for idx, source in enumerate(images):
            archive.writestr(source.member, ppm((idx, 0, 0)))
    with zipfile.ZipFile(path) as archive:
        rows = build_rows(archive, images, "dev")
    for class_id in (0, 1):
        assert Counter(row["label"] for row in rows if row["class_id"] == class_id) == dict.fromkeys("ABCD", 1)


def test_image_audit_rejects_cross_split_equal_pixels_with_different_encoding():
    train = [{"id": "train-1", "image_sha256": "png-a", "pixel_sha256": "same-rgb"}]
    dev = [{"id": "dev-1", "image_sha256": "png-b", "pixel_sha256": "same-rgb"}]
    with pytest.raises(ValueError, match="pixel_sha256.*train-1.*dev-1"):
        verify_split_images({"train": train, "dev": dev})


def test_test_archive_join_uses_csv_classes_and_selection_is_balanced(tmp_path):
    images = tmp_path / "images.zip"
    truth = tmp_path / "gt.zip"
    members = [f"{index:05d}.ppm" for index in range(44)]
    with zipfile.ZipFile(images, "w") as archive:
        for name in members:
            archive.writestr(f"GTSRB/Final_Test/Images/{name}", ppm((12, 34, 56)))
    with zipfile.ZipFile(truth, "w") as archive:
        data = "Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId\n"
        data += "".join(f"{name};2;2;0;0;1;1;{(index + 1) % 2}\n" for index, name in enumerate(members))
        archive.writestr("GT-final_test.csv", data)
    with zipfile.ZipFile(images) as archive, zipfile.ZipFile(truth) as gt:
        cases = load_test_images(archive, gt)
    assert cases[0] == SourceImage("GTSRB/Final_Test/Images/00000.ppm", 1, None)
    assert select_test(cases) == select_test(reversed(cases))
    assert Counter(case.class_id for case in select_test(cases)) == {0: 20, 1: 20}


def test_preparation_rejects_unofficial_test_archive_before_parsing(tmp_path, monkeypatch):
    train = tmp_path / "train.zip"
    test = tmp_path / "test.zip"
    truth = tmp_path / "truth.zip"
    train.write_bytes(b"training input")
    test.write_bytes(b"unofficial content")
    monkeypatch.setattr(cases, "TRAIN_SHA256", hashlib.sha256(b"training input").hexdigest())

    with pytest.raises(ValueError, match="official GTSRB release of GTSRB_Final_Test_Images"):
        cases.prepare(train, tmp_path / "output", test, truth)
