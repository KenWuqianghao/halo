"""Checks for CLEVR-CoGenT sampling, leakage detection, and archive reads."""

import io
import json
import zipfile

import httpx
import pyarrow.parquet as pq
import pytest

from competition.muse_cogent_counting.cases import (
    ImageIdentity,
    build_candidates,
    find_overlap,
    read_questions,
    save_train_parquet,
)
from competition.muse_cogent_counting.ranged_zip import ArchiveSource, RangedZip
from competition.muse_cogent_counting.score import question_prompt


def source_row(question_index, image_index, answer="3", final="count"):
    return {
        "split": "trainA",
        "question_index": question_index,
        "image_index": image_index,
        "image_filename": f"CLEVR_trainA_{image_index:06d}.png",
        "question": "How many objects are there?",
        "answer": answer,
        "program": [{"function": "scene"}, {"function": "relate"}, {"function": final}],
    }


def test_candidates_use_one_terminal_count_per_image_in_stable_order():
    rows = [
        source_row(1, 10),
        source_row(2, 10, answer="0"),
        source_row(3, 11, final="exist"),
        source_row(4, 12, answer="11"),
        source_row(5, 13, answer="10"),
        source_row(6, 14, answer="03"),
    ]

    cases, counts = build_candidates(rows, "trainA")
    reverse, _ = build_candidates(reversed(rows), "trainA")

    assert cases == reverse
    assert {case.image_index for case in cases} == {10, 13}
    assert {case.program_family for case in cases} == {"relational"}
    assert all(type(case.answer) is int for case in cases)
    assert next(case.answer for case in cases if case.image_index == 13) == 10
    assert counts == {
        "input_questions": 6,
        "non_count_questions": 1,
        "out_of_range_answers": 2,
        "eligible_questions": 3,
        "eligible_images": 2,
    }


def test_overlaps_match_exact_bytes_and_cross_split_near_duplicates():
    kept = [ImageIdentity("holdout-b", "holdout-b-000000", "other.png", "same", 0)]

    assert find_overlap(ImageIdentity("train", "train-1", "a.png", "same", 255), kept) == (
        "exact-sha256",
        kept[0],
    )
    assert find_overlap(ImageIdentity("train", "train-1", "a.png", "other", 7), kept) == (
        "near-dhash",
        kept[0],
    )
    assert find_overlap(ImageIdentity("train", "train-1", "a.png", "other", 15), kept) is None
    assert find_overlap(ImageIdentity("holdout-b", "holdout-b-1", "a.png", "other", 7), kept) is None


def test_range_reader_reads_selected_member_and_rejects_wrong_range():
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("wanted.png", b"fake-image-data")
        archive.writestr("unused.png", b"unselected" * 50)
    contents = stream.getvalue()
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        unused_start = archive.getinfo("unused.png").header_offset
        index_start = archive.start_dir

    source = ArchiveSource("https://test.invalid/images.zip", len(contents), '"pinned"')
    requests = []

    def serve(request):
        start, end = map(int, request.headers["range"].removeprefix("bytes=").split("-"))
        requests.append((start, end))
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {start}-{end}/{len(contents)}", "ETag": '"pinned"'},
            content=contents[start : end + 1],
        )

    with (
        httpx.Client(transport=httpx.MockTransport(serve)) as client,
        RangedZip(client, source, index_start) as archive,
    ):
        assert archive.read_many(["wanted.png"], workers=1) == [b"fake-image-data"]
    assert requests == [(index_start, len(contents) - 1), (0, unused_start - 1)]

    def wrong_range(request):
        response = serve(request)
        response.headers["Content-Range"] = f"bytes 0-{len(contents) - 1}/{len(contents)}"
        return response

    with (
        httpx.Client(transport=httpx.MockTransport(wrong_range)) as client,
        pytest.raises(ValueError, match="Content-Range"),
        RangedZip(client, source, index_start),
    ):
        pass


def test_training_parquet_keeps_image_bytes_and_uses_shared_prompt(tmp_path):
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"selected image")
    rows = [{"question": "How many cubes?", "answer": 10, "image": "image.png"}]

    save_train_parquet(tmp_path, rows)

    row = pq.read_table(tmp_path / "train.parquet").to_pylist()[0]
    assert row["image"] == b"selected image"
    assert row["reasoning_effort"] == "low"
    assert json.loads(row["messages"]) == [
        {"role": "user", "content": question_prompt("How many cubes?")},
        {"role": "assistant", "content": "K"},
    ]


def test_question_stream_reads_official_order_across_chunk_boundaries():
    rows = [source_row(1, 19) | {"question": "cube " * 15_000}, source_row(2, 20)]
    info = {"split": "trainA", "version": "1.0", "license": "Creative Commons Attribution (CC BY 4.0)"}
    data = json.dumps({"questions": rows, "info": info}).encode()

    assert list(read_questions(io.BytesIO(data), "trainA")) == rows
    with pytest.raises(ValueError, match="annotation metadata"):
        list(read_questions(io.BytesIO(data), "valA"))
