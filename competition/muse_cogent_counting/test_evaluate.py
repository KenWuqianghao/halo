"""Regression tests for evaluator inputs and forced-choice token boundaries."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from competition.muse_cogent_counting.evaluate import (
    MODEL,
    REVISION,
    adapter_identity,
    next_tokens,
    read_cases,
    read_image,
    score_processed_batch,
    write_report,
)


def test_answer_tokens_must_append_without_rewriting_prefix():
    def tokenizer(text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": {"header": [1, 2], "headerA": [1, 2, 45], "headerB": [1, 31]}[text]}

    assert next_tokens(tokenizer, "header", ("A",)) == [45]
    with pytest.raises(ValueError, match="one next token"):
        next_tokens(tokenizer, "header", ("A", "B"))


def test_distinct_letters_cannot_alias():
    def tokenizer(text, **kwargs):
        return {"input_ids": [1] if text == "header" else [1, 45]}

    with pytest.raises(ValueError, match="distinct"):
        next_tokens(tokenizer, "header", ("A", "B"))


def test_left_padding_uses_last_real_token_and_positions_start_at_zero():
    ids = torch.tensor([[0, 8, 3], [7, 4, 3]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 1]])

    def model(input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
        assert torch.equal(input_ids, ids)
        assert torch.equal(attention_mask, mask)
        assert position_ids.tolist() == [[0, 0, 1], [0, 1, 2]]
        assert logits_to_keep == 1
        assert not use_cache
        return SimpleNamespace(logits=torch.tensor([[[11.0, 2.0, 13.0]], [[31.0, 2.0, 33.0]]]))

    result = score_processed_batch(model, {"input_ids": ids, "attention_mask": mask}, [2, 0], 3)
    assert result == [[13.0, 11.0], [33.0, 31.0]]


@pytest.mark.parametrize(
    ("ids", "mask"),
    [
        ([[8, 3, 0]], [[1, 1, 0]]),
        ([[0, 8, 9]], [[0, 1, 1]]),
        ([[8, 0, 3]], [[1, 0, 1]]),
    ],
)
def test_last_column_must_be_the_real_answer_boundary(ids, mask):
    inputs = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
    with pytest.raises(ValueError, match="answer boundary"):
        score_processed_batch(None, inputs, [0], 3)


def _fixture(tmp_path: Path) -> tuple[dict, bytes]:
    pixels = b"fixture image bytes"
    folder = tmp_path / "images"
    folder.mkdir()
    image = folder / "example.png"
    image.write_bytes(pixels)
    case = {
        "id": "dev-1",
        "condition": "A",
        "image": "images/example.png",
        "image_sha256": hashlib.sha256(pixels).hexdigest(),
        "question": "How many blocks?",
        "answer": 2,
        "question_index": 3,
        "image_index": 1,
        "program_family": "count",
    }
    return case, pixels


def test_read_cases_binds_manifest_and_rejects_duplicate_or_cross_split_rows(tmp_path):
    case, _ = _fixture(tmp_path)
    path = tmp_path / "dev.jsonl"
    data = (json.dumps(case) + "\n").encode()
    path.write_bytes(data)
    assert read_cases(path, "dev") == ([case], hashlib.sha256(data).hexdigest())
    with pytest.raises(ValueError, match="holdout-b"):
        read_cases(path, "holdout-b")
    path.write_bytes(data * 2)
    with pytest.raises(ValueError, match="dev-1"):
        read_cases(path, "dev")


def test_image_bytes_are_checked_and_cannot_leave_data_root(tmp_path):
    case, content = _fixture(tmp_path)
    assert read_image(tmp_path, case) == content
    with pytest.raises(ValueError, match="dev-1"):
        read_image(tmp_path, {**case, "image_sha256": "0" * 64})
    with pytest.raises(ValueError, match="dev-1"):
        read_image(tmp_path, {**case, "image": "../elsewhere.png"})
    (tmp_path / "images" / "escape").symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match="dev-1"):
        read_image(tmp_path, {**case, "image": "images/escape/elsewhere.png"})


def test_adapter_identity_hashes_config_and_weights_and_checks_base(tmp_path):
    settings = {"base_model_name_or_path": MODEL, "revision": REVISION}
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps(settings))
    weights = tmp_path / "adapter_model.safetensors"
    weights.write_bytes(b"weights")
    identity = adapter_identity(tmp_path)
    assert identity["config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert identity["weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    weights.write_bytes(b"different weights")
    assert adapter_identity(tmp_path)["sha256"] != identity["sha256"]
    config.write_text(json.dumps({**settings, "revision": "other"}))
    with pytest.raises(ValueError, match="pinned Muse Glimmer base"):
        adapter_identity(tmp_path)


def test_report_requires_a_fresh_path(tmp_path):
    path = tmp_path / "scored.json"
    write_report(path, {"metrics": {"correct": 1, "total": 1}})
    with pytest.raises(FileExistsError):
        write_report(path, {"metrics": {"correct": 0, "total": 1}})
    assert json.loads(path.read_bytes()) == {"metrics": {"correct": 1, "total": 1}}
    assert list(tmp_path.iterdir()) == [path]
