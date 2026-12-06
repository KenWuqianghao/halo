"""Tests for the frozen road sign evaluator protocol."""

import base64
import hashlib
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from competition.ministral_road_signs.evaluate import (
    LABELS,
    MODEL,
    REVISION,
    adapter_identity,
    load_rows,
    prepare_history,
    resolve_choice_tokens,
    score_processed_batch,
)


def _row():
    buffer = BytesIO()
    Image.new("RGB", (28, 56), "red").save(buffer, format="PNG")
    pixels = buffer.getvalue()
    image = {"type": "image", "image": f"data:image/png;base64,{base64.b64encode(pixels).decode()}"}
    return {
        "id": "dev-1",
        "split": "dev",
        "class_id": 12,
        "label": "D",
        "image_sha256": hashlib.sha256(pixels).hexdigest(),
        "track": "00001",
        "messages": [
            {"role": "system", "content": "Answer as instructed."},
            {"role": "user", "content": [image, {"type": "text", "text": "Which sign is this?"}]},
            {"role": "assistant", "content": "D"},
        ],
    }


def test_image_free_drops_only_the_image_and_both_modes_omit_the_assistant():
    row = _row()
    vision, images = prepare_history(row, image_free=False)
    control, no_images = prepare_history(row, image_free=True)
    assert [message["role"] for message in vision] == ["system", "user"]
    assert vision[1]["content"][0] == {"type": "image"}
    assert vision[0] == control[0]
    assert vision[1]["content"][1:] == control[1]["content"]
    assert [image.size for image in images] == [(28, 56)]
    assert no_images == []
    assert row["messages"][1]["content"][0]["image"].startswith("data:image/png;base64,")


@pytest.mark.parametrize("image_free", [True, False])
def test_image_hash_checked_in_both_modes(image_free):
    with pytest.raises(ValueError, match="dev-1"):
        prepare_history({**_row(), "image_sha256": "0" * 64}, image_free=image_free)


def test_frozen_rows_are_hashed_and_wrong_references_are_rejected(tmp_path):
    row = _row()
    path = tmp_path / "split.jsonl"
    exact = (json.dumps(row) + "\n").encode()
    path.write_bytes(exact)
    assert load_rows(path, "dev") == ([row], hashlib.sha256(exact).hexdigest())
    with pytest.raises(ValueError, match="test"):
        load_rows(path, "test")
    path.write_bytes(exact * 2)
    with pytest.raises(ValueError, match="duplicate"):
        load_rows(path, "dev")
    row["messages"][2]["content"] = "A"
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="reference"):
        load_rows(path, "dev")


@pytest.mark.parametrize(("invalid", "error"), [([7, 18], "append"), ([1, 3, 10], "distinct")])
def test_choice_ids_require_one_distinct_appended_token(invalid, error):
    def tokenizer(text, *, add_special_tokens):
        assert add_special_tokens is False
        tokens = [1, 3] if text == "prompt" else [1, 3, 10 + LABELS.index(text[-1])]
        return {"input_ids": invalid if text == "promptB" else tokens}

    with pytest.raises(ValueError, match=error):
        resolve_choice_tokens(tokenizer, "prompt")


def test_left_padded_forward_uses_end_of_prompt_and_row_positions():
    ids = torch.tensor([[0, 0, 1, 3], [5, 2, 1, 3]])
    mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])

    def model(input_ids, attention_mask, position_ids, logits_to_keep, use_cache):
        assert torch.equal(input_ids, ids)
        assert torch.equal(attention_mask, mask)
        assert position_ids.tolist() == [[0, 0, 0, 1], [0, 1, 2, 3]]
        assert logits_to_keep == 1
        assert not use_cache
        return SimpleNamespace(logits=torch.tensor([[[0.0, 1.0, 2.0, 3.0, 4.0]], [[4.0, 3.0, 2.0, 1.0, 0.0]]]))

    assert score_processed_batch(model, {"input_ids": ids, "attention_mask": mask}, [0, 2, 3, 4], 3) == [
        {"A": 0.0, "B": 2.0, "C": 3.0, "D": 4.0},
        {"A": 4.0, "B": 2.0, "C": 1.0, "D": 0.0},
    ]


@pytest.mark.parametrize(("ids", "mask"), [([[1, 3, 0]], [[1, 1, 0]]), ([[0, 1, 4]], [[0, 1, 1]])])
def test_rejects_a_padded_or_wrong_final_token(ids, mask):
    inputs = {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
    with pytest.raises(ValueError, match="final"):
        score_processed_batch(None, inputs, [0, 1, 2, 3], 3)


def test_adapter_identity_pins_base_and_both_files(tmp_path):
    config = tmp_path / "adapter_config.json"
    weights = tmp_path / "adapter_model.safetensors"
    settings = {"base_model_name_or_path": MODEL, "revision": REVISION}
    config.write_text(json.dumps(settings))
    weights.write_bytes(b"adapter weights")
    assert adapter_identity(tmp_path) == {
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    config.write_text(json.dumps({**settings, "revision": "other"}))
    with pytest.raises(ValueError, match="pinned Ministral"):
        adapter_identity(tmp_path)
