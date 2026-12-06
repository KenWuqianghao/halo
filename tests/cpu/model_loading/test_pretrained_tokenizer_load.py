"""``load_pretrained_tokenizer`` builds the tokenizer ``AutoTokenizer.from_pretrained`` builds, without transformers'
Python decode of the whole ``tokenizer.json`` for a tokenizer that ships its added tokens only there."""

from __future__ import annotations

import json

import pytest
from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer

from halo.model_loading.tokenizer_setup import load_pretrained_tokenizer

SPECIAL = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"]
TEXT = "hello <tool> world<eos> hi<mask>"


def _write_tokenizer(path, tokenizer_class: str, *, added_tokens_last: bool = False, **files) -> None:
    vocab = {
        token: index for index, token in enumerate([*SPECIAL, "h", "e", "l", "o", "w", "r", "d", "i", "he", "ll"])
    }
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[("h", "e"), ("l", "l")], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.add_special_tokens([AddedToken(token, normalized=False) for token in SPECIAL])
    backend.add_special_tokens([AddedToken("<mask>", lstrip=True, normalized=False)])
    backend.add_tokens([AddedToken("<tool>", single_word=True)])
    serialized = json.loads(backend.to_str())
    if added_tokens_last:
        serialized["added_tokens"] = serialized.pop("added_tokens")
    (path / "tokenizer.json").write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    config = {"tokenizer_class": tokenizer_class, "bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"}
    config |= {"unk_token": "<unk>", "mask_token": "<mask>"}
    (path / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, content in files.items():
        (path / name).write_text(json.dumps(content), encoding="utf-8")


def _state(tokenizer) -> dict:
    return {
        "type": type(tokenizer),
        "backend": tokenizer.backend_tokenizer.to_str(),
        "added": repr(tokenizer.added_tokens_decoder),
        "special": repr(tokenizer._special_tokens_map),
        "init_kwargs": repr(sorted(tokenizer.init_kwargs.items())),
        "ids": tokenizer(TEXT)["input_ids"],
    }


@pytest.mark.parametrize("tokenizer_class", ["TokenizersBackend", "GemmaTokenizer"])
@pytest.mark.parametrize("added_tokens_last", [False, True])
def test_matches_stock_load(tmp_path, tokenizer_class, added_tokens_last):
    _write_tokenizer(tmp_path, tokenizer_class, added_tokens_last=added_tokens_last)
    assert _state(load_pretrained_tokenizer(str(tmp_path))) == _state(AutoTokenizer.from_pretrained(str(tmp_path)))


@pytest.mark.parametrize("tokenizer_class", ["TokenizersBackend", "GemmaTokenizer"])
def test_repeated_added_tokens_member_matches_stock_load(tmp_path, tokenizer_class):
    _write_tokenizer(tmp_path, tokenizer_class)
    path = tmp_path / "tokenizer.json"
    serialized = json.loads(path.read_text(encoding="utf-8"))
    repeated = [{**token, "special": True, "lstrip": True} for token in serialized["added_tokens"]]
    text = json.dumps(serialized, indent=2)
    path.write_text(f'{text[: text.rindex("}")]}, "added_tokens": {json.dumps(repeated)}}}', encoding="utf-8")
    assert _state(load_pretrained_tokenizer(str(tmp_path))) == _state(AutoTokenizer.from_pretrained(str(tmp_path)))


def test_legacy_files_keep_stock_load(tmp_path):
    special_tokens_map = {"pad_token": {"content": "<tool>", "lstrip": False, "rstrip": False, "normalized": False}}
    _write_tokenizer(tmp_path, "TokenizersBackend", **{"special_tokens_map.json": special_tokens_map})
    assert _state(load_pretrained_tokenizer(str(tmp_path))) == _state(AutoTokenizer.from_pretrained(str(tmp_path)))


def test_skips_python_decode_of_tokenizer_json(tmp_path, monkeypatch):
    _write_tokenizer(tmp_path, "TokenizersBackend")
    decoded = []
    load = json.load

    def record(handle, *args, **kwargs):
        decoded.append(handle.name)
        return load(handle, *args, **kwargs)

    monkeypatch.setattr(json, "load", record)
    load_pretrained_tokenizer(str(tmp_path))
    assert not [name for name in decoded if name.endswith("tokenizer.json")]
    AutoTokenizer.from_pretrained(str(tmp_path))
    assert [name for name in decoded if name.endswith("tokenizer.json")]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
