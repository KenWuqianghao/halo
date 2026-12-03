#!/usr/bin/env python
"""Exhaustive verification gate for the BPE ``ignore_merges`` fast path in raw-text tokenization: canonical BPE
vocabularies take the O(1) lookup path while restoring the caller's tokenizer state, and conflicting, stochastic,
affixed or already-enabled models are skipped."""

import pyarrow as pa
import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordLevel

from halo.data.pipeline.text_rows import _encode_in_one_call, build_text_batch_processor, can_ignore_bpe_merges
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B_OPENAI, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

SAMPLE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "a" * 2048,
)


class _TokenizerStub:
    def __init__(self, backend: Tokenizer):
        self.backend_tokenizer = backend


def _bpe_stub(vocab: dict[str, int], merges: list[tuple[str, str]], **model_kwargs) -> _TokenizerStub:
    return _TokenizerStub(Tokenizer(BPE(vocab=vocab, merges=merges, **model_kwargs)))


def test_canonical_bpe_is_accepted():
    vocab = {"a": 0, "b": 1, "c": 2, "ab": 3, "abc": 4}
    merges = [("a", "b"), ("ab", "c")]
    assert can_ignore_bpe_merges(_bpe_stub(vocab, merges, ignore_merges=False)) is True


def test_bpe_with_unreachable_or_conflicting_vocab_entry_is_rejected():
    # "bc" is in vocab, but merging "bc" has no rule, so ignore_merges=True would emit [3] instead of [1, 2].
    unreachable = _bpe_stub({"a": 0, "b": 1, "c": 2, "bc": 3, "ab": 4}, [("a", "b")], ignore_merges=False)
    assert can_ignore_bpe_merges(unreachable) is False

    # Merge ("b", "c") has higher priority than ("a", "b"), so "abc" merges to ["a", "bc"], never ["abc"].
    conflicting = _bpe_stub(
        {"a": 0, "b": 1, "c": 2, "bc": 3, "ab": 4, "abc": 5},
        [("b", "c"), ("a", "b"), ("ab", "c")],
        ignore_merges=False,
    )
    assert can_ignore_bpe_merges(conflicting) is False


@pytest.mark.parametrize(
    ("vocab", "merges", "kwargs"),
    [
        ({"a": 0, "b": 1, "ab": 2}, [("a", "b")], {"ignore_merges": True}),
        ({"a": 0, "b": 1, "ab": 2}, [("a", "b")], {"ignore_merges": False, "dropout": 0.1}),
        (
            {"a": 0, "##b": 1, "ab": 2},
            [("a", "##b")],
            {"ignore_merges": False, "continuing_subword_prefix": "##"},
        ),
        (
            {"a": 0, "b</w>": 1, "ab</w>": 2},
            [("a", "b</w>")],
            {"ignore_merges": False, "end_of_word_suffix": "</w>"},
        ),
    ],
    ids=["already-enabled", "dropout", "continuing-prefix", "end-of-word-suffix"],
)
def test_non_eligible_bpe_configurations_are_rejected(vocab, merges, kwargs):
    assert can_ignore_bpe_merges(_bpe_stub(vocab, merges, **kwargs)) is False


def test_non_bpe_and_plain_objects_are_rejected():
    word_level = _TokenizerStub(Tokenizer(WordLevel(vocab={"[UNK]": 0, "a": 1}, unk_token="[UNK]")))
    assert can_ignore_bpe_merges(word_level) is False
    assert can_ignore_bpe_merges(object()) is False


def test_qwen3_passes_gate_matches_ids_and_restores_backend_state():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    before_state = tokenizer.backend_tokenizer.to_str()
    assert tokenizer.backend_tokenizer.model.ignore_merges is False
    assert can_ignore_bpe_merges(tokenizer) is True

    expected = _encode_in_one_call(tokenizer, list(SAMPLE_TEXTS), ignore_merges=False)
    actual = _encode_in_one_call(tokenizer, list(SAMPLE_TEXTS), ignore_merges=True)
    assert actual == expected
    assert tokenizer.backend_tokenizer.model.ignore_merges is False
    assert tokenizer.backend_tokenizer.to_str() == before_state

    processor = build_text_batch_processor(
        tokenizer, max_length=4096, text_field="text", append_eos=True, truncate=False
    )
    batch = pa.table({"text": list(SAMPLE_TEXTS)})
    result = processor(batch)
    eos = tokenizer.eos_token_id
    assert result.column("input_ids").to_pylist() == [ids + [eos] for ids in expected]
    assert tokenizer.backend_tokenizer.model.ignore_merges is False
    assert tokenizer.backend_tokenizer.to_str() == before_state


def test_ignore_merges_is_restored_even_when_encode_raises(monkeypatch):
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    assert tokenizer.backend_tokenizer.model.ignore_merges is False

    def boom(*args, **kwargs):
        raise RuntimeError("forced failure")

    monkeypatch.setattr(tokenizer.backend_tokenizer, "encode_batch_fast", boom)
    with pytest.raises(RuntimeError, match="forced failure"):
        _encode_in_one_call(tokenizer, ["hello"], ignore_merges=True)
    assert tokenizer.backend_tokenizer.model.ignore_merges is False


def test_gemma4_and_gpt_oss_return_false():
    # Gemma 4 has conflicting merges in its vocab; GPT-OSS already ships with ignore_merges=True.
    assert can_ignore_bpe_merges(load_cached_tokenizer(GEMMA4_26B_A4B)) is False
    assert can_ignore_bpe_merges(load_cached_tokenizer(GPT_OSS_20B_OPENAI)) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
