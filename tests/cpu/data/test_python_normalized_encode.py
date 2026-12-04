#!/usr/bin/env python
"""Raw-text encoding normalizes in Python and leaves the backend normalizer out only where the ids cannot change: the
ids match the stock per-text call, NFC text and non-NFC text mixed, and the backend keeps its normalizer."""

import pyarrow as pa
import pytest
from tokenizers import AddedToken, Tokenizer, normalizers
from tokenizers.models import BPE

from halo.data.pipeline.text_rows import _encode_in_one_call, build_text_batch_processor, find_python_normalizer
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B_OPENAI, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

# Decomposed é, the Angstrom sign (NFC maps it to U+00C5) and conjoining Hangul jamo all change under NFC.
NON_NFC = ("café au lait", "10 Å apart", "각 jamo")
IN_NFC = ("The quick brown fox. 12345", "Ünïcodé — “quotes” and emoji 🚀", "def f(x):\n\treturn x  # c\n\n")


class _TokenizerStub:
    def __init__(self, backend: Tokenizer):
        self.backend_tokenizer = backend


def _stock_ids(tokenizer, texts: list[str]) -> list[list[int]]:
    return [tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"] for text in texts]


def _assert_matches_stock(tokenizer, texts: list[str]) -> None:
    normalize = find_python_normalizer(tokenizer)
    assert normalize is not None
    before = tokenizer.backend_tokenizer.to_str()
    stock = _stock_ids(tokenizer, texts)
    for ignore_merges in (False, True):
        assert _encode_in_one_call(tokenizer, texts, ignore_merges=ignore_merges, normalize=normalize) == stock
    processor = build_text_batch_processor(tokenizer, max_length=4096, append_eos=True, truncate=False)
    result = processor(pa.table({"text": texts}))
    assert result.column("input_ids").to_pylist() == [ids + [tokenizer.eos_token_id] for ids in stock]
    assert tokenizer.backend_tokenizer.to_str() == before


def test_nfc_batch_mixing_nfc_and_other_text_matches_the_stock_call():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    texts = [IN_NFC[0], NON_NFC[0], IN_NFC[1], NON_NFC[1], NON_NFC[2], IN_NFC[2]]
    _assert_matches_stock(tokenizer, texts)

    # Each non-NFC text gives other ids without its NFC pass, so the batch above took both routes.
    backend = tokenizer.backend_tokenizer
    normalizer, backend.normalizer = backend.normalizer, None
    try:
        unnormalized = [
            encoding.ids for encoding in backend.encode_batch_fast(list(NON_NFC), add_special_tokens=False)
        ]
    finally:
        backend.normalizer = normalizer
    stock = _stock_ids(tokenizer, list(NON_NFC))
    assert all(got != want for got, want in zip(unnormalized, stock, strict=True))


def test_replace_normalizer_matches_the_stock_call_around_special_tokens():
    tokenizer = load_cached_tokenizer(GEMMA4_26B_A4B)
    texts = [*IN_NFC, "hello <eos> world  two  spaces", "▁already▁marked text", " lead and trail "]
    _assert_matches_stock(tokenizer, texts)


def test_replace_seen_by_a_token_matched_before_normalization_is_refused():
    backend = Tokenizer(BPE(vocab={"a": 0, "b": 1, "▁": 2}, merges=[]))
    backend.normalizer = normalizers.Replace(" ", "▁")
    assert find_python_normalizer(_TokenizerStub(backend)) is not None
    backend.add_tokens([AddedToken("a b", normalized=False)])
    assert find_python_normalizer(_TokenizerStub(backend)) is None


def test_tokenizer_without_normalizer_gets_none():
    assert find_python_normalizer(load_cached_tokenizer(GPT_OSS_20B_OPENAI)) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
