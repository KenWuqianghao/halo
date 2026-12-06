#!/usr/bin/env python
"""A raw-text bake whose pack keeps only each row's first ids encodes long documents only up to a word boundary past
them: the rows hold the ids the pack keeps of the whole document's ids, and the packed rows match the full rows'."""

import pyarrow as pa
import pytest
from tokenizers import AddedToken

from halo.data.pipeline.bfd_pack import pack_bfd
from halo.data.pipeline.coordinated_map import find_packed_row_budget
from halo.data.pipeline.text_rows import build_text_batch_processor, can_encode_by_prefix
from tests.common.models import GEMMA4_26B_A4B, GPT_OSS_20B_OPENAI, QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

KEPT = 64
# Past KEPT * 6 characters: prose that gives more ids before its cut than the pack keeps, long words that give fewer
# (so the rest is encoded too), text with no word boundary past the budget, non-NFC text, and a special token.
TEXTS = [
    "The quick brown fox jumps over the lazy dog, again and again. " * 20,
    "internationalization " * 60,
    "x" * 500 + "," * 200,
    "Café au lait, 10 Å apart. " * 30,
    "short text",
    "word <|endoftext|> word " * 40,
]


def _stock_ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]


@pytest.mark.parametrize("name", [QWEN3_0_6B, GPT_OSS_20B_OPENAI])
def test_kept_rows_hold_what_the_pack_keeps_of_the_full_ids(name):
    tokenizer = load_cached_tokenizer(name)
    assert can_encode_by_prefix(tokenizer)
    eos = tokenizer.eos_token_id
    full = build_text_batch_processor(tokenizer, max_length=KEPT, truncate=False)(pa.table({"text": TEXTS}))
    kept = build_text_batch_processor(tokenizer, max_length=KEPT, truncate=False, kept_ids=KEPT)(
        pa.table({"text": TEXTS})
    )
    assert full.column("input_ids").to_pylist() == [_stock_ids(tokenizer, text) + [eos] for text in TEXTS]
    assert kept.column("input_ids").to_pylist() == [(_stock_ids(tokenizer, text) + [eos])[:KEPT] for text in TEXTS]
    assert pack_bfd(kept, KEPT).equals(pack_bfd(full, KEPT))


def test_pack_budget_follows_the_strategy():
    assert find_packed_row_budget("bfd", KEPT) == KEPT
    assert find_packed_row_budget("bfd_split", KEPT) is None
    assert find_packed_row_budget("wrapped", KEPT) is None


def test_tokenizers_a_cut_can_change_are_refused():
    assert not can_encode_by_prefix(load_cached_tokenizer(GEMMA4_26B_A4B))
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    tokenizer.backend_tokenizer.add_tokens([AddedToken("two words", normalized=False)])
    assert not can_encode_by_prefix(tokenizer)


def test_a_truncated_row_takes_no_pack_budget():
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    with pytest.raises(ValueError, match="kept_ids"):
        build_text_batch_processor(tokenizer, max_length=KEPT, truncate=True, kept_ids=KEPT)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
