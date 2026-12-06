"""``resolve_flce_chunk_mem_const`` (``halo/model_loading/liger/cross_entropy.py``): the fused loss's row chunks stay
within the logits budget, as few as the budget allows, and never smaller than Liger's default."""

import pytest
import torch

from halo.model_loading.liger.cross_entropy import FLCE_LOGITS_CHUNK_BYTES, resolve_flce_chunk_mem_const


def _cdiv(numerator: int, denominator: int) -> int:
    return -(-numerator // denominator)


def _liger_chunk_rows(rows: int, vocab: int, hidden: int, const: int) -> int:
    # liger_kernel.ops.fused_linear_cross_entropy.fused_linear_cross_entropy_forward, Liger 0.8.4.
    chunk = 1 << (_cdiv(rows, _cdiv(vocab, const * hidden)) - 1).bit_length()
    return min(chunk, rows)


@pytest.mark.parametrize("vocab, hidden", [(131072, 2688), (262144, 2816), (151936, 4096), (201088, 2880)])
@pytest.mark.parametrize("rows", [1, 1000, 1024, 4097, 6144, 8192, 32768, 49152, 200000])
def test_chunks_fit_the_budget_and_are_fewest(rows: int, vocab: int, hidden: int) -> None:
    hidden_states = torch.empty(rows, hidden, dtype=torch.bfloat16, device="meta")
    weight = torch.empty(vocab, hidden, dtype=torch.bfloat16, device="meta")
    const = resolve_flce_chunk_mem_const(hidden_states, weight)

    def logits_bytes(chunk_const: int) -> int:
        return _liger_chunk_rows(rows, vocab, hidden, chunk_const) * vocab * 2

    assert const >= 1
    assert const == 1 or logits_bytes(const) <= FLCE_LOGITS_CHUNK_BYTES
    # Fewest chunks: one more step of the const would cross the budget, or one chunk already holds every row.
    assert _liger_chunk_rows(rows, vocab, hidden, const) == rows or logits_bytes(const + 1) > FLCE_LOGITS_CHUNK_BYTES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
