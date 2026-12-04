#!/usr/bin/env python
"""Unit tests for tiled wide-head attention tile sizing."""

import pytest

from halo.kernels.chunked_attention import _K_CHUNK, _MAX_Q_CHUNK, _MIN_Q_CHUNK, _TILE_BUDGET_BYTES, resolve_tile_sizes


@pytest.mark.parametrize(
    ("batch", "heads", "seq_len"),
    [(1, 16, 2048), (1, 16, 32768), (4, 16, 4096), (16, 16, 2048), (1, 16, 64)],
)
def test_resolve_tile_sizes_bounds_score_memory(batch, heads, seq_len):
    q_chunk, k_chunk = resolve_tile_sizes(batch, heads, seq_len)
    assert 1 <= q_chunk <= min(_MAX_Q_CHUNK, seq_len)
    assert 1 <= k_chunk <= min(_K_CHUNK, seq_len)
    if q_chunk > _MIN_Q_CHUNK:
        assert batch * heads * q_chunk * k_chunk * 4 <= _TILE_BUDGET_BYTES


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
