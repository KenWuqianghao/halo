#!/usr/bin/env python
"""Unit tests for Inkling 2 fused residual and message-gate helpers."""

import pytest
import torch
import torch.nn as nn

from halo.kernels.inkling2_residuals import (
    _residual_block_h,
    fused_attention_residual,
    fused_gate_norm_concat,
    fused_message_gate_blend,
)


def test_residual_block_h_uses_single_pass_up_to_4096():
    assert _residual_block_h(2304) == 4096
    assert _residual_block_h(4096) == 4096
    assert _residual_block_h(4608) == 2048


def test_fused_attention_residual_returns_none_on_cpu_or_weighted_norm():
    blocks = torch.randn(1, 4, 2, 16)
    partial = torch.randn(1, 4, 16)
    queries = torch.randn(3, 16)
    norm = nn.Module()
    assert fused_attention_residual(blocks, partial, queries, norm) is None


def test_fused_gate_norm_concat_returns_none_on_cpu():
    hidden, message = torch.randn(2, 5, 16), torch.randn(2, 5, 16)
    assert fused_gate_norm_concat(hidden, message, 1e-6, torch.float32) is None


def test_fused_message_gate_blend_matches_eager_on_cpu():
    torch.manual_seed(0)
    h = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    m = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    fg = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    mg = torch.randn(2, 5, 16, dtype=torch.bfloat16)
    got = fused_message_gate_blend(h, m, fg, mg)
    want = (1 - torch.tanh(fg.float())) * h.float() + torch.tanh(mg.float()) * m.float()
    torch.testing.assert_close(got, want, rtol=0, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
