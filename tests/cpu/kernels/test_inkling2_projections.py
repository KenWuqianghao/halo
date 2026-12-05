#!/usr/bin/env python
"""Inkling 2's fused projection kernels: the CPU fallback contract, and the head norms the warm-up finds on a model."""

import pytest
import torch
import torch.nn as nn
from transformers.models.inkling2 import modeling_inkling2
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop import modeling_inkling2_loop
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels.inkling2_projections import (
    _head_norm_signatures,
    _HeadNormVariant,
    fused_l2_clip,
    fused_output_gate,
    fused_unweighted_rms_norm,
)


def test_every_fused_function_returns_none_on_cpu():
    states = torch.randn(1, 4, 2, 16)
    assert fused_l2_clip(states, 8.0) is None
    assert fused_l2_clip(states, 8.0, scale=torch.ones(2, 16), position_ids=torch.arange(4)[None]) is None
    assert fused_unweighted_rms_norm(states, 1e-6) is None
    assert fused_output_gate(torch.randn(1, 4, 32), torch.randn(1, 4, 32)) is None


@pytest.mark.parametrize(
    ("full_attention", "sliding_attention", "config"),
    [
        (
            modeling_inkling2.Inkling2FullAttention,
            modeling_inkling2.Inkling2SlidingAttention,
            Inkling2TextConfig(hidden_size=64),
        ),
        (
            modeling_inkling2_loop.Inkling2LoopFullAttention,
            modeling_inkling2_loop.Inkling2LoopSlidingAttention,
            Inkling2LoopTextConfig(hidden_size=64),
        ),
    ],
    ids=["inkling2", "inkling2_loop"],
)
def test_the_warm_up_finds_every_projection_norm_of_an_attention_pair(full_attention, sliding_attention, config):
    """A full-attention layer log-scales its query and relative states, a sliding layer does not; keys clip and
    values RMS-normalize in both."""
    head_dim, d_rel = config.head_dim, config.d_rel
    model = nn.ModuleList(
        [
            full_attention(config, layer_idx=config.layer_types.index("hybrid")),
            sliding_attention(config, layer_idx=config.layer_types.index("hybrid_sliding")),
        ]
    )
    assert _head_norm_signatures(model) == {
        (_HeadNormVariant(rms=False, has_scale=True, log_scale=True), head_dim),
        (_HeadNormVariant(rms=False, has_scale=True, log_scale=True), d_rel),
        (_HeadNormVariant(rms=False, has_scale=True, log_scale=False), head_dim),
        (_HeadNormVariant(rms=False, has_scale=True, log_scale=False), d_rel),
        (_HeadNormVariant(rms=False, has_scale=False, log_scale=False), head_dim),
        (_HeadNormVariant(rms=True, has_scale=False, log_scale=False), head_dim),
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
