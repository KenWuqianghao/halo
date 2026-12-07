#!/usr/bin/env python
"""The Ulysses wrappers hand their rotary to Halo's Triton kernels where the kernel's contract holds: the base rotary
to ``rotary_embed`` with the ``[B, S, D]`` tables, Muse Glimmer's head norm, query scale and rotary to
``head_norm_rotary_embed`` with the query's scale and the key's none, and every other call to the eager chain, whose
bits Muse Glimmer's split projection keeps. The kernels' own bits are pinned on a GPU in
``tests/gpu/kernels/test_ulysses_rotary_kernels.py``."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from halo.distributed.context_parallel import families, ulysses_attention
from halo.distributed.context_parallel.families import MuseGlimmerUlyssesAttention, Qwen3MoeUlyssesAttention
from halo.distributed.context_parallel.ulysses_attention import apply_rope
from halo.models.families.muse_glimmer import UPSTREAM_APPLY_ROTARY_POS_EMB
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG, TINY_QWEN3_CONFIG

BATCH, POSITIONS = 2, 6


def _tables_of(contract):
    """A stand-in for ``is_rotary_kernel_input`` that takes CPU tensors and keeps the shape and dtype contract."""

    def takes(x, cos, sin):
        return cos.dim() == 3 and cos.shape[1:] == (x.shape[1], x.shape[3]) and cos.dtype == x.dtype and contract

    return takes


def _recording_rotary(calls: list):
    """The kernel's function, computed by the eager chain, recording the tables it was handed."""

    def rotary(x, cos, sin):
        calls.append((cos, sin))
        return apply_rope(x, cos.unsqueeze(2), sin.unsqueeze(2)) + 1

    return rotary


def _qwen3_wrapper() -> Qwen3MoeUlyssesAttention:
    return Qwen3MoeUlyssesAttention(Qwen3Attention(Qwen3Config(**TINY_QWEN3_CONFIG), layer_idx=0), None, 2)


def _heads(dtype: torch.dtype, rotary_width: int):
    torch.manual_seed(0)
    head_dim = TINY_QWEN3_CONFIG["head_dim"]
    query = torch.randn(BATCH, POSITIONS, TINY_QWEN3_CONFIG["num_attention_heads"], head_dim, dtype=dtype)
    key = torch.randn(BATCH, POSITIONS, TINY_QWEN3_CONFIG["num_key_value_heads"], head_dim, dtype=dtype)
    angles = torch.rand(1, POSITIONS, rotary_width)
    return query, key, (angles.cos().to(dtype), angles.sin().to(dtype))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_full_width_rotary_runs_the_kernel_on_the_unsqueezed_tables(dtype):
    calls = []
    query, key, tables = _heads(dtype, TINY_QWEN3_CONFIG["head_dim"])
    with (
        mock.patch.object(ulysses_attention, "is_rotary_kernel_input", _tables_of(True)),
        mock.patch.object(ulysses_attention, "rotary_embed", _recording_rotary(calls)),
    ):
        out_q, out_k = _qwen3_wrapper()._position_qk(query, key, tables, None)
    assert len(calls) == 2, f"the kernel ran {len(calls)} times, not once per tensor"
    for cos, sin in calls:
        assert cos.shape == sin.shape == tables[0].shape and cos.is_contiguous() and sin.is_contiguous()
        assert torch.equal(cos, tables[0]) and torch.equal(sin, tables[1])
    cos, sin = (t.unsqueeze(2) for t in tables)
    assert torch.equal(out_q, apply_rope(query, cos, sin) + 1)
    assert torch.equal(out_k, apply_rope(key, cos, sin) + 1)


@pytest.mark.parametrize(
    ("dtype", "rotary_width", "contract"),
    [
        (torch.float16, TINY_QWEN3_CONFIG["head_dim"], True),
        (torch.bfloat16, TINY_QWEN3_CONFIG["head_dim"] // 2, True),
        (torch.bfloat16, TINY_QWEN3_CONFIG["head_dim"], False),
    ],
    ids=["dtype_the_load_does_not_warm", "partial_rotary", "outside_the_contract"],
)
def test_every_other_rotary_keeps_the_eager_chain(dtype, rotary_width, contract):
    calls = []
    query, key, tables = _heads(dtype, rotary_width)
    with (
        mock.patch.object(ulysses_attention, "is_rotary_kernel_input", _tables_of(contract)),
        mock.patch.object(ulysses_attention, "rotary_embed", _recording_rotary(calls)),
    ):
        out_q, out_k = _qwen3_wrapper()._position_qk(query, key, tables, None)
    assert calls == []
    cos, sin = (t.unsqueeze(2) for t in tables)
    assert torch.equal(out_q, apply_rope(query, cos, sin)) and torch.equal(out_k, apply_rope(key, cos, sin))


def _glimmer() -> tuple[MuseGlimmerUlyssesAttention, torch.Tensor]:
    config = modeling_muse_glimmer.MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)
    torch.manual_seed(1)
    attention = modeling_muse_glimmer.MuseGlimmerTextAttention(config, layer_idx=0)
    return MuseGlimmerUlyssesAttention(attention, None, 2), torch.randn(BATCH, POSITIONS, config.hidden_size)


def _glimmer_tables(rotates: bool):
    if not rotates:
        return None
    angles = torch.rand(1, POSITIONS, TINY_MUSE_GLIMMER_TEXT_CONFIG["head_dim"])
    return angles.cos(), angles.sin()


@pytest.mark.parametrize("rotates", [True, False], ids=["rope_layer", "nope_layer"])
def test_the_glimmer_split_projection_keeps_upstreams_heads_off_the_kernel(rotates):
    """The head norm left the projection for ``_position_qk``: off the kernel, the heads and the gate keep the bits of
    upstream's attention, the scale on the queries alone."""
    wrapper, hidden = _glimmer()
    tables = _glimmer_tables(rotates)
    query, key, value, gate = wrapper._project_qkv(hidden, BATCH, POSITIONS)
    query, key = wrapper._position_qk(query, key, tables, None)

    attn = wrapper.original_attention
    shape = (BATCH, POSITIONS, -1, attn.head_dim)
    expected_q = attn.qk_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2) * attn.qk_scale_factor
    expected_k = attn.qk_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
    if rotates:
        expected_q, expected_k = UPSTREAM_APPLY_ROTARY_POS_EMB(expected_q, expected_k, *tables)
    assert torch.equal(query, expected_q.transpose(1, 2)) and torch.equal(key, expected_k.transpose(1, 2))
    assert torch.equal(value, attn.v_proj(hidden).view(shape))
    assert torch.equal(gate, attn.gate_proj(hidden))


@pytest.mark.parametrize("rotates", [True, False], ids=["rope_layer", "nope_layer"])
def test_the_glimmer_head_kernel_scales_the_queries_and_not_the_keys(rotates):
    wrapper, hidden = _glimmer()
    tables = _glimmer_tables(rotates)
    query, key, _, _ = wrapper._project_qkv(hidden, BATCH, POSITIONS)
    calls = []
    with (
        mock.patch.object(MuseGlimmerUlyssesAttention, "_runs_head_kernel", return_value=True),
        mock.patch.object(families, "head_norm_rotary_embed", lambda *args: calls.append(args) or args[0]),
    ):
        wrapper._position_qk(query, key, tables, None)
    attn = wrapper.original_attention
    assert [(args[0], args[1:3]) for args in calls] == [
        (query, (attn.qk_norm.eps, attn.qk_scale_factor)),
        (key, (attn.qk_norm.eps, 1.0)),
    ]
    for args in calls:
        if rotates:
            assert all(torch.equal(passed, table) for passed, table in zip(args[3:], tables, strict=True))
        else:
            assert args[3:] == (None, None)


def test_cpu_heads_never_reach_the_glimmer_head_kernel():
    wrapper, hidden = _glimmer()
    query, key, _, _ = wrapper._project_qkv(hidden, BATCH, POSITIONS)
    assert not wrapper._runs_head_kernel(query, key, _glimmer_tables(True))
    assert not wrapper._runs_head_kernel(query, key, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
