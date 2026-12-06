#!/usr/bin/env python
"""Halo's Triton rotary embedding against transformers' eager chain: outputs and gradients bit-identical in bf16, fp16
and fp32, signed zeros and subnormals included, for one table per batch and one per row, ragged row counts and an odd
head count; Muse Glimmer's patched ``apply_rotary_pos_emb`` runs the kernel on the heads' layout, keeps that layout
and hands every other call to upstream."""

from unittest import mock

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.rotary import rotary_embed
from halo.models.families import muse_glimmer
from halo.models.families.muse_glimmer import UPSTREAM_APPLY_ROTARY_POS_EMB, apply_muse_glimmer_patches
from tests.common.harness import gpu_test_main, record_check

# (batch, positions, heads, head width, table batch): Muse Glimmer's 32 query and 2 key heads at head_dim 128, a
# table shared by the batch, a width off the power of two, and row counts off the program's block.
LAYOUTS = ((2, 257, 32, 128, 2), (2, 257, 2, 128, 2), (3, 64, 5, 128, 1), (1, 33, 7, 96, 1), (1, 1, 1, 2, 1))
_BIT_VIEWS = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}


def _with_edge_values(values: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``values`` over ``[B, S, ...]`` with positions of ``+0``, of ``-0`` and of subnormals where it is long enough."""
    values = values.to(dtype)
    if values.shape[1] >= 8:
        values[:, 1] = 0.0
        values[:, 2] = -0.0
        values[:, 3] = (torch.randn_like(values[:, 3], dtype=torch.float64) * torch.finfo(dtype).tiny / 4).to(dtype)
    return values


def _inputs(layout, dtype):
    batch, positions, heads, width, table_batch = layout
    torch.manual_seed(sum(layout))
    x = _with_edge_values(torch.randn(batch, positions, heads, width, device="cuda") * 3, dtype)
    angles = torch.rand(table_batch, positions, width, device="cuda") * 6.283
    dy = _with_edge_values(torch.randn(batch, positions, heads, width, device="cuda"), dtype).transpose(1, 2)
    return x, angles.cos().to(dtype), angles.sin().to(dtype), dy.contiguous()


def _eager(heads, cos, sin):
    return UPSTREAM_APPLY_ROTARY_POS_EMB(heads, heads, cos, sin)[0]


def _kernel(heads, cos, sin):
    return rotary_embed(heads.transpose(1, 2), cos, sin).transpose(1, 2)


def _output_and_gradient(fn, x, cos, sin, dy):
    x = x.clone().requires_grad_()
    out = fn(x.transpose(1, 2), cos, sin)
    return out, torch.autograd.grad(out, x, dy)[0]


def _differing_bits(ours: torch.Tensor, theirs: torch.Tensor) -> int:
    bits = _BIT_VIEWS[theirs.dtype]
    return (ours.contiguous().view(bits) != theirs.contiguous().view(bits)).sum().item()


def test_matches_the_eager_chain_bitwise(dtype):
    for layout in LAYOUTS:
        x, cos, sin, dy = _inputs(layout, dtype)
        ours = _output_and_gradient(_kernel, x, cos, sin, dy)
        theirs = _output_and_gradient(_eager, x, cos, sin, dy)
        for name, kernel, eager in zip(("out", "dx"), ours, theirs, strict=True):
            assert kernel.dtype == eager.dtype and kernel.shape == eager.shape, f"{layout} {name}"
            differing = _differing_bits(kernel, eager)
            assert differing == 0, f"{layout} {name}: {differing} of {eager.numel()} elements differ"
            assert torch.isfinite(eager).all() and eager.abs().sum().item() > 0, f"{layout} {name}: empty reference"
        if layout[1] >= 8:
            assert torch.signbit(theirs[0][theirs[0] == 0]).any(), f"{layout}: the reference holds no -0"
            subnormal = theirs[0][:, :, 3].abs()
            assert ((subnormal > 0) & (subnormal < torch.finfo(dtype).tiny)).any(), f"{layout}: no subnormal output"


def test_the_patched_glimmer_rotary_runs_the_kernel_on_the_heads_layout_only():
    """The model's call: ``[B, H, S, D]`` views of ``[B, S, H, D]`` buffers go through the kernel and come back in that
    layout; a contiguous ``[B, H, S, D]`` tensor, which the kernel's row order does not fit, takes upstream's chain."""
    apply_muse_glimmer_patches()
    x, cos, sin, _ = _inputs(LAYOUTS[0], torch.bfloat16)
    keys = x[:, :, :2].contiguous()
    contiguous = x.transpose(1, 2).contiguous()
    with mock.patch.object(muse_glimmer, "rotary_embed", wraps=rotary_embed) as kernel:
        q, k = modeling_muse_glimmer.apply_rotary_pos_emb(x.transpose(1, 2), keys.transpose(1, 2), cos, sin)
        assert [call.args[0].shape for call in kernel.call_args_list] == [x.shape, keys.shape]
        unrotated, _ = modeling_muse_glimmer.apply_rotary_pos_emb(contiguous, contiguous, cos, sin)
        assert kernel.call_count == 2, "a contiguous [B, H, S, D] tensor ran the kernel"
    for ours, heads in ((q, x), (k, keys)):
        assert ours.transpose(1, 2).is_contiguous(), "the kernel output left the heads' layout"
        assert _differing_bits(ours, _eager(heads.transpose(1, 2), cos, sin)) == 0
    assert _differing_bits(unrotated, _eager(contiguous, cos, sin)) == 0


@gpu_test_main(exact_world_size=1, prefix="rotary_kernel", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in _BIT_VIEWS:
        record_check(checks, f"matches_eager_bitwise[{dtype}]", lambda: test_matches_the_eager_chain_bitwise(dtype))
    record_check(
        checks,
        "glimmer_rotary_dispatch_and_layout",
        test_the_patched_glimmer_rotary_runs_the_kernel_on_the_heads_layout_only,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
