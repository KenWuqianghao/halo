#!/usr/bin/env python
"""The Ulysses attention's rotary on Halo's Triton kernels against the eager chain the CP wrappers ran: dense Qwen3's
full-width rotary on ``rotary_embed``, and Muse Glimmer's head norm, query scale and rotary on
``head_norm_rotary_embed``, at the release head geometries, in bf16 and fp32, with signed zeros and subnormals. The
heads and the gradients that reach them keep the chain's bits, the kernels are reached, and nothing compiles after the
load's warm-up."""

from unittest import mock

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from halo.distributed.context_parallel import families, ulysses_attention
from halo.distributed.context_parallel.families import MuseGlimmerUlyssesAttention, Qwen3MoeUlyssesAttention
from halo.distributed.context_parallel.ulysses_attention import warm_ulysses_rotary_kernels
from halo.kernels import rotary
from halo.kernels.rotary import head_norm_rotary_embed, rotary_embed
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_kernels
from tests.common.harness import gpu_test_main, record_check

DTYPES = (torch.bfloat16, torch.float32)
_BIT_VIEWS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
# (batch, local positions, table batch): one table per row and one per batch, row counts off the kernel's block.
LAYOUTS = ((1, 257, 1), (2, 64, 2), (2, 33, 1))
CP_SIZE = 2


def _differing_bits(ours: torch.Tensor, theirs: torch.Tensor) -> int:
    bits = _BIT_VIEWS[theirs.dtype]
    return (ours.contiguous().view(bits) != theirs.contiguous().view(bits)).sum().item()


def _with_edge_values(values: torch.Tensor) -> torch.Tensor:
    """``values`` over ``[B, S, ...]`` with positions of ``+0``, of ``-0`` and of subnormals."""
    values[:, 1] = 0.0
    values[:, 2] = -0.0
    tiny = torch.finfo(values.dtype).tiny
    values[:, 3] = (torch.randn_like(values[:, 3], dtype=torch.float64) * tiny / 4).to(values.dtype)
    return values


def _tables(batch: int, positions: int, width: int, dtype: torch.dtype):
    angles = torch.rand(batch, positions, width // 2, device="cuda") * 6.283
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _eager_chain():
    """The wrappers' rotary before the kernels: every tensor fails the kernel's contract."""
    return mock.patch.object(ulysses_attention, "is_rotary_kernel_input", return_value=False)


def _qwen3_wrapper(dtype: torch.dtype) -> Qwen3MoeUlyssesAttention:
    """Qwen3-8B's 32 query and 8 key heads at head_dim 128, on a narrow hidden size."""
    config = Qwen3Config(
        hidden_size=256, num_attention_heads=32, num_key_value_heads=8, head_dim=128, num_hidden_layers=1,
        intermediate_size=64, vocab_size=32,
    )  # fmt: skip
    return Qwen3MoeUlyssesAttention(Qwen3Attention(config, layer_idx=0).to("cuda", dtype), None, CP_SIZE)


def _positioned_heads(wrapper, query, key, tables):
    """``_position_qk`` on leaf copies of the heads, and the gradients a fixed upstream gradient sends them."""
    query, key = query.clone().requires_grad_(), key.clone().requires_grad_()
    out_q, out_k = wrapper._position_qk(query, key, tables, None)
    # Upstream gradients with signed zeros and subnormals, which a linear rotary carries to the heads' gradients; the
    # same draw for every call.
    torch.manual_seed(0)
    upstream = tuple(_with_edge_values(torch.randn_like(out).mul(2)) for out in (out_q, out_k))
    grads = torch.autograd.grad((out_q, out_k), (query, key), upstream)
    return out_q, out_k, *grads


def test_the_qwen3_rotary_matches_the_eager_chain_bitwise(dtype):
    wrapper = _qwen3_wrapper(dtype)
    for batch, positions, table_batch in LAYOUTS:
        torch.manual_seed(batch * positions)
        query = _with_edge_values(torch.randn(batch, positions, 32, 128, device="cuda", dtype=dtype) * 3)
        key = _with_edge_values(torch.randn(batch, positions, 8, 128, device="cuda", dtype=dtype) * 3)
        tables = _tables(table_batch, positions, 128, dtype)
        with mock.patch.object(ulysses_attention, "rotary_embed", wraps=rotary_embed) as kernel:
            ours = _positioned_heads(wrapper, query, key, tables)
            assert kernel.call_count == 2, f"the rotary kernel ran {kernel.call_count} times, not 2"
        with _eager_chain():
            theirs = _positioned_heads(wrapper, query, key, tables)
        for name, kernel_value, eager_value in zip(("q", "k", "dq", "dk"), ours, theirs, strict=True):
            case = f"{(batch, positions, table_batch)} {name}"
            assert kernel_value.dtype == eager_value.dtype and kernel_value.shape == eager_value.shape, case
            assert eager_value.abs().sum().item() > 0, f"{case}: empty reference"
            differing = _differing_bits(kernel_value, eager_value)
            assert differing == 0, f"{case}: {differing} of {eager_value.numel()} elements differ"


def test_a_partial_or_off_dtype_rotary_keeps_the_eager_chain():
    """Qwen3.5's half-width table and an fp16 head never reach the kernel, which the load does not warm for them."""
    wrapper = _qwen3_wrapper(torch.bfloat16)
    query = torch.randn(1, 16, 32, 128, device="cuda", dtype=torch.bfloat16)
    with mock.patch.object(ulysses_attention, "rotary_embed", wraps=rotary_embed) as kernel:
        wrapper._position_qk(query, query[:, :, :8], _tables(1, 16, 64, torch.bfloat16), None)
        half = query.half()
        wrapper._position_qk(half, half[:, :, :8], _tables(1, 16, 128, torch.float16), None)
        assert kernel.call_count == 0, "a call outside the kernel's warmed contract reached it"


def _glimmer_layer(dtype: torch.dtype):
    """One Muse Glimmer attention at the release's head geometry on a narrow hidden size, its CP wrapper and inputs."""
    apply_muse_glimmer_patches()
    config = modeling_muse_glimmer.MuseGlimmerTextConfig(
        hidden_size=256, num_attention_heads=32, num_key_value_heads=2, head_dim=128, num_hidden_layers=4,
        intermediate_size=64, vocab_size=32, attn_implementation="sdpa",
    )  # fmt: skip
    torch.manual_seed(7)
    layer = modeling_muse_glimmer.MuseGlimmerTextAttention(config, layer_idx=3).to("cuda", dtype)
    hidden = _with_edge_values(torch.randn(2, 65, 256, device="cuda").to(dtype))
    return MuseGlimmerUlyssesAttention(layer, None, CP_SIZE), hidden


def _glimmer_heads(wrapper, hidden, tables):
    """The wrapper's projection and ``_position_qk``, and the gradient a fixed upstream gradient sends the input."""
    hidden = hidden.clone().requires_grad_()
    batch, positions, _ = hidden.shape
    query, key, value, gate = wrapper._project_qkv(hidden, batch, positions)
    query, key = wrapper._position_qk(query, key, tables, None)
    loss = query.float().square().sum() + (key.float() * 0.5).sum()
    return query, key, value, gate, torch.autograd.grad(loss, hidden)[0]


def test_the_glimmer_head_kernel_matches_the_eager_chain_bitwise(dtype):
    """A RoPE layer and a NoPE layer: the one kernel per tensor against the head norm, the eager multiply and the
    eager rotary the wrapper ran before."""
    wrapper, hidden = _glimmer_layer(dtype)
    for rotates in (True, False):
        tables = _tables(1, hidden.shape[1], 128, dtype) if rotates else None
        with mock.patch.object(families, "head_norm_rotary_embed", wraps=head_norm_rotary_embed) as kernel:
            ours = _glimmer_heads(wrapper, hidden, tables)
            assert kernel.call_count == 2, f"rotates={rotates}: the head kernel ran {kernel.call_count} times, not 2"
        with mock.patch.object(MuseGlimmerUlyssesAttention, "_runs_head_kernel", return_value=False), _eager_chain():
            theirs = _glimmer_heads(wrapper, hidden, tables)
        for name, kernel_value, eager_value in zip(("q", "k", "v", "gate", "dx"), ours, theirs, strict=True):
            case = f"rotates={rotates} {name}"
            assert eager_value.abs().sum().item() > 0, f"{case}: empty reference"
            differing = _differing_bits(kernel_value, eager_value)
            assert differing == 0, f"{case}: {differing} of {eager_value.numel()} elements differ"


def _binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_nothing_compiles_after_the_warm_up():
    """The load's warm-ups (the CP wrap's for the base rotary, Muse Glimmer's for its head kernel) cover every call
    the wrappers make at any batch, length or table batch, in both dtypes."""
    for kernel in (rotary._rotary_kernel, rotary._head_norm_rotary_fwd_kernel, rotary._head_norm_rotary_bwd_kernel):
        kernel.device_caches.clear()
    qwen3 = {dtype: _qwen3_wrapper(dtype) for dtype in DTYPES}
    glimmer = {dtype: _glimmer_layer(dtype) for dtype in DTYPES}
    for dtype in DTYPES:
        warm_ulysses_rotary_kernels(nn.ModuleList([qwen3[dtype]]))
        warm_muse_glimmer_kernels(glimmer[dtype][0].original_attention)
    kernels = (rotary._rotary_kernel, rotary._head_norm_rotary_fwd_kernel, rotary._head_norm_rotary_bwd_kernel)
    warm = [_binaries(kernel) for kernel in kernels]
    assert all(count > 0 for count in warm), f"the warm-ups compiled nothing: {warm}"
    for dtype in DTYPES:
        for batch, positions, table_batch in LAYOUTS:
            query = torch.randn(batch, positions, 32, 128, device="cuda", dtype=dtype)
            _positioned_heads(qwen3[dtype], query, query[:, :, :8], _tables(table_batch, positions, 128, dtype))
        wrapper, hidden = glimmer[dtype]
        for tables in (_tables(2, hidden.shape[1], 128, dtype), None):
            _glimmer_heads(wrapper, hidden, tables)
    compiled = [_binaries(kernel) for kernel in kernels]
    assert compiled == warm, f"binaries after the warm-up {warm}, after the calls {compiled}"


@gpu_test_main(exact_world_size=1, prefix="ulysses_rotary_kernels", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        record_check(
            checks,
            f"qwen3_rotary_bitwise[{dtype}]",
            lambda: test_the_qwen3_rotary_matches_the_eager_chain_bitwise(dtype),
        )
        record_check(
            checks,
            f"glimmer_head_kernel_bitwise[{dtype}]",
            lambda: test_the_glimmer_head_kernel_matches_the_eager_chain_bitwise(dtype),
        )
    record_check(checks, "partial_or_off_dtype_keeps_eager", test_a_partial_or_off_dtype_rotary_keeps_the_eager_chain)
    record_check(checks, "no_compile_after_warm_up", test_nothing_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
