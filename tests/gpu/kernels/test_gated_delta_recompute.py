#!/usr/bin/env python
"""Halo's training gated delta rule against fla's, bit for bit, at Qwen3.5-35B-A3B's GatedDeltaNet shapes: a plain call,
and a reentrant checkpoint whose recompute keeps ``w``, ``h`` and ``v_new`` for its backward, on one row and on a packed
row of four documents."""

import sys

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from fla.ops.gated_delta_rule import chunk as fla_chunk

from halo.kernels.fla_launch import apply_fla_launch_options
from halo.models.gated_delta_recompute import (
    RecomputeGatedDeltaRuleBackend,
    RecomputeGatedDeltaRuleFunction,
    register_recompute_gated_delta_rule,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

SEED = 1234
# Qwen3.5-35B-A3B's GatedDeltaNet: 16 query/key heads for 32 value heads, head dim 128.
HEADS, VALUE_HEADS, HEAD_DIM = 16, 32, 128
TOKENS = 4096
# One packed row of four documents, the layout the padding-free collators emit.
CU_SEQLENS = (0, 896, 2048, 3584, 4096)
OP_INPUTS = ("q", "k", "v", "g", "beta")


def _inputs(device) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    a_log = torch.empty(VALUE_HEADS).uniform_(0.01, 16, generator=gen).log()
    leaves = {
        "q": rand(1, TOKENS, HEADS, HEAD_DIM).to(torch.bfloat16),
        "k": rand(1, TOKENS, HEADS, HEAD_DIM).to(torch.bfloat16),
        "v": rand(1, TOKENS, VALUE_HEADS, HEAD_DIM).to(torch.bfloat16),
        "g": -a_log.exp() * F.softplus(rand(1, TOKENS, VALUE_HEADS) + 1.0),
        "beta": rand(1, TOKENS, VALUE_HEADS).sigmoid().to(torch.bfloat16),
        "do": rand(1, TOKENS, VALUE_HEADS, HEAD_DIM).to(torch.bfloat16),
    }
    return {name: tensor.to(device) for name, tensor in leaves.items()}


def _run(leaves, call, cu_seqlens) -> dict[str, torch.Tensor]:
    inputs = {name: leaves[name].detach().clone().requires_grad_() for name in OP_INPUTS}
    o = call(*inputs.values(), cu_seqlens)
    (o.float() * leaves["do"].float()).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _fla(q, k, v, g, beta, cu_seqlens):
    return fla_chunk.ChunkGatedDeltaRuleFunction.apply(
        q, k, v, g, beta, HEAD_DIM**-0.5, None, False, False, cu_seqlens, None, None, True, False, None, None,
        False, False, None, 64,
    )[0]  # fmt: skip


def _halo(q, k, v, g, beta, cu_seqlens):
    return RecomputeGatedDeltaRuleFunction.apply(q, k, v, g, beta, HEAD_DIM**-0.5, cu_seqlens, None, None, True)


def _dispatched_checkpoint(q, k, v, g, beta, cu_seqlens):
    def layer(*inputs):
        return fla_chunk.chunk_gated_delta_rule(
            *inputs[:3], g=inputs[3], beta=inputs[4], cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True
        )[0]

    return torch.utils.checkpoint.checkpoint(layer, q, k, v, g, beta, use_reentrant=True)


def _check_equal(leaves, call, cu_seqlens, backend_calls: int) -> None:
    expected = _run(leaves, _fla, cu_seqlens)
    taken = []
    original = RecomputeGatedDeltaRuleBackend.chunk_gated_delta_rule
    RecomputeGatedDeltaRuleBackend.chunk_gated_delta_rule = lambda self, *args, **kwargs: (
        taken.append(1) or original(self, *args, **kwargs)
    )
    try:
        got = _run(leaves, call, cu_seqlens)
    finally:
        RecomputeGatedDeltaRuleBackend.chunk_gated_delta_rule = original
    assert len(taken) == backend_calls, (
        f"fla's dispatch sent {len(taken)} calls to Halo's backend, not {backend_calls}"
    )
    for name, want in expected.items():
        differ = (got[name] != want).sum().item()
        log(f"  {name}: {differ} of {want.numel()} elements differ from fla's")
        assert differ == 0, f"{name}: {differ} elements differ from fla's"


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="test_gated_delta_recompute")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    torch.cuda.set_device(ctx.device)
    apply_fla_launch_options()
    register_recompute_gated_delta_rule()
    leaves = _inputs(ctx.device)
    packed = torch.tensor(CU_SEQLENS, device=ctx.device, dtype=torch.long)
    for label, cu_seqlens in (("one_row", None), ("packed_row", packed)):
        log(f"\n--- {label} ---")
        record_check(checks, f"plain_call_{label}", lambda c=cu_seqlens: _check_equal(leaves, _halo, c, 0))
        # The reentrant checkpoint's first pass runs under no_grad and stays fla's; its recompute is Halo's.
        record_check(
            checks, f"recompute_{label}", lambda c=cu_seqlens: _check_equal(leaves, _dispatched_checkpoint, c, 1)
        )
    return {"checks": checks}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        log("SKIP: needs a CUDA device")
        sys.exit(0)
    run()
