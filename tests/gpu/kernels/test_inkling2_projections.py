#!/usr/bin/env python
"""Inkling 2's fused projection kernels against the upstream modules at Inkling-2-Mini's dims, 4,096 tokens, one and
two rows: the per-head norms of the query, key, value and relative-bias projections of a full-attention and a sliding
layer, and the output gate, forward and every input and scale gradient. Prints a median forward-and-backward time of
each, and checks that after the warm-up a new batch and length compile nothing."""

import statistics
from collections.abc import Callable

import torch
import torch.nn as nn
import triton
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import inkling2_projections
from halo.kernels.inkling2_projections import (
    fused_l2_clip,
    fused_output_gate,
    fused_unweighted_rms_norm,
    warm_inkling2_projection_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

DEV = "cuda"
DTYPE = torch.bfloat16
TOKENS = 4096
# Rows straddle log_scaling_n_floor (8,192), so the log scale is 1 on some tokens and above 1 on others.
POSITION_OFFSETS = (6000, 14000)
# Upstream rounds to bf16 once per clip and once more after the log scale, and the fused side rounds the same fp32
# values at the same points; the fp32 norm sums differ only in order, which can move a value across a rounding
# boundary: one bf16 ulp (2**-7 relative at most) per rounding point.
FORWARD_RTOL = 2**-6
# Gradients are fp32 sums rounded once to bf16; a value near the cancellation of the clip's two terms carries the
# absolute error of its larger terms, so the bound is one bf16 ulp of the largest gradient.
GRADIENT_TOL = 1e-2


def _attention_pair() -> nn.ModuleList:
    """A full-attention and a sliding layer at Mini's default dims, every norm scale drawn around 1, in bf16."""
    config = Inkling2LoopTextConfig()
    pair = nn.ModuleList(
        [
            modeling.Inkling2LoopFullAttention(config, layer_idx=config.layer_types.index("hybrid")),
            modeling.Inkling2LoopSlidingAttention(config, layer_idx=config.layer_types.index("hybrid_sliding")),
        ]
    )
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for module in pair.modules():
            if isinstance(module, (modeling.Inkling2LoopScaledL2Clip, modeling.Inkling2LoopLogScaledL2Clip)):
                module.scale.copy_(1 + 0.3 * torch.randn(module.scale.shape, generator=generator))
    return pair.to(DEV, DTYPE)


def _norm_cases(pair: nn.ModuleList) -> dict[str, tuple[nn.Module, int]]:
    """``name -> (upstream norm, heads)``."""
    full, sliding = pair
    return {
        "full_query": (full.q_proj.norm, full.num_heads),
        "sliding_query": (sliding.q_proj.norm, sliding.num_heads),
        "key": (full.k_proj.norm, full.num_key_value_heads),
        "value": (full.v_proj.norm, full.num_key_value_heads),
        "full_relative": (full.relative_position_bias.norm, full.num_heads),
        "sliding_relative": (sliding.relative_position_bias.norm, sliding.num_heads),
    }


def _head_dim(norm: nn.Module, pair: nn.ModuleList) -> int:
    scale = getattr(norm, "scale", None)
    return pair[0].head_dim if scale is None else scale.shape[-1]


def _eager_norm(norm: nn.Module, states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    if isinstance(norm, (modeling.Inkling2LoopScaledL2Clip, modeling.Inkling2LoopLogScaledL2Clip)):
        return norm(states, position_ids)
    return norm(states)


def _fused_norm(norm: nn.Module, states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    if isinstance(norm, modeling.Inkling2LoopLogScaledL2Clip):
        return fused_l2_clip(
            states,
            norm.l2_clip.threshold,
            scale=norm.scale,
            position_ids=position_ids,
            log_scaling_alpha=norm.log_scale.log_scaling_alpha,
            log_scaling_n_floor=norm.log_scale.log_scaling_n_floor,
        )
    if isinstance(norm, modeling.Inkling2LoopScaledL2Clip):
        return fused_l2_clip(states, norm.threshold, scale=norm.scale)
    if isinstance(norm, modeling.Inkling2LoopL2Clip):
        return fused_l2_clip(states, norm.threshold)
    return fused_unweighted_rms_norm(states, norm.eps)


def _threshold(norm: nn.Module) -> float | None:
    if isinstance(norm, modeling.Inkling2LoopLogScaledL2Clip):
        return norm.l2_clip.threshold
    return getattr(norm, "threshold", None)


def _states(norm: nn.Module, batch: int, tokens: int, heads: int, head_dim: int, generator) -> torch.Tensor:
    """Head vectors whose norms spread over ``[threshold / 4.5, 4.5 * threshold]``, so both clamp branches run; around
    RMS 1 for the value norm."""
    direction = torch.randn(batch, tokens, heads, head_dim, device=DEV, generator=generator)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    spread = torch.empty(batch, tokens, heads, 1, device=DEV).uniform_(-1.5, 1.5, generator=generator).exp()
    threshold = _threshold(norm)
    target = spread * (head_dim**0.5 if threshold is None else threshold)
    return (direction * target).to(DTYPE)


def _positions(batch: int, tokens: int) -> torch.Tensor:
    offsets = torch.tensor(POSITION_OFFSETS[:batch], device=DEV)[:, None]
    return torch.arange(tokens, device=DEV)[None] + offsets


def _probe(batch: int, tokens: int, heads: int, head_dim: int, generator) -> torch.Tensor:
    """An output gradient laid out ``[batch, heads, tokens, dim]``, as the attention's backward returns it through the
    projections' ``transpose(1, 2)``."""
    grad = torch.randn(batch, heads, tokens, head_dim, device=DEV, generator=generator).to(DTYPE)
    return grad.transpose(1, 2)


def _run(forward: Callable, norm: nn.Module, states: torch.Tensor, positions, probe) -> tuple:
    """``(output, input gradient, scale gradient or None)``."""
    x = states.clone().requires_grad_(True)
    scale = getattr(norm, "scale", None)
    if scale is not None:
        scale.grad = None
    out = forward(norm, x, positions)
    out.backward(probe)
    return out.detach(), x.grad, None if scale is None or scale.grad is None else scale.grad.clone()


def check_norm_matches_upstream(pair: nn.ModuleList, name: str, batch: int) -> None:
    norm, heads = _norm_cases(pair)[name]
    head_dim = _head_dim(norm, pair)
    generator = torch.Generator(device=DEV).manual_seed(batch)
    states = _states(norm, batch, TOKENS, heads, head_dim, generator)
    positions = _positions(batch, TOKENS)
    probe = _probe(batch, TOKENS, heads, head_dim, generator)
    eager = _run(_eager_norm, norm, states, positions, probe)
    fused = _run(_fused_norm, norm, states, positions, probe)
    differs = (fused[0] != eager[0]).float().mean().item()
    errors = [max_abs_rel_err(got, want) for got, want in zip(fused[1:], eager[1:], strict=True) if want is not None]
    log(f"  {name} B={batch}: forward differs on {differs:.1e} of elements; gradient errors {errors}")
    torch.testing.assert_close(fused[0], eager[0], rtol=FORWARD_RTOL, atol=0)
    assert all(error < GRADIENT_TOL for error in errors), f"{name} B={batch} gradient errors {errors}"
    if getattr(norm, "scale", None) is not None:
        assert fused[2] is not None and eager[2] is not None


def check_frozen_scale_and_broadcast_positions(pair: nn.ModuleList) -> None:
    """A frozen scale (a LoRA run) takes the backward without the scale reduction, and ``[1, T]`` positions broadcast
    over the batch; both give the input gradient of the trainable, per-row run."""
    norm, heads = _norm_cases(pair)["full_query"]
    head_dim = _head_dim(norm, pair)
    generator = torch.Generator(device=DEV).manual_seed(7)
    states = _states(norm, 2, TOKENS, heads, head_dim, generator)
    probe = _probe(2, TOKENS, heads, head_dim, generator)
    positions = _positions(1, TOKENS)
    trainable = _run(_fused_norm, norm, states, positions.expand(2, -1).contiguous(), probe)
    norm.scale.requires_grad_(False)
    try:
        frozen = _run(_fused_norm, norm, states, positions, probe)
    finally:
        norm.scale.requires_grad_(True)
    assert frozen[2] is None
    assert torch.equal(frozen[0], trainable[0]) and torch.equal(frozen[1], trainable[1])


def check_output_gate_matches_upstream(pair: nn.ModuleList, batch: int) -> None:
    """The gate is elementwise and rounds where upstream does, with libdevice's ``expf`` and IEEE division as torch's
    sigmoid, so the projection's output and every gradient match bit for bit."""
    module = pair[0].o_proj
    hidden_size = module.gate_proj.in_features
    width = module.gate_proj.out_features
    generator = torch.Generator(device=DEV).manual_seed(batch)
    hidden = torch.randn(batch, TOKENS, hidden_size, device=DEV, generator=generator).to(DTYPE)
    attn = torch.randn(batch, TOKENS, width, device=DEV, generator=generator).to(DTYPE)
    probe = torch.randn(batch, TOKENS, hidden_size, device=DEV, generator=generator).to(DTYPE)

    def fused_forward(attn_output, hidden_states):
        return module.linear(fused_output_gate(attn_output, module.gate_proj(hidden_states)))

    runs = []
    for forward in (module.forward, fused_forward):
        module.zero_grad(set_to_none=True)
        a, h = attn.clone().requires_grad_(True), hidden.clone().requires_grad_(True)
        out = forward(a, h)
        out.backward(probe)
        runs.append((out, a.grad, h.grad, module.gate_proj.weight.grad, module.linear.weight.grad))
    names = ("output", "attn grad", "hidden grad", "gate_proj grad", "linear grad")
    for label, got, want in zip(names, runs[1], runs[0], strict=True):
        assert torch.equal(got, want), f"B={batch} {label}: max diff {(got.float() - want.float()).abs().max().item()}"


def _median_ms(step: Callable[[], None], iters: int = 20) -> float:
    for _ in range(3):
        step()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def report_timings(pair: nn.ModuleList) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    for batch in (1, 2):
        positions = _positions(batch, TOKENS)
        for name, (norm, heads) in _norm_cases(pair).items():
            head_dim = _head_dim(norm, pair)
            states = _states(norm, batch, TOKENS, heads, head_dim, generator)
            probe = _probe(batch, TOKENS, heads, head_dim, generator)
            eager, fused = (
                _median_ms(lambda forward=forward: _run(forward, norm, states, positions, probe))
                for forward in (_eager_norm, _fused_norm)
            )
            log(f"  {name:>16} B={batch}: eager {eager:.3f} ms, fused {fused:.3f} ms fwd+bwd ({eager / fused:.1f}x)")
        width = pair[0].o_proj.gate_proj.out_features
        attn = torch.randn(batch, TOKENS, width, device=DEV, generator=generator).to(DTYPE).requires_grad_(True)
        gate = torch.randn(batch, TOKENS, width, device=DEV, generator=generator).to(DTYPE).requires_grad_(True)
        probe = torch.randn(batch, TOKENS, width, device=DEV, generator=generator).to(DTYPE)

        def eager_gate():
            (attn.float() * torch.sigmoid(gate.float())).to(DTYPE).backward(probe)

        def fused_gate():
            fused_output_gate(attn, gate).backward(probe)

        eager, fused = _median_ms(eager_gate), _median_ms(fused_gate)
        log(
            f"  {'output_gate':>16} B={batch}: eager {eager:.3f} ms, fused {fused:.3f} ms fwd+bwd ({eager / fused:.1f}x)"
        )


def check_warm_up_leaves_nothing_to_compile(pair: nn.ModuleList) -> None:
    """After the warm-up, the batch sizes and lengths a run meets (1, a multiple of 16, neither; up to 64k tokens), a
    frozen and a trainable scale, and both directions select only binaries it built."""
    kernels = (
        inkling2_projections._head_norm_fwd_kernel,
        inkling2_projections._head_norm_bwd_kernel,
        inkling2_projections._output_gate_fwd_kernel,
        inkling2_projections._output_gate_bwd_kernel,
    )
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_inkling2_projection_kernels(pair, dtype=DTYPE)
    compiled = []

    def hook(*, fn, **_):
        if fn.jit_function in kernels:
            compiled.append(fn.name)
        return False  # a truthy return would skip the compile

    generator = torch.Generator(device=DEV).manual_seed(3)
    previous = triton.knobs.runtime.jit_cache_hook
    triton.knobs.runtime.jit_cache_hook = hook
    try:
        for batch, tokens in ((1, 1000), (3, 4099), (64, 1024), (1, 65536)):
            positions = _positions(1, tokens).expand(batch, -1)
            for norm, heads in _norm_cases(pair).values():
                head_dim = _head_dim(norm, pair)
                states = _states(norm, batch, tokens, heads, head_dim, generator)
                probe = _probe(batch, tokens, heads, head_dim, generator)
                scale = getattr(norm, "scale", None)
                for trainable in (True, False) if scale is not None else (False,):
                    if scale is not None:
                        scale.requires_grad_(trainable)
                    _run(_fused_norm, norm, states, positions, probe)
                if scale is not None:
                    scale.requires_grad_(True)
            width = pair[0].o_proj.gate_proj.out_features
            attn = torch.randn(batch, tokens, width, device=DEV, dtype=DTYPE, requires_grad=True)
            gate = torch.randn(batch, tokens, width, device=DEV, dtype=DTYPE, requires_grad=True)
            fused_output_gate(attn, gate).sum().backward()
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
    assert not compiled, f"compiled after the warm-up: {compiled}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_projections", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    pair = _attention_pair()
    for name in _norm_cases(pair):
        for batch in (1, 2):
            record_check(
                checks, f"{name}_matches_upstream_b{batch}", lambda: check_norm_matches_upstream(pair, name, batch)
            )
    record_check(
        checks, "frozen_scale_and_broadcast_positions", lambda: check_frozen_scale_and_broadcast_positions(pair)
    )
    for batch in (1, 2):
        record_check(
            checks, f"output_gate_matches_upstream_b{batch}", lambda: check_output_gate_matches_upstream(pair, batch)
        )
    record_check(checks, "warm_up_leaves_nothing_to_compile", lambda: check_warm_up_leaves_nothing_to_compile(pair))
    report_timings(pair)
    return {"checks": checks}


if __name__ == "__main__":
    run()
