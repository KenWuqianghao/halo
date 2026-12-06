#!/usr/bin/env python
"""Inkling-2-Mini's message-gate input kernel against the eager norms and concat at Mini's width, 4,096 tokens, one and
two rows, in the run's dtypes and in fp32: the output and both input gradients. The patched gate against upstream's
formula, output and gradients. Prints the median forward-and-backward time of each form, and checks that after the
warm-up a new batch and length compile nothing."""

import itertools
import statistics
from collections.abc import Callable

import torch
import torch.nn.functional as F
import triton
from transformers.models.inkling2_loop import modeling_inkling2_loop as modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import inkling2_residuals
from halo.kernels.inkling2_residuals import fused_gate_norm_concat, warm_inkling2_residual_kernels
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log

DEV = "cuda"
DTYPE = torch.bfloat16
TOKENS = 4096
EPS = 1e-6
# Both sides round the same fp32 values once; the fp32 sums of squares differ only in order, which can move a value
# across a rounding boundary: one ulp of the output dtype.
FORWARD_RTOL = {torch.bfloat16: 2**-7, torch.float32: 1e-5}
# A gradient is the difference of two fp32 terms rounded once, so its error is bounded against the largest gradient.
GRADIENT_TOL = {torch.bfloat16: 1e-2, torch.float32: 1e-4}
# (hidden states, message, down_proj): the bf16 run, whose messages are fp32, and an fp32 run.
DTYPE_CASES = ((DTYPE, torch.float32, DTYPE), (torch.float32, torch.float32, torch.float32))


def _eager_norm_concat(hidden_states, message, eps, out_dtype) -> torch.Tensor:
    width = hidden_states.shape[-1]
    halves = [F.rms_norm(states.float(), (width,), eps=eps).to(out_dtype) for states in (hidden_states, message)]
    return torch.cat(halves, dim=-1)


def _inputs(batch: int, tokens: int, width: int, dtypes, generator) -> tuple[torch.Tensor, ...]:
    """Hidden states, a message of another scale and a probe gradient for the ``[batch, tokens, 2 * width]`` output."""
    hidden_dtype, message_dtype, out_dtype = dtypes
    hidden = torch.randn(batch, tokens, width, device=DEV, generator=generator).to(hidden_dtype)
    message = (3 * torch.randn(batch, tokens, width, device=DEV, generator=generator)).to(message_dtype)
    probe = torch.randn(batch, tokens, 2 * width, device=DEV, generator=generator).to(out_dtype)
    return hidden, message, probe


def _run(form: Callable, hidden, message, probe) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(output, hidden gradient, message gradient)``."""
    hidden, message = hidden.clone().requires_grad_(), message.clone().requires_grad_()
    out = form(hidden, message, EPS, probe.dtype)
    out.backward(probe)
    return out.detach(), hidden.grad, message.grad


def check_matches_eager(width: int, batch: int, dtypes) -> None:
    generator = torch.Generator(device=DEV).manual_seed(batch)
    hidden, message, probe = _inputs(batch, TOKENS, width, dtypes, generator)
    eager = _run(_eager_norm_concat, hidden, message, probe)
    fused = _run(fused_gate_norm_concat, hidden, message, probe)
    out_dtype = dtypes[2]
    differs = (fused[0] != eager[0]).float().mean().item()
    errors = [max_abs_rel_err(got, want) for got, want in zip(fused[1:], eager[1:], strict=True)]
    log(f"  {dtypes} B={batch}: forward differs on {differs:.1e} of elements; gradient errors {errors}")
    assert fused[0].dtype == out_dtype and fused[0].shape == eager[0].shape
    assert fused[1].dtype == hidden.dtype and fused[2].dtype == message.dtype
    torch.testing.assert_close(fused[0], eager[0], rtol=FORWARD_RTOL[out_dtype], atol=0)
    assert all(error < GRADIENT_TOL[out_dtype] for error in errors), f"{dtypes} B={batch} gradient errors {errors}"


def _gate(config: Inkling2LoopTextConfig) -> modeling.Inkling2LoopMessageGate:
    """A gate as a bf16 run holds it: ``down_proj`` in bf16, the two gate projections at their fp32 pin."""
    torch.manual_seed(0)
    gate = modeling.Inkling2LoopMessageGate(config).to(DEV)
    gate.down_proj.to(DTYPE)
    with torch.no_grad():
        for projection in (gate.forget_gate_proj, gate.message_gate_proj):
            projection.weight.normal_(std=0.05)
    return gate


def _upstream_gate(gate, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """transformers' ``Inkling2LoopMessageGate.forward``, which the family's patch replaces."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([gate.norm(hidden_states), gate.norm(message)], dim=-1)
    gate_hidden_states = gate.down_proj(gate_hidden_states.to(gate.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(gate.forget_gate_proj(gate_hidden_states))
    message_gate = torch.tanh(gate.message_gate_proj(gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def check_gate_matches_upstream(config: Inkling2LoopTextConfig, batch: int) -> None:
    gate = _gate(config)
    generator = torch.Generator(device=DEV).manual_seed(10 + batch)
    hidden, message, _ = _inputs(batch, TOKENS, config.hidden_size, DTYPE_CASES[0], generator)
    probe = torch.randn(batch, TOKENS, config.hidden_size, device=DEV, generator=generator)
    runs = []
    for forward in (_upstream_gate, lambda module, h, m: module(h, m)):
        h, m = hidden.clone().requires_grad_(), message.clone().requires_grad_()
        out = forward(gate, h, m)
        out.backward(probe)
        runs.append((out.detach(), h.grad, m.grad))
    errors = [max_abs_rel_err(got, want) for got, want in zip(runs[1], runs[0], strict=True)]
    log(f"  gate B={batch}: output, hidden-gradient and message-gradient errors {errors}")
    assert all(error < GRADIENT_TOL[DTYPE] for error in errors), f"gate B={batch} errors {errors}"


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


def report_timings(width: int) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    for tokens in (1024, TOKENS, 16384):
        hidden, message, probe = _inputs(1, tokens, width, DTYPE_CASES[0], generator)
        eager, fused = (
            _median_ms(lambda form=form: _run(form, hidden, message, probe))
            for form in (_eager_norm_concat, fused_gate_norm_concat)
        )
        log(f"  {tokens:>6} tokens: eager {eager:.3f} ms, fused {fused:.3f} ms fwd+bwd ({eager / fused:.1f}x)")


def check_warm_up_leaves_nothing_to_compile(config: Inkling2LoopTextConfig) -> None:
    """After the warm-up, the batch sizes and lengths a run meets and every dtype an input arrives in select only
    binaries it built, in both directions."""
    kernels = (inkling2_residuals._gate_norm_concat_fwd_kernel, inkling2_residuals._gate_norm_concat_bwd_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_inkling2_residual_kernels(_gate(config), dtype=DTYPE)
    compiled = []

    def hook(*, fn, **_):
        if fn.jit_function in kernels:
            compiled.append(fn.name)
        return False  # a truthy return would skip the compile

    generator = torch.Generator(device=DEV).manual_seed(3)
    previous = triton.knobs.runtime.jit_cache_hook
    triton.knobs.runtime.jit_cache_hook = hook
    try:
        for (batch, tokens), dtypes in itertools.product(
            ((1, 1000), (3, 4099), (64, 1024), (1, 65536)), itertools.product((DTYPE, torch.float32), repeat=3)
        ):
            _run(fused_gate_norm_concat, *_inputs(batch, tokens, config.hidden_size, dtypes, generator))
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
    assert not compiled, f"compiled after the warm-up: {compiled}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_gate", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    config = Inkling2LoopTextConfig()
    for batch, dtypes in itertools.product((1, 2), DTYPE_CASES):
        name = f"matches_eager_b{batch}_{str(dtypes[0]).removeprefix('torch.')}"
        record_check(checks, name, lambda: check_matches_eager(config.hidden_size, batch, dtypes))
    # A width past the single-pass tile runs the kernels' chunk loop.
    record_check(checks, "matches_eager_in_chunks", lambda: check_matches_eager(4608, 1, DTYPE_CASES[0]))
    for batch in (1, 2):
        record_check(checks, f"gate_matches_upstream_b{batch}", lambda: check_gate_matches_upstream(config, batch))
    record_check(checks, "warm_up_leaves_nothing_to_compile", lambda: check_warm_up_leaves_nothing_to_compile(config))
    report_timings(config.hidden_size)
    return {"checks": checks}


if __name__ == "__main__":
    run()
