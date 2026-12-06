#!/usr/bin/env python
"""Inkling 2's fused short convolutions at Inkling-2-Mini's widths (2304 hidden, 8 key/value heads of 128) against the
upstream modules in bf16, forward and every gradient, at 4,096 tokens in one and two rows; after the warm-up a new
batch and token count compiles no kernel. Prints the forward-plus-backward time of each against the upstream module.

Tolerances: the fused kernels and upstream round the same fp32 values to bf16 at the same points and differ only in
fp32 summation order, so an output or input-gradient element can land one bf16 step apart (relative ``2**-7``), and a
near-zero one by fp32 cancellation (absolute ``1e-5``). A weight gradient sums every token's products before its one
bf16 rounding, so it is held to its norm (relative ``1e-2``), as is a gradient computed from one through a bf16 matmul.
"""

import importlib.util
import statistics

import torch
import triton
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopShortConvolution,
)

from halo.kernels import inkling2_convolutions
from halo.kernels.inkling2_convolutions import (
    fused_dynamic_short_convolution,
    fused_short_convolution,
    warm_inkling2_convolution_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, KV_HEADS, HEAD_DIM, KERNEL_SIZE, TOKENS = 2304, 8, 128, 4, 4096
KV_CHANNELS = KV_HEADS * HEAD_DIM
BATCHES = (1, 2)
ELEMENT_RTOL, ELEMENT_ATOL, NORM_RTOL = 2**-7, 1e-5, 1e-2
BENCH_WARMUP, BENCH_ITERS = 3, 20


def _modules() -> dict[str, torch.nn.Module]:
    """The three convolutions of a Mini decoder: the hidden-state one, the key/value one of a sliding layer, and the
    dynamic key/value one of a full-attention layer, in bf16 as the toolkit casts them."""
    generator = torch.Generator().manual_seed(0)
    hidden = Inkling2LoopShortConvolution(HIDDEN, KERNEL_SIZE, layer_idx=0, conv_idx=0)
    kv = Inkling2LoopShortConvolution(KV_CHANNELS, KERNEL_SIZE, layer_idx=0, conv_idx=1)
    dynamic = Inkling2LoopDynamicShortConvolution(KV_CHANNELS, HIDDEN, KV_HEADS, KERNEL_SIZE, layer_idx=1, conv_idx=0)
    for weight in (hidden.conv1d.weight, kv.conv1d.weight, dynamic.static_weight):
        torch.nn.init.normal_(weight, std=0.5, generator=generator)
    return {
        name: module.to(DEV, torch.bfloat16) for name, module in (("hidden", hidden), ("kv", kv), ("dynamic", dynamic))
    }


def _is_hidden(module: torch.nn.Module) -> bool:
    return isinstance(module, Inkling2LoopShortConvolution) and module.conv1d.in_channels == HIDDEN


def _fused(module: torch.nn.Module):
    if isinstance(module, Inkling2LoopDynamicShortConvolution):
        return lambda x, d: fused_dynamic_short_convolution(x, module.weight_proj(d), module.static_weight)
    return lambda x: fused_short_convolution(x, module.conv1d.weight.squeeze(1))


def _inputs(module: torch.nn.Module, batch: int, dtype: torch.dtype, seed: int) -> list[torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(seed)
    channels = HIDDEN if _is_hidden(module) else KV_CHANNELS
    inputs = [torch.randn(batch, TOKENS, channels, device=DEV, dtype=dtype, generator=generator)]
    if isinstance(module, Inkling2LoopDynamicShortConvolution):
        inputs.append(torch.randn(batch, TOKENS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator))
    return inputs


def _forward_backward(call, inputs, params, probe):
    """``[output, *input grads, *param grads]`` under the loss ``sum(output * probe)``."""
    for param in params:
        param.grad = None
    leaves = [tensor.clone().requires_grad_() for tensor in inputs]
    out = call(*leaves)
    out.backward(probe)
    return [out.detach(), *(leaf.grad for leaf in leaves), *(param.grad.clone() for param in params)]


def _norm_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def check_matches_upstream(name: str, batch: int, x_dtype: torch.dtype) -> None:
    module = _modules()[name]
    params = list(module.parameters())
    inputs = _inputs(module, batch, x_dtype, seed=batch)
    probe = torch.randn_like(inputs[0])
    want = _forward_backward(module, inputs, params, probe)
    got = _forward_backward(_fused(module), inputs, params, probe)
    labels = ["output", "hidden grad", *(["dynamic input grad"] if len(inputs) == 2 else [])]
    labels += [f"{param_name} grad" for param_name, _ in module.named_parameters()]
    for label, actual, expected in zip(labels, got, want, strict=True):
        assert actual.dtype == expected.dtype and actual.shape == expected.shape, (label, actual.dtype, expected.dtype)
    bitwise = (got[0] == want[0]).float().mean().item()
    log(
        f"  {name} batch {batch} {x_dtype}: output bit-identical on {bitwise:.2%}, "
        + ", ".join(f"{label} {_norm_error(a, e):.1e}" for label, a, e in zip(labels, got, want, strict=True))
    )
    # The output and the hidden-state gradient element by element, the rest by norm.
    for label, actual, expected in zip(labels[:2], got[:2], want[:2], strict=True):
        torch.testing.assert_close(
            actual,
            expected,
            rtol=ELEMENT_RTOL,
            atol=ELEMENT_ATOL,
            msg=lambda message, label=label: f"{label}: {message}",
        )
    for label, actual, expected in zip(labels[2:], got[2:], want[2:], strict=True):
        error = _norm_error(actual, expected)
        assert error < NORM_RTOL, f"{label}: norm-relative error {error:.2e}"


def check_no_compile_after_warm_up() -> None:
    """Run first in the process, so only the warm-up has compiled. A new batch and token count, either input dtype, a
    frozen and a trained static weight."""
    modules = _modules()
    warm_inkling2_convolution_kernels(torch.nn.ModuleList(modules.values()), dtype=torch.bfloat16)
    kernels = (inkling2_convolutions._short_conv_fwd_kernel, inkling2_convolutions._short_conv_bwd_kernel)
    compiled = []

    def hook(*, fn, **_):
        if fn.jit_function in kernels:
            compiled.append(fn.name)
        return False  # a truthy return would skip the compile

    previous = triton.knobs.runtime.jit_cache_hook
    triton.knobs.runtime.jit_cache_hook = hook
    try:
        for module in modules.values():
            is_dynamic = isinstance(module, Inkling2LoopDynamicShortConvolution)
            static = module.static_weight if is_dynamic else module.conv1d.weight
            channels = HIDDEN if _is_hidden(module) else KV_CHANNELS
            for batch, tokens, x_dtype, train_static in (
                (3, 3001, torch.bfloat16, False),
                (1, 777, torch.float32, True),
                (5, 1, torch.bfloat16, True),
            ):
                static.requires_grad_(train_static)
                args = [torch.randn(batch, tokens, channels, device=DEV, dtype=x_dtype, requires_grad=True)]
                if is_dynamic:
                    args.append(
                        torch.randn(batch, tokens, HIDDEN, device=DEV, dtype=torch.bfloat16, requires_grad=True)
                    )
                _fused(module)(*args).float().sum().backward()
            static.requires_grad_(True)
        torch.cuda.synchronize()
    finally:
        triton.knobs.runtime.jit_cache_hook = previous
    assert not compiled, f"calls after the warm-up compiled {len(compiled)} kernel variant(s): {compiled}"


def _median_ms(call, inputs) -> float:
    leaves = [tensor.clone().requires_grad_() for tensor in inputs]
    probe = torch.randn_like(inputs[0])
    times = []
    for i in range(BENCH_WARMUP + BENCH_ITERS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        torch.autograd.grad(call(*leaves), leaves, probe)
        end.record()
        torch.cuda.synchronize()
        if i >= BENCH_WARMUP:
            times.append(start.elapsed_time(end))
    return statistics.median(times)


def report_step_times() -> None:
    """LoRA's case: frozen convolution weights, gradients to the hidden states and the dynamic input."""
    for name, module in _modules().items():
        module.requires_grad_(False)
        for batch in BATCHES:
            inputs = _inputs(module, batch, torch.bfloat16, seed=7)
            eager, fused = _median_ms(module, inputs), _median_ms(_fused(module), inputs)
            log(
                f"  {name} batch {batch} x {TOKENS} tokens fwd+bwd: upstream {eager:.3f} ms, fused {fused:.3f} ms "
                f"({eager / fused:.2f}x)"
            )


@gpu_test_main(exact_world_size=1, prefix="inkling2_convolutions", partial_state=False)
def run(ctx) -> dict:
    # Without it, upstream's static convolution rounds its output to bf16 once more than the fused one.
    log(f"  causal_conv1d installed: {importlib.util.find_spec('causal_conv1d') is not None}")
    checks: dict[str, bool] = {}
    record_check(checks, "no_compile_after_warm_up", check_no_compile_after_warm_up)
    for name in ("hidden", "kv", "dynamic"):
        for batch in BATCHES:
            record_check(
                checks,
                f"matches_upstream[{name}-batch{batch}]",
                lambda: check_matches_upstream(name, batch, torch.bfloat16),
            )
    record_check(
        checks, "matches_upstream[hidden-fp32-input]", lambda: check_matches_upstream("hidden", 1, torch.float32)
    )
    report_step_times()
    return {"checks": checks}


if __name__ == "__main__":
    run()
