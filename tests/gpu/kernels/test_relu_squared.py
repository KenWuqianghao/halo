#!/usr/bin/env python
"""``relu_squared`` equals eager's relu and square bit for bit, output and gradient, over the kernel's dtypes, the
values a rounding or a mask could treat differently, and layouts the expert path does not hand it."""

import functools

import torch
import torch.nn.functional as F

from halo.kernels import relu_squared as kernel_module
from halo.kernels.relu_squared import relu_squared
from tests.common.harness import gpu_test_main, record_check

# Past one program, off its multiple, as the routed experts' rows are.
_ROWS, _WIDTH = 3001, 1856
# 4e4 doubles past fp16's largest value.
_SPECIAL = (float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1e-30, -1e-30, 3e19, -3e19, 4e4, -4e4, 1.0, -1.0)
# Past 2**31 elements, where Triton would type a single element count as int64.
_ROWS_PAST_INT32 = 1_160_000


def _same_bits(got: torch.Tensor, want: torch.Tensor) -> bool:
    """Every NaN counts as one value; a zero's sign counts."""
    got_finite, want_finite = got.nan_to_num(nan=1.0), want.nan_to_num(nan=1.0)
    return (
        got.dtype == want.dtype
        and torch.equal(got.isnan(), want.isnan())
        and torch.equal(got_finite, want_finite)
        and torch.equal(got_finite.signbit(), want_finite.signbit())
    )


def _output_and_gradient(function, x: torch.Tensor, upstream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    leaf = x.clone().requires_grad_()
    out = function(leaf)
    return out.detach(), torch.autograd.grad(out, leaf, upstream)[0]


def test_equals_eager(device: torch.device, dtype: torch.dtype) -> None:
    generator = torch.Generator(device=device).manual_seed(0)
    x = (torch.randn(_ROWS, _WIDTH, generator=generator, device=device) * 4).to(dtype)
    special = torch.tensor(_SPECIAL, device=device).to(dtype)
    count = len(_SPECIAL)
    upstream = torch.randn(_ROWS, _WIDTH, generator=generator, device=device).to(dtype)
    # Each special input under a random gradient and under a zero one, and each special gradient.
    x.view(-1)[:count] = special
    x.view(-1)[2 * count : 3 * count] = special
    upstream.view(-1)[count : 2 * count] = special
    upstream.view(-1)[2 * count : 3 * count] = 0
    for name, operand in (("dense", x), ("strided", x[:, ::3]), ("empty", x[:0])):
        grad = upstream[: operand.shape[0], : operand.shape[1]]
        got = _output_and_gradient(relu_squared, operand, grad)
        want = _output_and_gradient(lambda t: F.relu(t).square(), operand, grad)
        assert _same_bits(got[0], want[0]), f"{name}: the output moved"
        assert _same_bits(got[1], want[1]), f"{name}: the gradient moved"


def test_one_compile_serves_every_size(device: torch.device) -> None:
    kernels = (kernel_module._relu_squared_fwd_kernel, kernel_module._relu_squared_bwd_kernel)

    def run(rows: int) -> None:
        x = torch.ones(rows, _WIDTH, device=device, dtype=torch.bfloat16, requires_grad=True)
        out = relu_squared(x)
        (grad,) = torch.autograd.grad(out.sum(), x)
        assert bool((out == 1).all()) and bool((grad == 2).all()), f"{rows} rows: an element was missed"

    run(128)
    warm = [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]
    for rows in (1, 7, 4096, 50000, _ROWS_PAST_INT32):
        run(rows)
    assert [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels] == warm, (
        "a size compiled a binary"
    )


@gpu_test_main(exact_world_size=1, prefix="relu_squared", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        record_check(checks, f"equals_eager[{dtype}]", functools.partial(test_equals_eager, ctx.device, dtype))
    record_check(
        checks, "one_compile_serves_every_size", functools.partial(test_one_compile_serves_every_size, ctx.device)
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
