"""Fused ReLU squared, ``max(x, 0) ** 2``, the activation of a gateless expert FFN: one Triton kernel each way in place
of eager's relu and square and their backward ops, bit for bit."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Elements per program.
_BLOCK = 4096
# The element count reaches a launch as two factors below 2**31: Triton types an integer argument by its size, and one
# count past 2**31 would compile a second binary mid-run.
_COUNT_FACTOR = 1 << 20


@triton.jit(do_not_specialize=["chunks", "rest"])
def _relu_squared_fwd_kernel(x_ptr, out_ptr, chunks, rest, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < chunks.to(tl.int64) * CHUNK + rest
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # A NaN fails the comparison and stays, as torch's relu keeps it.
    rectified = tl.where(x < 0.0, 0.0, x)
    tl.store(out_ptr + offsets, (rectified * rectified).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["chunks", "rest"])
def _relu_squared_bwd_kernel(x_ptr, grad_ptr, dx_ptr, chunks, rest, CHUNK: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < chunks.to(tl.int64) * CHUNK + rest
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # Eager's order: the input doubled in its own dtype, where fp16 overflows first, times the gradient, then relu's
    # mask, which a NaN input passes.
    doubled = (2.0 * x).to(x_ptr.dtype.element_ty).to(tl.float32)
    dx = tl.where(x <= 0.0, 0.0, grad * doubled)
    tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _launch(x: torch.Tensor) -> tuple[tuple[int], dict[str, int]]:
    count = x.numel()
    return (triton.cdiv(count, _BLOCK),), {
        "chunks": count // _COUNT_FACTOR,
        "rest": count % _COUNT_FACTOR,
        "CHUNK": _COUNT_FACTOR,
        "BLOCK": _BLOCK,
    }


class _ReluSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.numel():
            grid, count = _launch(x)
            _relu_squared_fwd_kernel[grid](x, out, **count)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        dx = torch.empty_like(x)
        if x.numel():
            grid, count = _launch(x)
            _relu_squared_bwd_kernel[grid](x, grad.contiguous(), dx, **count)
        return dx


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """``F.relu(x).square()`` in ``x``'s dtype with eager's gradient, through one kernel each way on CUDA."""
    if x.is_cuda and x.dtype in _KERNEL_DTYPES:
        return _ReluSquared.apply(x)
    return F.relu(x).square()
