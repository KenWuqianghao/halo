"""Triton RMSNorm in Gemma's casting mode: ``x * rsqrt(mean(x²) + eps) * w`` in fp32, one cast to ``x``'s dtype. A
program holds a block of rows, so a narrow row (a 256-wide attention head) does not leave a program mostly idle, and
the weight gradient is summed from fixed per-program partials with no atomic, so a run is repeatable."""

from __future__ import annotations

import functools
from collections.abc import Iterable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Elements one program holds per tile; the row block is this over the padded width.
_TILE_ELEMENTS = 8192
# Backward programs per SM: each loops over row blocks and keeps its weight-gradient partial in registers.
_BWD_PROGRAMS_PER_SM = 2
_NUM_WARPS = 8


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _tile(width: int) -> tuple[int, int]:
    """(rows per block, padded width)."""
    block_cols = triton.next_power_of_2(width)
    return max(1, _TILE_ELEMENTS // block_cols), block_cols


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(
    x_ptr, weight_ptr, out_ptr, rstd_ptr, n_rows, width, eps,
    HAS_WEIGHT: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    in_col = cols < width
    mask = (rows < n_rows)[:, None] & in_col[None, :]
    cells = rows[:, None] * width + cols[None, :]
    x = tl.load(x_ptr + cells, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / width + eps)
    tl.store(rstd_ptr + rows, rstd, mask=rows < n_rows)
    out = x * rstd[:, None]
    if HAS_WEIGHT:
        out = out * tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)[None, :]
    tl.store(out_ptr + cells, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, dweight_ptr, n_rows, width,
    HAS_WEIGHT: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # With n = x * r and y = n * w: dx = r * (dy * w - n * mean(dy * w * n)), dw = sum over rows of dy * n.
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_COLS)
    in_col = cols < width
    weight = tl.full((BLOCK_COLS,), 1.0, dtype=tl.float32)
    if HAS_WEIGHT:
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    dweight = tl.zeros((BLOCK_COLS,), dtype=tl.float32)
    for block in range(program, tl.cdiv(n_rows, BLOCK_ROWS), programs):
        rows = block.to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        in_row = rows < n_rows
        mask = in_row[:, None] & in_col[None, :]
        cells = rows[:, None] * width + cols[None, :]
        rstd = tl.load(rstd_ptr + rows, mask=in_row, other=0.0)
        normed = tl.load(x_ptr + cells, mask=mask, other=0.0).to(tl.float32) * rstd[:, None]
        grad = tl.load(grad_ptr + cells, mask=mask, other=0.0).to(tl.float32)
        scaled = grad * weight[None, :]
        mean = tl.sum(scaled * normed, axis=1) / width
        dx = rstd[:, None] * (scaled - normed * mean[:, None])
        tl.store(dx_ptr + cells, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        if HAS_WEIGHT:
            dweight += tl.sum(grad * normed, axis=0)
    if HAS_WEIGHT:
        tl.store(dweight_ptr + program * width + cols, dweight, mask=in_col)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        width = x.shape[-1]
        rows = x.reshape(-1, width).contiguous()
        out = torch.empty_like(rows)
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        block_rows, block_cols = _tile(width)
        _rms_norm_fwd_kernel[(triton.cdiv(rows.shape[0], block_rows),)](
            rows, weight, out, rstd, rows.shape[0], width, eps,
            HAS_WEIGHT=weight is not None, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(rows, weight, rstd)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows, weight, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        block_rows, block_cols = _tile(width)
        programs = max(1, min(triton.cdiv(n_rows, block_rows), _sm_count(rows.device.index) * _BWD_PROGRAMS_PER_SM))
        dx = torch.empty_like(rows)
        # Written whenever there is a weight, so a frozen weight compiles no variant of its own.
        partials = torch.empty(programs if weight is not None else 0, width, device=rows.device, dtype=torch.float32)
        _rms_norm_bwd_kernel[(programs,)](
            grad_out.reshape(n_rows, width).contiguous(), rows, weight, rstd, dx, partials, n_rows, width,
            HAS_WEIGHT=weight is not None, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        dweight = partials.sum(0).to(weight.dtype) if weight is not None and ctx.needs_input_grad[1] else None
        return dx.view(grad_out.shape), dweight, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * weight`` over the last dim of a CUDA ``x``, computed in fp32 with the weight
    multiply inside and stored in ``x``'s dtype, as ``F.rms_norm`` does for a ``weight`` of ``x``'s dtype."""
    return _RMSNorm.apply(x, weight, eps)


def warm_rms_norm_kernels(
    device: torch.device, dtype: torch.dtype, layouts: Iterable[tuple[int, torch.dtype | None]]
) -> None:
    """Compile the forward and backward for ``dtype`` activations at each (width, weight dtype or ``None`` for a
    weightless norm). Rank-local."""
    for width, weight_dtype in layouts:
        x = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
        weight = None if weight_dtype is None else torch.zeros(width, device=device, dtype=weight_dtype)
        out = rms_norm(x, weight, 1e-6)
        torch.autograd.grad(out, x, torch.ones_like(out))
