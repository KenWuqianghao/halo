"""Triton RMSNorm in Gemma's casting mode: ``x * rsqrt(mean(x²) + eps) * w`` in fp32, one cast to ``x``'s dtype, alone
or as a residual junction (norm, add, norm), with ``w`` or ``1 + w`` as the scale. A program holds a block of rows, so a
narrow row (a 256-wide attention head) does not leave a program mostly idle, and the weight gradient is summed from
fixed per-program partials with no atomic, so a run is repeatable."""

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
    HAS_WEIGHT: tl.constexpr, ONE_PLUS: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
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
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        if ONE_PLUS:
            weight += 1.0
        out = out * weight[None, :]
    tl.store(out_ptr + cells, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, dx_ptr, dweight_ptr, n_rows, width,
    HAS_WEIGHT: tl.constexpr, ONE_PLUS: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # With n = x * r and y = n * w: dx = r * (dy * w - n * mean(dy * w * n)), dw = sum over rows of dy * n.
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_COLS)
    in_col = cols < width
    weight = tl.full((BLOCK_COLS,), 1.0, dtype=tl.float32)
    if HAS_WEIGHT:
        weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
        if ONE_PLUS:
            weight += 1.0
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
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, one_plus: bool) -> torch.Tensor:
        width = x.shape[-1]
        rows = x.reshape(-1, width).contiguous()
        out = torch.empty_like(rows)
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        block_rows, block_cols = _tile(width)
        _rms_norm_fwd_kernel[(triton.cdiv(rows.shape[0], block_rows),)](
            rows, weight, out, rstd, rows.shape[0], width, eps, HAS_WEIGHT=weight is not None, ONE_PLUS=one_plus,
            BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(rows, weight, rstd)
        ctx.one_plus = one_plus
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
            HAS_WEIGHT=weight is not None, ONE_PLUS=ctx.one_plus, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols,
            num_warps=_NUM_WARPS,
        )  # fmt: skip
        dweight = partials.sum(0).to(weight.dtype) if weight is not None and ctx.needs_input_grad[1] else None
        return dx.view(grad_out.shape), dweight, None, None


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, *, one_plus: bool = False) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * weight`` over the last dim of a CUDA ``x``, computed in fp32 with the weight
    multiply inside and stored in ``x``'s dtype, as ``F.rms_norm`` does for a ``weight`` of ``x``'s dtype. Under
    ``one_plus`` the scale is ``1 + weight``, summed in fp32 as ``1.0 + weight.float()`` sums it."""
    return _RMSNorm.apply(x, weight, eps, one_plus)


def warm_rms_norm_kernels(
    device: torch.device, dtype: torch.dtype, layouts: Iterable[tuple[int, torch.dtype | None, bool]]
) -> None:
    """Compile the forward and backward for ``dtype`` activations at each (width, weight dtype or ``None`` for a
    weightless norm, ``one_plus``). Rank-local."""
    for width, weight_dtype, one_plus in layouts:
        x = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
        weight = None if weight_dtype is None else torch.zeros(width, device=device, dtype=weight_dtype)
        out = rms_norm(x, weight, 1e-6, one_plus=one_plus)
        torch.autograd.grad(out, x, torch.ones_like(out))


@triton.jit(do_not_specialize=["n_rows"])
def _norm_add_norm_fwd_kernel(
    x_ptr, residual_ptr, weight_ptr, next_weight_ptr, sum_ptr, out_ptr, rstd_ptr, next_rstd_ptr, n_rows, width, eps,
    next_eps, ONE_PLUS: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # Rounds where the eager chain does: the norm, the sum and the next norm each land in the activation dtype.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    in_col = cols < width
    in_row = rows < n_rows
    mask = in_row[:, None] & in_col[None, :]
    cells = rows[:, None] * width + cols[None, :]
    dtype = sum_ptr.dtype.element_ty
    x = tl.load(x_ptr + cells, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / width + eps)
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    next_weight = tl.load(next_weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    if ONE_PLUS:
        weight += 1.0
        next_weight += 1.0
    normed = (x * rstd[:, None] * weight[None, :]).to(dtype).to(tl.float32)
    total = (tl.load(residual_ptr + cells, mask=mask, other=0.0).to(tl.float32) + normed).to(dtype)
    tl.store(sum_ptr + cells, total, mask=mask)
    total = total.to(tl.float32)
    next_rstd = tl.rsqrt(tl.sum(total * total, axis=1) / width + next_eps)
    tl.store(out_ptr + cells, (total * next_rstd[:, None] * next_weight[None, :]).to(dtype), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=in_row)
    tl.store(next_rstd_ptr + rows, next_rstd, mask=in_row)


@triton.jit(do_not_specialize=["n_rows"])
def _norm_add_norm_bwd_kernel(
    grad_sum_ptr, grad_out_ptr, x_ptr, sum_ptr, weight_ptr, next_weight_ptr, rstd_ptr, next_rstd_ptr, dx_ptr,
    dsum_ptr, dweight_ptr, dnext_weight_ptr, n_rows, width,
    ONE_PLUS: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # The next norm's input gradient lands in the activation dtype before it joins the sum's own, as autograd adds two
    # activation-dtype gradients; the result is the residual's gradient and feeds the first norm's backward.
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_COLS)
    in_col = cols < width
    dtype = dsum_ptr.dtype.element_ty
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    next_weight = tl.load(next_weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32)
    if ONE_PLUS:
        weight += 1.0
        next_weight += 1.0
    dweight = tl.zeros((BLOCK_COLS,), dtype=tl.float32)
    dnext_weight = tl.zeros((BLOCK_COLS,), dtype=tl.float32)
    for block in range(program, tl.cdiv(n_rows, BLOCK_ROWS), programs):
        rows = block.to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        in_row = rows < n_rows
        mask = in_row[:, None] & in_col[None, :]
        cells = rows[:, None] * width + cols[None, :]
        next_rstd = tl.load(next_rstd_ptr + rows, mask=in_row, other=0.0)
        next_normed = tl.load(sum_ptr + cells, mask=mask, other=0.0).to(tl.float32) * next_rstd[:, None]
        grad_out = tl.load(grad_out_ptr + cells, mask=mask, other=0.0).to(tl.float32)
        scaled = grad_out * next_weight[None, :]
        mean = tl.sum(scaled * next_normed, axis=1) / width
        through_norm = (next_rstd[:, None] * (scaled - next_normed * mean[:, None])).to(dtype).to(tl.float32)
        dsum = (tl.load(grad_sum_ptr + cells, mask=mask, other=0.0).to(tl.float32) + through_norm).to(dtype)
        tl.store(dsum_ptr + cells, dsum, mask=mask)
        dsum = dsum.to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=in_row, other=0.0)
        normed = tl.load(x_ptr + cells, mask=mask, other=0.0).to(tl.float32) * rstd[:, None]
        scaled = dsum * weight[None, :]
        mean = tl.sum(scaled * normed, axis=1) / width
        tl.store(dx_ptr + cells, (rstd[:, None] * (scaled - normed * mean[:, None])).to(dtype), mask=mask)
        dweight += tl.sum(dsum * normed, axis=0)
        dnext_weight += tl.sum(grad_out * next_normed, axis=0)
    tl.store(dweight_ptr + program * width + cols, dweight, mask=in_col)
    tl.store(dnext_weight_ptr + program * width + cols, dnext_weight, mask=in_col)


class _RMSNormAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps, next_weight, next_eps, one_plus):
        width = x.shape[-1]
        rows = x.reshape(-1, width).contiguous()
        total, out = torch.empty_like(rows), torch.empty_like(rows)
        rstd, next_rstd = (torch.empty(rows.shape[0], device=x.device, dtype=torch.float32) for _ in range(2))
        block_rows, block_cols = _tile(width)
        _norm_add_norm_fwd_kernel[(triton.cdiv(rows.shape[0], block_rows),)](
            rows, residual.reshape(-1, width).contiguous(), weight, next_weight, total, out, rstd, next_rstd,
            rows.shape[0], width, eps, next_eps,
            ONE_PLUS=one_plus, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(rows, total, weight, next_weight, rstd, next_rstd)
        ctx.one_plus = one_plus
        return total.view(x.shape), out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_sum: torch.Tensor, grad_out: torch.Tensor):
        rows, total, weight, next_weight, rstd, next_rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        block_rows, block_cols = _tile(width)
        programs = max(1, min(triton.cdiv(n_rows, block_rows), _sm_count(rows.device.index) * _BWD_PROGRAMS_PER_SM))
        dx, dsum = torch.empty_like(rows), torch.empty_like(rows)
        partials = torch.empty(2, programs, width, device=rows.device, dtype=torch.float32)
        _norm_add_norm_bwd_kernel[(programs,)](
            grad_sum.reshape(n_rows, width).contiguous(), grad_out.reshape(n_rows, width).contiguous(), rows, total,
            weight, next_weight, rstd, next_rstd, dx, dsum, partials[0], partials[1], n_rows, width,
            ONE_PLUS=ctx.one_plus, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        dweight = partials[0].sum(0).to(weight.dtype) if ctx.needs_input_grad[2] else None
        dnext_weight = partials[1].sum(0).to(next_weight.dtype) if ctx.needs_input_grad[4] else None
        return dx.view(grad_out.shape), dsum.view(grad_out.shape), dweight, None, dnext_weight, None, None


def rms_norm_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    next_weight: torch.Tensor,
    next_eps: float,
    *,
    one_plus: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(s, rms_norm(s, next_weight, next_eps))`` with ``s = residual + rms_norm(x, weight, eps)``, a pre/post-norm
    residual junction in one pass each way, rounding to ``x``'s dtype where the unfused chain does. ``one_plus`` is
    :func:`rms_norm`'s, for both norms."""
    return _RMSNormAddRMSNorm.apply(x, residual, weight, eps, next_weight, next_eps, one_plus)


def warm_rms_norm_add_rms_norm_kernels(
    device: torch.device, dtype: torch.dtype, width: int, weight_dtype: torch.dtype, one_plus: bool
) -> None:
    """Compile the junction's forward and backward for ``dtype`` activations and two ``weight_dtype`` weights.
    Rank-local."""
    x, residual = (torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True) for _ in range(2))
    weight = torch.zeros(width, device=device, dtype=weight_dtype)
    total, out = rms_norm_add_rms_norm(x, residual, weight, 1e-6, weight, 1e-6, one_plus=one_plus)
    torch.autograd.grad((total, out), (x, residual), (torch.ones_like(total), torch.ones_like(out)))
