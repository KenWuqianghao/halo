"""The per-head RMSNorm and rotate-half rotary embedding of an attention's queries and keys in bf16, one Triton launch
per tensor each way where Liger launches its llama-mode RMSNorm on each and its RoPE on the pair. Every rounding step,
fused multiply-add and reduction tile is the one Liger's kernels compile to, so outputs and gradients carry their
bits."""

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import rsqrt

# The tile and warp count of Liger's block RMSNorm: one thread per column, so a row's sum takes Liger's order.
_BLOCK_ROWS = 16
_NUM_WARPS = 4
# Liger's RMSNorm backward walks single rows under this many, in contiguous chunks per program, and multiplies the
# terms of the input gradient in another order than its block backward: both change the last bit.
_ROW_BACKWARD_BELOW_ROWS = 4096 * 8
_INTEGER_ARGUMENTS = ["n_rows", "n_cols", "period", "rows_per_program"]
# A gradient or a table may be a view at any offset, which would otherwise select a variant the warm-up did not compile.
_FWD_POINTERS = ["x_ptr", "weight_ptr", "cos_ptr", "sin_ptr", "out_ptr", "rstd_ptr"]
_BWD_POINTERS = ["grad_ptr", "x_ptr", "weight_ptr", "rstd_ptr", "cos_ptr", "sin_ptr", "dx_ptr", "dweight_ptr"]


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@triton.jit
def _rotate(fused, fused_table, rounded, rounded_table, sign):
    """``fused * fused_table + sign * (rounded * rounded_table)`` in the element dtype: the second product rounds to
    it, the first joins the sum unrounded, as the compiler contracts each line of Liger's RoPE."""
    return tl.fma(fused, fused_table, rounded * rounded_table * sign)


@triton.jit
def _load_other_half(ptr, half, low, mask):
    """The element ``half`` columns away in the same head. Two contiguous loads, each over one half: a gathered
    pointer would move the tile to a thread layout that reaches every other load through shared memory."""
    return tl.where(
        low, tl.load(ptr + half, mask=mask & low, other=0.0), tl.load(ptr - half, mask=mask & (~low), other=0.0)
    )


@triton.jit
def _load_first_half(ptr, half, low, mask):
    """The first-half element of each column pair: Liger's RoPE reads only that half of a table."""
    return tl.where(low, tl.load(ptr, mask=mask & low, other=0.0), tl.load(ptr - half, mask=mask & (~low), other=0.0))


@triton.jit
def _table_rows(first, period, HEADS: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    """The table row of each of ``BLOCK_ROWS`` rows from ``first``, where the tables repeat every ``period`` rows and
    the tile crosses at most one repeat. One runtime division per tile: one per row costs more than the arithmetic."""
    in_period = first % period + tl.arange(0, BLOCK_ROWS)
    return tl.where(in_period >= period, in_period - period, in_period) // HEADS


@triton.jit(do_not_specialize=_INTEGER_ARGUMENTS, do_not_specialize_on_alignment=_FWD_POINTERS)
def _rms_norm_rotary_fwd_kernel(
    x_ptr, weight_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr, n_rows, n_cols, period, eps,
    HEADS: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # y = (x * rstd -> bf16) * weight -> bf16, then with (y1, y2) the halves of a head and the tables' first half:
    # out1 = fma(y1, cos, -(y2 * sin)), out2 = fma(y1, sin, y2 * cos).
    first = tl.program_id(0).to(tl.int64) * BLOCK_ROWS
    rows = first + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    half = n_cols // 2
    in_row = rows < n_rows
    in_col = cols < n_cols
    mask = in_row[:, None] & in_col[None, :]
    low_col = cols < half
    low = tl.broadcast_to(low_col[None, :], (BLOCK_ROWS, BLOCK_COLS))
    cells = rows[:, None] * n_cols + cols[None, :]
    tables = _table_rows(first, period, HEADS, BLOCK_ROWS)[:, None] * n_cols + cols[None, :]
    dtype = out_ptr.dtype.element_ty

    x = tl.load(x_ptr + cells, mask=mask, other=0.0).to(tl.float32)
    rstd = rsqrt(tl.sum(x * x, axis=1) / n_cols + tl.cast(eps, tl.float32))
    tl.store(rstd_ptr + rows, rstd, mask=in_row)
    # Liger adds its fp32 offset to the weight, which turns a -0 weight into +0.
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32) + 0.0
    partner_weight = _load_other_half(weight_ptr + cols, half, low_col, in_col).to(tl.float32) + 0.0
    partner_x = _load_other_half(x_ptr + cells, half, low, mask).to(tl.float32)
    y = ((x * rstd[:, None]).to(dtype) * weight[None, :]).to(dtype)
    partner_y = ((partner_x * rstd[:, None]).to(dtype) * partner_weight[None, :]).to(dtype)

    cos = _load_first_half(cos_ptr + tables, half, low, mask)
    sin = _load_first_half(sin_ptr + tables, half, low, mask)
    out = _rotate(
        tl.where(low, y, partner_y), tl.where(low, cos, sin),
        tl.where(low, partner_y, y), tl.where(low, sin, cos), tl.where(low, -1.0, 1.0).to(dtype),
    )  # fmt: skip
    tl.store(out_ptr + cells, out, mask=mask)


@triton.jit(do_not_specialize=_INTEGER_ARGUMENTS, do_not_specialize_on_alignment=_BWD_POINTERS)
def _rms_norm_rotary_bwd_kernel(
    grad_ptr, x_ptr, weight_ptr, rstd_ptr, cos_ptr, sin_ptr, dx_ptr, dweight_ptr, n_rows, n_cols, period,
    rows_per_program, HEADS: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # The rotary adjoint rounds to bf16 first: dy1 = fma(g1, cos, g2 * sin), dy2 = fma(g2, cos, -(g1 * sin)). Then
    # with m = dy * weight and n = x * rstd: dx = fma(rstd, m, rstd * (-(1 / n_cols) * rstd² * sum(m * x) * x)) and
    # dweight = sum over rows of dy * (n -> bf16), each product rounded to bf16.
    program = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_COLS)
    half = n_cols // 2
    in_col = cols < n_cols
    low = tl.broadcast_to((cols < half)[None, :], (BLOCK_ROWS, BLOCK_COLS))
    dtype = dx_ptr.dtype.element_ty
    weight = tl.load(weight_ptr + cols, mask=in_col, other=0.0).to(tl.float32) + 0.0
    dweight = tl.zeros((BLOCK_COLS,), dtype=tl.float32)
    if BLOCK_ROWS == 1:
        first = program * rows_per_program
        last = min(first + rows_per_program, n_rows)
        step = 1
    else:
        first = program * BLOCK_ROWS
        last = n_rows
        step = tl.num_programs(0) * BLOCK_ROWS
    for start in range(first, last, step):
        rows = start + tl.arange(0, BLOCK_ROWS)
        in_row = rows < n_rows
        mask = in_row[:, None] & in_col[None, :]
        cells = rows[:, None] * n_cols + cols[None, :]
        tables = _table_rows(start, period, HEADS, BLOCK_ROWS)[:, None] * n_cols + cols[None, :]
        grad = tl.load(grad_ptr + cells, mask=mask, other=0.0)
        partner_grad = _load_other_half(grad_ptr + cells, half, low, mask)
        cos = _load_first_half(cos_ptr + tables, half, low, mask)
        sin = _load_first_half(sin_ptr + tables, half, low, mask)
        dy = _rotate(grad, cos, partner_grad, sin, tl.where(low, 1.0, -1.0).to(dtype))

        x = tl.load(x_ptr + cells, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=in_row, other=0.0)
        m = dy.to(tl.float32) * weight[None, :]
        projection = tl.sum(m * x, axis=1)
        if BLOCK_ROWS == 1:
            through_rstd = rstd[:, None] * ((-(1 / n_cols) * rstd * rstd * projection)[:, None] * x)
        else:
            through_rstd = rstd[:, None] * (-(1 / n_cols) * (rstd * rstd * projection)[:, None] * x)
        tl.store(dx_ptr + cells, tl.fma(rstd[:, None], m, through_rstd).to(dtype), mask=mask)
        dweight += tl.sum((dy * (x * rstd[:, None]).to(dtype)).to(tl.float32), 0)
    tl.store(dweight_ptr + program * n_cols + cols, dweight, mask=in_col)


def _forward(x: torch.Tensor, weight: torch.Tensor, eps: float, cos: torch.Tensor, sin: torch.Tensor):
    heads, width = x.shape[-2:]
    rows = x.contiguous().view(-1, width)
    out = torch.empty_like(rows)
    rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
    _rms_norm_rotary_fwd_kernel[(triton.cdiv(rows.shape[0], _BLOCK_ROWS),)](
        rows, weight, cos, sin, out, rstd, rows.shape[0], width, cos.shape[0] * cos.shape[1] * heads, eps,
        HEADS=heads, BLOCK_ROWS=_BLOCK_ROWS, BLOCK_COLS=triton.next_power_of_2(width), num_warps=_NUM_WARPS,
    )  # fmt: skip
    return out.view(x.shape), rstd


def _backward(grad_out, x, weight, rstd, cos, sin, needs_dweight: bool):
    heads, width = x.shape[-2:]
    n_rows = rstd.shape[0]
    programs = _sm_count(x.device.index)
    dx = torch.empty_like(x)
    partials = torch.empty(programs, width, device=x.device, dtype=torch.float32)
    _rms_norm_rotary_bwd_kernel[(programs,)](
        grad_out.contiguous(), x, weight, rstd, cos, sin, dx, partials, n_rows, width,
        cos.shape[0] * cos.shape[1] * heads, triton.cdiv(n_rows, programs),
        HEADS=heads, BLOCK_ROWS=1 if n_rows < _ROW_BACKWARD_BELOW_ROWS else _BLOCK_ROWS,
        BLOCK_COLS=triton.next_power_of_2(width), num_warps=_NUM_WARPS,
    )  # fmt: skip
    return dx, partials.sum(dim=0).to(weight.dtype) if needs_dweight else None


class _RMSNormRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, q_weight, k, k_weight, cos, sin, q_eps: float, k_eps: float):
        q, k = q.contiguous(), k.contiguous()
        q_out, q_rstd = _forward(q, q_weight, q_eps, cos, sin)
        k_out, k_rstd = _forward(k, k_weight, k_eps, cos, sin)
        ctx.save_for_backward(q, q_weight, q_rstd, k, k_weight, k_rstd, cos, sin)
        return q_out, k_out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        q, q_weight, q_rstd, k, k_weight, k_rstd, cos, sin = ctx.saved_tensors
        dq, dq_weight = _backward(grad_q, q, q_weight, q_rstd, cos, sin, ctx.needs_input_grad[1])
        dk, dk_weight = _backward(grad_k, k, k_weight, k_rstd, cos, sin, ctx.needs_input_grad[3])
        return dq, dq_weight, dk, dk_weight, None, None, None, None


def rms_norm_rotary(
    q: torch.Tensor,
    q_weight: torch.Tensor,
    q_eps: float,
    k: torch.Tensor,
    k_weight: torch.Tensor,
    k_eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The rotated norms of bf16 CUDA ``q`` and ``k`` of ``[B, S, H, D]`` (each its own ``H``, ``D`` even and at most
    256): ``x * rsqrt(mean(x²) + eps)`` in fp32, cast to bf16, times the bf16 ``[D]`` weight, then rotated by the first
    half of the contiguous bf16 ``[B or 1, S, D]`` tables, which get no gradient."""
    if cos.shape[0] != q.shape[0] and q.shape[1] * min(q.shape[2], k.shape[2]) < _BLOCK_ROWS:
        # A tile would cross the shared tables more than once.
        cos, sin = (table.expand(q.shape[0], -1, -1).contiguous() for table in (cos, sin))
    return _RMSNormRotary.apply(q, q_weight, k, k_weight, cos, sin, q_eps, k_eps)


def warm_rms_norm_rotary_kernels(device: torch.device, width: int, q_heads: int, k_heads: int) -> None:
    """Compile the forward and both backwards for ``q_heads`` and ``k_heads`` heads of ``width``. Rank-local."""
    for rows in (1, _ROW_BACKWARD_BELOW_ROWS):
        positions = triton.cdiv(rows, min(q_heads, k_heads))
        with torch.enable_grad():
            q, k = (
                torch.zeros(1, positions, heads, width, device=device, dtype=torch.bfloat16, requires_grad=True)
                for heads in (q_heads, k_heads)
            )
            weight = torch.zeros(width, device=device, dtype=torch.bfloat16)
            table = torch.zeros(1, positions, width, device=device, dtype=torch.bfloat16)
            outs = rms_norm_rotary(q, weight, 1e-6, k, weight, 1e-6, table, table)
            torch.autograd.grad(outs, (q, k), [torch.ones_like(out) for out in outs])
