"""Rotary position embedding in one Triton pass each way: ``x * cos + rotate_half(x) * sin`` over ``[B, S, H, D]``
heads with ``[B, S, D]`` tables, alone or behind the heads' weightless RMS norm and a scale. Each product and the sum
round to ``x``'s dtype as the eager chain rounds them, so the result and its gradient are bit-identical to that
chain's."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.lowp.fake_quant_triton import mul_rn

# Elements one program holds; the row block is this over the padded head width.
_TILE_ELEMENTS = 8192
_NUM_WARPS = 8


@triton.jit
def _add_rn(a, b):
    """IEEE fp32 add the compiler cannot contract: left as a plain add, it fuses with one of the two products into
    an FMA, and that product is never rounded to the element dtype."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit(do_not_specialize=["n_rows", "heads", "n_positions"])
def _rotary_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, n_rows, heads, n_positions, width,
    ADJOINT: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # Forward: out[c] = x[c] * cos[c] + r[c] * sin[c], with r = (-x[half:], x[:half]). Its adjoint reads the partner
    # column's sine and flips the sign: dx[c] = g[c] * cos[c] + (g[c + half] * sin[c + half], -g[c - half] * sin[c - half]).
    # The sign is a multiply, as Triton lowers a negation to 0 - x, which turns a +0 into +0 where torch gives -0.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    half = width // 2
    low = cols < half
    partner = tl.where(low, cols + half, cols - half)
    mask = (rows < n_rows)[:, None] & (cols < width)[None, :]
    cells = rows[:, None] * width
    tables = ((rows // heads) % n_positions)[:, None] * width
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + cells + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rotated = tl.load(x_ptr + cells + partner[None, :], mask=mask, other=0.0).to(tl.float32)
    cos = tl.load(cos_ptr + tables + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if ADJOINT:
        sin = tl.load(sin_ptr + tables + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        sign = tl.where(low, 1.0, -1.0)
    else:
        sin = tl.load(sin_ptr + tables + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        sign = tl.where(low, -1.0, 1.0)
    rotated = mul_rn(rotated, tl.broadcast_to(sign[None, :], (BLOCK_ROWS, BLOCK_COLS)))
    out = _add_rn(mul_rn(x, cos).to(dtype).to(tl.float32), mul_rn(rotated, sin).to(dtype).to(tl.float32))
    if ADJOINT:
        # Autograd also adds the zero padding of a slice gradient, so a sum of two -0 comes out +0.
        out = _add_rn(out, tl.zeros((BLOCK_ROWS, BLOCK_COLS), tl.float32))
    tl.store(out_ptr + cells + cols[None, :], out.to(dtype), mask=mask)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, adjoint: bool) -> torch.Tensor:
    heads, width = x.shape[-2:]
    rows = x.contiguous().view(-1, width)
    out = torch.empty_like(rows)
    block_cols = triton.next_power_of_2(width)
    block_rows = max(1, _TILE_ELEMENTS // block_cols)
    _rotary_kernel[(triton.cdiv(rows.shape[0], block_rows),)](
        rows, cos, sin, out, rows.shape[0], heads, cos.shape[0] * cos.shape[1], width,
        ADJOINT=adjoint, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
    )  # fmt: skip
    return out.view(x.shape)


class _RotaryEmbed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(cos, sin)
        return _rotate(x, cos, sin, adjoint=False)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        return _rotate(grad_out, cos, sin, adjoint=True), None, None


def is_rotary_kernel_input(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Whether ``x`` and its tables meet :func:`rotary_embed`'s contract: plain CUDA tensors by exact type (a DTensor is
    a subclass), ``[B, S, H, D]`` heads of an even ``D``, and constant ``[B or 1, S, D]`` tables of ``x``'s dtype."""
    return (
        all(type(t) in (torch.Tensor, torch.nn.Parameter) and t.is_cuda for t in (x, cos, sin))
        and not (cos.requires_grad or sin.requires_grad)
        and x.dim() == 4
        and x.shape[-1] % 2 == 0
        and cos.dim() == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1:] == (x.shape[1], x.shape[3])
        and cos.dtype == sin.dtype == x.dtype
    )


def rotary_embed(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x * cos + rotate_half(x) * sin`` for a CUDA ``x`` of ``[B, S, H, D]`` with an even ``D`` and contiguous
    ``[B or 1, S, D]`` tables of ``x``'s dtype, which get no gradient."""
    return _RotaryEmbed.apply(x, cos, sin)


@triton.jit(do_not_specialize=["n_rows", "heads", "n_positions"])
def _head_norm_rotary_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, rstd_ptr, n_rows, heads, n_positions, width, eps, scale,
    ROTATE: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # The norm, the scale and the rotary each land in the element dtype, as three eager ops store them. A row's
    # partner columns are normed from a second load, since the norm scales a row by one factor.
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    in_row = rows < n_rows
    mask = in_row[:, None] & (cols < width)[None, :]
    cells = rows[:, None] * width
    dtype = out_ptr.dtype.element_ty
    x = tl.load(x_ptr + cells + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / width + eps)
    tl.store(rstd_ptr + rows, rstd, mask=in_row)
    factor = tl.full((BLOCK_ROWS, BLOCK_COLS), scale, dtype=tl.float32)
    out = mul_rn((x * rstd[:, None]).to(dtype).to(tl.float32), factor)
    if ROTATE:
        half = width // 2
        low = cols < half
        partner = tl.where(low, cols + half, cols - half)
        tables = ((rows // heads) % n_positions)[:, None] * width
        rotated = tl.load(x_ptr + cells + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        rotated = mul_rn((rotated * rstd[:, None]).to(dtype).to(tl.float32), factor).to(dtype).to(tl.float32)
        rotated = mul_rn(rotated, tl.broadcast_to(tl.where(low, -1.0, 1.0)[None, :], (BLOCK_ROWS, BLOCK_COLS)))
        cos = tl.load(cos_ptr + tables + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + tables + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        out = out.to(dtype).to(tl.float32)
        out = _add_rn(mul_rn(out, cos).to(dtype).to(tl.float32), mul_rn(rotated, sin).to(dtype).to(tl.float32))
    tl.store(out_ptr + cells + cols[None, :], out.to(dtype), mask=mask)


@triton.jit(do_not_specialize=["n_rows", "heads", "n_positions"])
def _head_norm_rotary_bwd_kernel(
    grad_ptr, x_ptr, cos_ptr, sin_ptr, rstd_ptr, dx_ptr, n_rows, heads, n_positions, width, scale,
    ROTATE: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr,
):  # fmt: skip
    # The rotary's adjoint, the scale and the norm's backward, each gradient landing in the element dtype as autograd
    # hands it to the next node. With n = x * r: dx = r * (dn - n * mean(dn * n)).
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_COLS)
    in_row = rows < n_rows
    mask = in_row[:, None] & (cols < width)[None, :]
    cells = rows[:, None] * width
    dtype = dx_ptr.dtype.element_ty
    grad = tl.load(grad_ptr + cells + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if ROTATE:
        half = width // 2
        low = cols < half
        partner = tl.where(low, cols + half, cols - half)
        tables = ((rows // heads) % n_positions)[:, None] * width
        rotated = tl.load(grad_ptr + cells + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        rotated = mul_rn(rotated, tl.broadcast_to(tl.where(low, 1.0, -1.0)[None, :], (BLOCK_ROWS, BLOCK_COLS)))
        cos = tl.load(cos_ptr + tables + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + tables + partner[None, :], mask=mask, other=0.0).to(tl.float32)
        grad = _add_rn(mul_rn(grad, cos).to(dtype).to(tl.float32), mul_rn(rotated, sin).to(dtype).to(tl.float32))
        # Autograd also adds the zero padding of a slice gradient, so a sum of two -0 comes out +0.
        grad = _add_rn(grad, tl.zeros((BLOCK_ROWS, BLOCK_COLS), tl.float32)).to(dtype).to(tl.float32)
    grad = mul_rn(grad, tl.full((BLOCK_ROWS, BLOCK_COLS), scale, dtype=tl.float32)).to(dtype).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=in_row, other=0.0)
    normed = tl.load(x_ptr + cells + cols[None, :], mask=mask, other=0.0).to(tl.float32) * rstd[:, None]
    mean = tl.sum(grad * normed, axis=1) / width
    dx = rstd[:, None] * (grad - normed * mean[:, None])
    tl.store(dx_ptr + cells + cols[None, :], dx.to(dtype), mask=mask)


class _HeadNormRotaryEmbed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, eps, scale, cos, sin):
        heads, width = x.shape[-2:]
        rows = x.contiguous().view(-1, width)
        out = torch.empty_like(rows)
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        block_cols = triton.next_power_of_2(width)
        block_rows = max(1, _TILE_ELEMENTS // block_cols)
        rotate = cos is not None
        ctx.launch = (
            rows.shape[0], heads, cos.shape[0] * cos.shape[1] if rotate else 1, width, scale, rotate, block_rows,
            block_cols,
        )  # fmt: skip
        _head_norm_rotary_fwd_kernel[(triton.cdiv(rows.shape[0], block_rows),)](
            rows, cos, sin, out, rstd, *ctx.launch[:4], eps, scale,
            ROTATE=rotate, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        ctx.save_for_backward(rows, rstd, cos, sin)
        return out.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows, rstd, cos, sin = ctx.saved_tensors
        n_rows, heads, n_positions, width, scale, rotate, block_rows, block_cols = ctx.launch
        dx = torch.empty_like(rows)
        _head_norm_rotary_bwd_kernel[(triton.cdiv(n_rows, block_rows),)](
            grad_out.contiguous().view(n_rows, width), rows, cos, sin, rstd, dx, n_rows, heads, n_positions, width,
            scale, ROTATE=rotate, BLOCK_ROWS=block_rows, BLOCK_COLS=block_cols, num_warps=_NUM_WARPS,
        )  # fmt: skip
        return dx.view(grad_out.shape), None, None, None, None


def head_norm_rotary_embed(
    x: torch.Tensor, eps: float, scale: float, cos: torch.Tensor | None = None, sin: torch.Tensor | None = None
) -> torch.Tensor:
    """``rotary(rms_norm(x) * scale)`` for a CUDA ``x`` of ``[B, S, H, D]``: the weightless RMS norm over ``D`` that
    :func:`halo.kernels.rms_norm.rms_norm` computes, a multiply by ``scale`` in fp32, as a tensor times a Python number
    multiplies (1.0 for none), and :func:`rotary_embed` under its contract, each rounded to ``x``'s dtype. With no
    tables the rotary is left out."""
    return _HeadNormRotaryEmbed.apply(x, eps, scale, cos, sin)


def warm_rotary_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward for ``dtype`` heads of ``width``. Rank-local."""
    x = torch.zeros(1, 1, 1, width, device=device, dtype=dtype, requires_grad=True)
    table = torch.zeros(1, 1, width, device=device, dtype=dtype)
    out = rotary_embed(x, table, table)
    torch.autograd.grad(out, x, torch.ones_like(out))


def warm_head_norm_rotary_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the forward and backward for ``dtype`` heads of ``width``, with the rotary and without. Rank-local."""
    table = torch.zeros(1, 1, width, device=device, dtype=dtype)
    for tables in ((table, table), (None, None)):
        x = torch.zeros(1, 1, 1, width, device=device, dtype=dtype, requires_grad=True)
        out = head_norm_rotary_embed(x, 1e-6, 1.0, *tables)
        torch.autograd.grad(out, x, torch.ones_like(out))
