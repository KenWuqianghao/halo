"""Fused Triton kernels for Inkling 2's short convolutions with no cache, mask or packed-row markers: the static
depthwise causal convolution and the dynamic one whose taps add a per-token, per-head projection, each with its
residual and output scale in one launch per direction. Neither keeps an fp32 copy of its input, nor the dynamic
module's ``[B, T, C, K]`` taps."""

from __future__ import annotations

import functools
import itertools
import math

import torch
import triton
import triton.language as tl

_BLOCK_T = 16
_STATIC_BLOCK_C = 128
# A dynamic program holds one head's channels in one tile.
_MAX_HEAD_CHANNELS = 256


@functools.cache
def _output_scale(denominator: int) -> float:
    """``1 / sqrt(denominator)`` rounded to fp32: torch on CUDA divides an fp32 tensor by a Python scalar as a multiply
    by that reciprocal, in the forward and in its gradient."""
    one = torch.tensor(1.0, dtype=torch.float32)
    return (one / torch.tensor(math.sqrt(denominator), dtype=torch.float32)).item()


@triton.jit
def _tap_weight(
    w_ptr,
    dyn_ptr,
    rows,
    cols,
    row_mask,
    col_mask,
    lag: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
):
    """fp32 weight of the tap ``lag`` tokens back, for the tokens at ``rows``. The static convolution's weight is
    ``[C, K]`` in causal order, its last tap on the current token; the dynamic one's is ``[K, C]`` by lag, plus
    ``dyn[row, head, lag]`` from the ``[B, T, heads * K]`` projection."""
    if HAS_DYNAMIC:
        w = tl.load(w_ptr + lag * C + cols, mask=col_mask, other=0.0).to(tl.float32)
        head = tl.program_id(1)
        d = tl.load(dyn_ptr + rows * ((C // GROUP) * K) + head * K + lag, mask=row_mask, other=0.0).to(tl.float32)
        tap = w[None, :] + d[:, None]
    else:
        tap = tl.load(w_ptr + cols * K + (K - 1 - lag), mask=col_mask, other=0.0).to(tl.float32)[None, :]
    return tap


# ``seq_len`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile apart.
@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    out_ptr,
    seq_len,
    scale,
    C: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Grid ``(cdiv(T, BLOCK_T), cdiv(C, GROUP), B)``: ``out[t] = (sum_lag w_lag(t) * x[t - lag] + x[t]) * scale``,
    the oldest tap first as causal_conv1d sums."""
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    lanes = tl.arange(0, BLOCK_C)
    cols = tl.program_id(1) * GROUP + lanes
    col_mask = (lanes < GROUP) & (cols < C)
    rows = tl.program_id(2).to(tl.int64) * seq_len + t
    t_mask = t < seq_len

    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for i in tl.static_range(K):
        lag = K - 1 - i
        src_mask = t_mask & (t >= lag)
        x = tl.load(
            x_ptr + (rows - lag)[:, None] * C + cols[None, :], mask=src_mask[:, None] & col_mask[None, :], other=0.0
        ).to(tl.float32)
        acc += _tap_weight(w_ptr, dyn_ptr, rows, cols, t_mask, col_mask, lag, C, K, GROUP, HAS_DYNAMIC) * x
    # The last tap loaded is the current token: the residual.
    out = (acc + x) * scale
    tl.store(
        out_ptr + rows[:, None] * C + cols[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=t_mask[:, None] & col_mask[None, :],
    )


@triton.jit(do_not_specialize=["seq_len"])
def _short_conv_bwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    do_ptr,
    dx_ptr,
    ddyn_ptr,
    dw_partial_ptr,
    seq_len,
    scale,
    C: tl.constexpr,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    HAS_DYNAMIC: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Grid as the forward, with ``gy = dout * scale``: ``dx[t] = sum_lag w_lag(t + lag) * gy[t + lag] + gy[t]``;
    ``ddyn[t, head, lag]`` sums ``gy[t] * x[t - lag]`` over the head's channels; ``dw_partial`` takes this program's
    fp32 sum of the same products over its tokens, in the weight's layout."""
    pid_t = tl.program_id(0)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    lanes = tl.arange(0, BLOCK_C)
    cols = tl.program_id(1) * GROUP + lanes
    col_mask = (lanes < GROUP) & (cols < C)
    rows = tl.program_id(2).to(tl.int64) * seq_len + t
    t_mask = t < seq_len
    partial_row = (tl.program_id(2) * tl.num_programs(0) + pid_t).to(tl.int64)

    gy0 = (
        tl.load(do_ptr + rows[:, None] * C + cols[None, :], mask=t_mask[:, None] & col_mask[None, :], other=0.0).to(
            tl.float32
        )
        * scale
    )
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        dst_mask = (t + lag) < seq_len
        if lag == 0:
            gy = gy0
        else:
            gy = (
                tl.load(
                    do_ptr + (rows + lag)[:, None] * C + cols[None, :],
                    mask=dst_mask[:, None] & col_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                * scale
            )
        acc += _tap_weight(w_ptr, dyn_ptr, rows + lag, cols, dst_mask, col_mask, lag, C, K, GROUP, HAS_DYNAMIC) * gy
        if HAS_DYNAMIC or WEIGHT_GRAD:
            src_mask = t_mask & (t >= lag)
            x = tl.load(
                x_ptr + (rows - lag)[:, None] * C + cols[None, :],
                mask=src_mask[:, None] & col_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            products = gy0 * x
            if HAS_DYNAMIC:
                head = tl.program_id(1)
                tl.store(
                    ddyn_ptr + rows * ((C // GROUP) * K) + head * K + lag,
                    tl.sum(products, axis=1).to(ddyn_ptr.dtype.element_ty),
                    mask=t_mask,
                )
            if WEIGHT_GRAD:
                dw_offs = lag * C + cols if HAS_DYNAMIC else cols * K + (K - 1 - lag)
                tl.store(dw_partial_ptr + partial_row * (K * C) + dw_offs, tl.sum(products, axis=0), mask=col_mask)
    tl.store(
        dx_ptr + rows[:, None] * C + cols[None, :],
        (acc + gy0).to(dx_ptr.dtype.element_ty),
        mask=t_mask[:, None] & col_mask[None, :],
    )


def _launch(
    x: torch.Tensor, weight: torch.Tensor, dyn: torch.Tensor | None
) -> tuple[tuple[int, int, int], float, dict]:
    """``(grid, output scale, constexprs)`` of a call; ``dyn`` is ``None`` for the static convolution."""
    batch, seq_len, channels = x.shape
    if dyn is None:
        kernel_size = weight.shape[-1]
        group = block_c = _STATIC_BLOCK_C
        denominator = kernel_size + 1
    else:
        kernel_size = weight.shape[0]
        group = channels * kernel_size // dyn.shape[-1]
        block_c = triton.next_power_of_2(group)
        denominator = 2 * kernel_size + 1
    grid = (triton.cdiv(seq_len, _BLOCK_T), triton.cdiv(channels, group), batch)
    constexprs = {
        "C": channels,
        "K": kernel_size,
        "GROUP": group,
        "HAS_DYNAMIC": dyn is not None,
        "BLOCK_T": _BLOCK_T,
        "BLOCK_C": block_c,
    }
    return grid, _output_scale(denominator), constexprs


class _FusedShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, hidden_states: torch.Tensor, weight: torch.Tensor, dynamic_weights: torch.Tensor | None
    ) -> torch.Tensor:
        x, weight = hidden_states.contiguous(), weight.contiguous()
        dyn = None if dynamic_weights is None else dynamic_weights.contiguous()
        grid, scale, constexprs = _launch(x, weight, dyn)
        out = torch.empty_like(x)
        _short_conv_fwd_kernel[grid](
            x, weight, x if dyn is None else dyn, out, x.shape[1], scale, **constexprs, num_warps=4
        )
        ctx.save_for_backward(x, weight, dyn)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, dyn = ctx.saved_tensors
        grid, scale, constexprs = _launch(x, weight, dyn)
        weight_grad = ctx.needs_input_grad[1]
        dx = torch.empty_like(x)
        ddyn = None if dyn is None else torch.empty_like(dyn)
        dw_partial = None
        if weight_grad:
            dw_partial = torch.empty((grid[0] * grid[2], weight.numel()), device=x.device, dtype=torch.float32)
        _short_conv_bwd_kernel[grid](
            x,
            weight,
            x if dyn is None else dyn,
            grad_out.contiguous(),
            dx,
            x if ddyn is None else ddyn,
            x if dw_partial is None else dw_partial,
            x.shape[1],
            scale,
            WEIGHT_GRAD=weight_grad,
            **constexprs,
            num_warps=4,
        )
        dw = None if dw_partial is None else dw_partial.sum(dim=0).view(weight.shape).to(weight.dtype)
        return dx, dw, ddyn


def fused_short_convolution(hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """``Inkling2ShortConvolution`` with no cache, ``conv_mask``, ``seq_idx`` or bias: ``(conv(x) + x) / sqrt(K + 1)``
    in the input dtype, ``weight`` being ``conv1d.weight.squeeze(1)`` ``[C, K]``. The convolution sums fp32 products of
    the unrounded input as causal_conv1d does. ``None`` off CUDA."""
    if not hidden_states.is_cuda:
        return None
    return _FusedShortConvolution.apply(hidden_states, weight, None)


def fused_dynamic_short_convolution(
    hidden_states: torch.Tensor, dynamic_weights: torch.Tensor, static_weight: torch.Tensor
) -> torch.Tensor | None:
    """``Inkling2DynamicShortConvolution`` with no cache, ``conv_mask`` or ``seq_idx``, after its ``weight_proj``:
    ``dynamic_weights`` is that projection's ``[B, T, heads * K]`` output and ``static_weight`` the module's ``[K, C]``.
    ``None`` off CUDA or past 256 channels per head."""
    head_channels = hidden_states.shape[-1] * static_weight.shape[0] // dynamic_weights.shape[-1]
    if not hidden_states.is_cuda or head_channels > _MAX_HEAD_CHANNELS:
        return None
    return _FusedShortConvolution.apply(hidden_states, static_weight, dynamic_weights)


def _warm_convolution(
    channels: int,
    kernel_size: int,
    num_heads: int | None,
    x_dtype: torch.dtype,
    param_dtype: torch.dtype,
    weight_grad: bool,
    device: torch.device,
) -> None:
    x = torch.zeros((1, 4, channels), device=device, dtype=x_dtype, requires_grad=True)
    if num_heads is None:
        weight = torch.zeros((channels, kernel_size), device=device, dtype=param_dtype, requires_grad=weight_grad)
        dyn = None
    else:
        weight = torch.zeros((kernel_size, channels), device=device, dtype=param_dtype, requires_grad=weight_grad)
        dyn = torch.zeros((1, 4, num_heads * kernel_size), device=device, dtype=param_dtype, requires_grad=True)
    _FusedShortConvolution.apply(x, weight, dyn).sum().backward()


def warm_inkling2_convolution_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the Inkling 2 short-convolution kernels for each ``(channels, heads, K)`` signature of ``model`` on CUDA
    so no rank compiles mid-run. Triton builds one binary per pointer dtype: a hidden state arrives in the run dtype or
    in fp32, the weights and the dynamic projection in either, and the backward builds apart with a static-weight
    gradient, so each is warmed."""
    if not torch.cuda.is_available():
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    # ``(channels, K, heads)``, heads 0 for the static convolution.
    signatures: set[tuple[int, int, int]] = set()
    for module in model.modules():
        name = type(module).__name__
        if name.endswith("DynamicShortConvolution"):
            channels = module.static_weight.shape[-1]
            if channels // module.num_heads <= _MAX_HEAD_CHANNELS:
                signatures.add((channels, module.conv_kernel_size, module.num_heads))
        elif name.endswith("ShortConvolution"):
            signatures.add((module.conv1d.in_channels, module.conv_kernel_size, 0))
    dtypes = sorted({dtype, torch.float32}, key=str)
    for (channels, kernel_size, num_heads), x_dtype, param_dtype, weight_grad in itertools.product(
        sorted(signatures), dtypes, dtypes, (False, True)
    ):
        _warm_convolution(channels, kernel_size, num_heads or None, x_dtype, param_dtype, weight_grad, device)
