"""Fused Triton kernels for Inkling 2's attention projections: the per-head ``L2Clip`` family (plain, scaled, scaled
then log-scaled by position) and the value ``UnweightedRMSNorm`` as one row kernel per direction, and the sigmoid gate
of ``GatedOutputProjection``. Each keeps upstream's fp32 math and its rounding points and saves only the run-dtype
inputs for backward."""

from __future__ import annotations

import itertools
import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import exp, log, rsqrt

_GATE_BLOCK = 1024


class _HeadNormVariant(NamedTuple):
    rms: bool
    has_scale: bool
    log_scale: bool


def _head_norm_tile(head_dim: int) -> tuple[int, int, int]:
    """``(BLOCK_T, BLOCK_D, ALIGN)``: about 4,096 elements per program, keyed on the head dim alone; ``ALIGN`` is the
    element multiple every row offset keeps (the strides the wrapper accepts), so loads vectorize."""
    block_d = triton.next_power_of_2(head_dim)
    return max(16, 4096 // block_d), block_d, math.gcd(head_dim, 16)


def _outer_strides(states: torch.Tensor) -> tuple[int, int, int]:
    """Batch, sequence and head strides; 0 on a size-1 dim, whose index is always 0."""
    return tuple(stride if size > 1 else 0 for size, stride in zip(states.shape[:3], states.stride()[:3], strict=True))


def _head_rows(states: torch.Tensor, align: int) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """``[batch, seq, heads, dim]`` states read in place when the head vectors are unit-stride and the outer strides
    multiples of ``align``, else a contiguous copy; with their outer strides."""
    if states.stride(-1) != 1 or any(stride % align for stride in _outer_strides(states)):
        states = states.contiguous()
    return states, _outer_strides(states)


@triton.jit
def _row_factor(y, threshold, eps, D: tl.constexpr, RMS: tl.constexpr):
    """Per-row ``(factor, norm, reciprocal)``: ``rsqrt(mean(y^2) + eps)`` for RMS (then ``norm`` and ``reciprocal``
    are unused), else ``clamp(threshold * (1 / (||y|| + eps)), max=1)``, the ``threshold / t`` of torch, which
    multiplies by the reciprocal."""
    ss = tl.sum(y * y, axis=1)
    if RMS:
        factor = rsqrt(ss * (1.0 / D) + eps)
        norm = ss
        recip = factor
    else:
        norm = tl.sqrt_rn(ss)
        recip = tl.div_rn(1.0, norm + eps)
        clip = recip * threshold
        factor = tl.where(clip > 1.0, 1.0, clip)
    return factor, norm, recip


@triton.jit
def _log_tau(pos_ptr, b, t, t_mask, pos_stride_b, pos_stride_t, alpha, inv_n_floor):
    """``1 + alpha * log(max((position + 1) / n_floor, 1))``; torch divides by a scalar as a multiply by its
    reciprocal."""
    pos = tl.load(pos_ptr + b * pos_stride_b + t * pos_stride_t, mask=t_mask, other=0)
    ratio = (pos + 1).to(tl.float32) * inv_n_floor
    return 1.0 + alpha * log(tl.where(ratio < 1.0, 1.0, ratio))


# The sequence length and every stride change with the batch; specialized, each class of them (1, a multiple of 16,
# neither) would compile its own binary mid-run. ``ALIGN`` restores the vector loads the stride classes would give.
@triton.jit(do_not_specialize=["seq_len", "stride_b", "stride_t", "stride_h", "pos_stride_b", "pos_stride_t"])
def _head_norm_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    seq_len,
    stride_b,
    stride_t,
    stride_h,
    pos_stride_b,
    pos_stride_t,
    threshold,
    eps,
    alpha,
    inv_n_floor,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALIGN: tl.constexpr,
    RMS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
):
    """Grid ``(cdiv(seq_len, BLOCK_T), heads, batch)``: one head of ``BLOCK_T`` tokens, written contiguous."""
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_D)
    t_mask = t < seq_len
    col_mask = cols < D
    mask = t_mask[:, None] & col_mask[None, :]

    rows = tl.multiple_of(b * stride_b + t * stride_t + h * stride_h, ALIGN)
    y = tl.load(x_ptr + rows[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        y = y * tl.load(scale_ptr + h * D + cols, mask=col_mask, other=0.0).to(tl.float32)[None, :]
    factor, _, _ = _row_factor(y, threshold, eps, D, RMS)
    z = y * factor[:, None]
    if LOG_SCALE:
        tau = _log_tau(pos_ptr, b, t, t_mask, pos_stride_b, pos_stride_t, alpha, inv_n_floor)
        # Upstream rounds the clipped states to the input dtype before the log scale.
        z = z.to(out_ptr.dtype.element_ty).to(tl.float32) * tau[:, None]
    out_rows = ((b * seq_len + t) * tl.num_programs(1) + h) * D
    tl.store(out_ptr + out_rows[:, None] + cols[None, :], z.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "stride_b",
        "stride_t",
        "stride_h",
        "g_stride_b",
        "g_stride_t",
        "g_stride_h",
        "pos_stride_b",
        "pos_stride_t",
    ]
)
def _head_norm_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    dout_ptr,
    dx_ptr,
    dscale_partial_ptr,
    seq_len,
    stride_b,
    stride_t,
    stride_h,
    g_stride_b,
    g_stride_t,
    g_stride_h,
    pos_stride_b,
    pos_stride_t,
    threshold,
    eps,
    alpha,
    inv_n_floor,
    D: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ALIGN: tl.constexpr,
    RMS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    SCALE_GRAD: tl.constexpr,
):
    """Grid as the forward. Recomputes the row factor; with ``SCALE_GRAD``, stores this program's fp32
    ``sum_t dy * x`` for the scale gradient at ``[program, head]``."""
    h = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_D)
    t_mask = t < seq_len
    col_mask = cols < D
    mask = t_mask[:, None] & col_mask[None, :]

    rows = tl.multiple_of(b * stride_b + t * stride_t + h * stride_h, ALIGN)
    x = tl.load(x_ptr + rows[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    g_rows = tl.multiple_of(b * g_stride_b + t * g_stride_t + h * g_stride_h, ALIGN)
    dz = tl.load(dout_ptr + g_rows[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        s = tl.load(scale_ptr + h * D + cols, mask=col_mask, other=0.0).to(tl.float32)
        y = x * s[None, :]
    else:
        y = x
    factor, norm, recip = _row_factor(y, threshold, eps, D, RMS)
    if LOG_SCALE:
        tau = _log_tau(pos_ptr, b, t, t_mask, pos_stride_b, pos_stride_t, alpha, inv_n_floor)
        dz = (dz * tau[:, None]).to(dx_ptr.dtype.element_ty).to(tl.float32)

    dfactor = tl.sum(dz * y, axis=1)
    if RMS:
        dmean = (-0.5 * dfactor) * (factor * factor * factor) * (1.0 / D)
        dy = dz * factor[:, None] + y * (dmean * 2.0)[:, None]
    else:
        # torch's clamp passes the gradient at the bound; its vector_norm has a zero gradient at a zero norm.
        dnorm = tl.where(recip * threshold <= 1.0, (dfactor * threshold) * -(recip * recip), 0.0)
        dy = dz * factor[:, None] + y * tl.where(norm > 0.0, tl.div_rn(dnorm, norm), 0.0)[:, None]
    if HAS_SCALE:
        dx = dy * s[None, :]
        if SCALE_GRAD:
            partial_row = (tl.program_id(2) * tl.num_programs(0) + tl.program_id(0)) * tl.num_programs(1) + h
            tl.store(dscale_partial_ptr + partial_row.to(tl.int64) * D + cols, tl.sum(dy * x, axis=0), mask=col_mask)
    else:
        dx = dy
    dx_rows = ((b * seq_len + t) * tl.num_programs(1) + h) * D
    tl.store(dx_ptr + dx_rows[:, None] + cols[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)


class _FusedHeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        rms: bool,
        threshold: float,
        eps: float,
        log_scaling_alpha: float,
        log_scaling_n_floor: float,
    ) -> torch.Tensor:
        batch, seq_len, heads, head_dim = hidden_states.shape
        block_t, block_d, align = _head_norm_tile(head_dim)
        x, strides = _head_rows(hidden_states, align)
        positions = None if position_ids is None else position_ids.to(torch.int64).expand(batch, seq_len)
        scale = None if scale is None else scale.contiguous()
        variant = _HeadNormVariant(rms, scale is not None, positions is not None)
        scalars = (float(threshold), float(eps), float(log_scaling_alpha), 1.0 / float(log_scaling_n_floor))
        out = torch.empty((batch, seq_len, heads, head_dim), device=x.device, dtype=x.dtype)
        _head_norm_fwd_kernel[(triton.cdiv(seq_len, block_t), heads, batch)](
            x,
            scale,
            positions,
            out,
            seq_len,
            *strides,
            *(positions.stride() if positions is not None else (0, 0)),
            *scalars,
            D=head_dim,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            ALIGN=align,
            RMS=variant.rms,
            HAS_SCALE=variant.has_scale,
            LOG_SCALE=variant.log_scale,
            num_warps=4,
            # Keeps each multiply and add rounded on its own, as upstream's separate torch ops round them.
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(x, scale, positions)
        ctx.variant, ctx.scalars = variant, scalars
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, scale, positions = ctx.saved_tensors
        variant = ctx.variant
        batch, seq_len, heads, head_dim = x.shape
        block_t, block_d, align = _head_norm_tile(head_dim)
        dout, g_strides = _head_rows(grad_out, align)
        t_blocks = triton.cdiv(seq_len, block_t)
        scale_grad = variant.has_scale and ctx.needs_input_grad[1]
        dscale_partial = (
            torch.empty((batch * t_blocks, heads, head_dim), device=x.device, dtype=torch.float32)
            if scale_grad
            else None
        )
        dx = torch.empty((batch, seq_len, heads, head_dim), device=x.device, dtype=x.dtype)
        _head_norm_bwd_kernel[(t_blocks, heads, batch)](
            x,
            scale,
            positions,
            dout,
            dx,
            dscale_partial,
            seq_len,
            *_outer_strides(x),
            *g_strides,
            *(positions.stride() if positions is not None else (0, 0)),
            *ctx.scalars,
            D=head_dim,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            ALIGN=align,
            RMS=variant.rms,
            HAS_SCALE=variant.has_scale,
            LOG_SCALE=variant.log_scale,
            SCALE_GRAD=scale_grad,
            num_warps=4,
            enable_fp_fusion=False,
        )
        dscale = dscale_partial.sum(dim=0).to(scale.dtype) if scale_grad else None
        return dx, dscale, None, None, None, None, None, None


@triton.jit(do_not_specialize=["n_elements"])
def _output_gate_fwd_kernel(attn_ptr, gate_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    attn = tl.load(attn_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.div_rn(1.0, 1.0 + exp(-tl.load(gate_ptr + offs, mask=mask).to(tl.float32)))
    tl.store(out_ptr + offs, (attn * gate).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _output_gate_bwd_kernel(attn_ptr, gate_ptr, dout_ptr, dattn_ptr, dgate_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    attn = tl.load(attn_ptr + offs, mask=mask).to(tl.float32)
    gate = tl.div_rn(1.0, 1.0 + exp(-tl.load(gate_ptr + offs, mask=mask).to(tl.float32)))
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dattn_ptr + offs, (dout * gate).to(dattn_ptr.dtype.element_ty), mask=mask)
    # torch's sigmoid backward: grad * (1 - y) * y.
    tl.store(dgate_ptr + offs, (dout * attn * (1.0 - gate) * gate).to(dgate_ptr.dtype.element_ty), mask=mask)


class _FusedOutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn_output: torch.Tensor, gate_pre: torch.Tensor) -> torch.Tensor:
        attn, gate = attn_output.contiguous(), gate_pre.contiguous()
        n_elements = attn.numel()
        out = torch.empty(attn.shape, device=attn.device, dtype=attn.dtype)
        _output_gate_fwd_kernel[(triton.cdiv(n_elements, _GATE_BLOCK),)](
            attn, gate, out, n_elements, BLOCK=_GATE_BLOCK, num_warps=4
        )
        ctx.save_for_backward(attn, gate)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        attn, gate = ctx.saved_tensors
        n_elements = attn.numel()
        dattn, dgate = torch.empty_like(attn), torch.empty_like(gate)
        _output_gate_bwd_kernel[(triton.cdiv(n_elements, _GATE_BLOCK),)](
            attn, gate, grad_out.contiguous(), dattn, dgate, n_elements, BLOCK=_GATE_BLOCK, num_warps=4
        )
        return dattn, dgate


def fused_l2_clip(
    hidden_states: torch.Tensor,
    threshold: float,
    *,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor | None:
    """Inkling 2's ``L2Clip`` of ``[batch, seq, heads, head_dim]`` states, after the ``[heads, head_dim]`` ``scale``
    when given (``ScaledL2Clip``) and log-scaled by ``position_ids`` (``[batch, seq]`` or broadcastable) when given
    (``LogScaledL2Clip``); returns ``None`` off CUDA or for states of another rank."""
    if not hidden_states.is_cuda or hidden_states.ndim != 4:
        return None
    return _FusedHeadNorm.apply(
        hidden_states, scale, position_ids, False, threshold, 1e-6, log_scaling_alpha, log_scaling_n_floor
    )


def fused_unweighted_rms_norm(hidden_states: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Inkling 2's ``UnweightedRMSNorm`` of ``[batch, seq, heads, head_dim]`` value states; returns ``None`` off CUDA
    or for states of another rank."""
    if not hidden_states.is_cuda or hidden_states.ndim != 4:
        return None
    return _FusedHeadNorm.apply(hidden_states, None, None, True, 0.0, eps, 0.0, 1.0)


def fused_output_gate(attn_output: torch.Tensor, gate_pre: torch.Tensor) -> torch.Tensor | None:
    """``(attn_output.float() * sigmoid(gate_pre.float())).to(attn_output.dtype)``, the gate of Inkling 2's
    ``GatedOutputProjection``; returns ``None`` off CUDA or when the shapes differ."""
    if not attn_output.is_cuda or attn_output.shape != gate_pre.shape:
        return None
    return _FusedOutputGate.apply(attn_output, gate_pre)


def _head_norm_signatures(model: torch.nn.Module) -> set[tuple[_HeadNormVariant, int]]:
    """``(variant, head_dim)`` of every projection norm in ``model``."""
    found = set()
    for module in model.modules():
        name, norm_name = type(module).__name__, type(getattr(module, "norm", None)).__name__
        if name.endswith(("QueryProjection", "RelativePositionBias")):
            found.add(
                (_HeadNormVariant(False, True, norm_name.endswith("LogScaledL2Clip")), module.norm.scale.shape[-1])
            )
        elif name.endswith("KeyValueProjection"):
            found.add((_HeadNormVariant(norm_name.endswith("UnweightedRMSNorm"), False, False), module.head_dim))
    return found


def warm_inkling2_projection_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the head-norm and output-gate Triton kernels for each variant and head dim of ``model`` on CUDA, so no
    rank compiles one mid-run. Triton builds one binary per pointer dtype and an input arrives in the run dtype or in
    fp32, so each is warmed at both, and a scale with and without its gradient."""
    if not torch.cuda.is_available():
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    dtypes = sorted({dtype, torch.float32}, key=str)
    position_ids = torch.arange(4, device=device).unsqueeze(0)
    for (variant, head_dim), x_dtype in itertools.product(sorted(_head_norm_signatures(model)), dtypes):
        scale_options = itertools.product(dtypes, (False, True)) if variant.has_scale else ((None, False),)
        for scale_dtype, scale_grad in scale_options:
            x = torch.zeros((1, 4, 2, head_dim), device=device, dtype=x_dtype, requires_grad=True)
            scale = (
                None
                if scale_dtype is None
                else torch.ones((2, head_dim), device=device, dtype=scale_dtype, requires_grad=scale_grad)
            )
            positions = position_ids if variant.log_scale else None
            _FusedHeadNorm.apply(x, scale, positions, variant.rms, 1.0, 1e-6, 0.1, 2.0).sum().backward()
    if not any(type(module).__name__.endswith("GatedOutputProjection") for module in model.modules()):
        return
    for attn_dtype, gate_dtype in itertools.product(dtypes, dtypes):
        attn = torch.zeros((1, 4, 64), device=device, dtype=attn_dtype, requires_grad=True)
        gate = torch.zeros((1, 4, 64), device=device, dtype=gate_dtype, requires_grad=True)
        _FusedOutputGate.apply(attn, gate).sum().backward()
