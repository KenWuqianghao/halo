"""Fused Triton Mamba-2 SSD chunk scan on ``fla.ops.chunk_simple_gla``'s kernels, its ``B`` and ``C`` read at their
groups' heads. Runs bf16/fp16 CUDA scans on tensor cores with fp32 state accumulation and native ``cu_seqlens`` document
isolation. The scan's inputs (time step, value and decay) come from one Triton kernel each way, and every kernel is
pre-warmed at model load so no rank compiles or autotunes mid-run."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice
from fla import backends as fla_backends
from fla.ops.common.chunk_h import BKV_LIST
from fla.ops.common.chunk_o import chunk_bwd_dqkwg, chunk_bwd_dv, chunk_fwd_o
from fla.ops.utils import chunk_local_cumsum, prepare_chunk_indices, prepare_chunk_offsets
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.op import exp2, unflatten_program_id
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, autotune_cache_kwargs, input_guard

from halo.kernels.gated_delta_backward import uses_torch_gated_backward

logger = logging.getLogger(__name__)

_HALF_DTYPES = (torch.bfloat16, torch.float16)
_WARM_TOKENS = 128
# The Mamba-2 mixer attributes that fix the scan's shapes and the projection layout the input kernels read.
_MIXER_DIMS = ("num_heads", "n_groups", "head_dim", "ssm_state_size", "intermediate_size", "conv_dim")
# Rows and heads per program of the scan-input kernels; a program holds BLOCK_ROWS x BLOCK_HEADS x head_dim values.
_BLOCK_ROWS = 16
_BLOCK_HEADS = 8
# fla's ``chunk_simple_gla`` default: tokens per chunk, and per stored state.
_SCAN_CHUNK = 64
# fla's search for ``chunk_fwd_kernel_h`` and ``chunk_bwd_kernel_dh``, so the grouped kernels tune over the same tiles.
_STATE_CONFIGS = [
    triton.Config({"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages)
    for BK in BKV_LIST
    for BV in BKV_LIST
    for num_warps in (1, 2, 4, 8)
    for num_stages in (2, 3, 4)
]


def supports_fla_mamba_scan() -> bool:
    """Whether fla's ``chunk_simple_gla`` kernels run the scan forward and backward on this CUDA stack. Where fla refuses its
    gated ``chunk_bwd_dqkwg`` kernel (SM90 under a miscompiling Triton, fla #640), the torch backend Halo registers at
    model load takes that one kernel, which needs fla's backend dispatch on."""
    return torch.cuda.is_available() and not (uses_torch_gated_backward() and fla_backends._DISPATCH_DISABLED)


@triton.jit
def _time_step(dt_ptr, bias_ptr, rows, heads, mask, stride_dt_row, H, lo, hi, SOFTPLUS: tl.constexpr):
    """Upstream's time-step chain in the storage dtype of ``dt``, rounded after each op as eager rounds: the bias add,
    softplus and the clamp. Returns the pre-softplus, pre-clamp and clamped values in fp32."""
    dtype = dt_ptr.dtype.element_ty
    raw = tl.load(dt_ptr + rows[:, None] * stride_dt_row + heads[None, :], mask=mask, other=0.0).to(tl.float32)
    bias = tl.load(bias_ptr + heads, mask=heads < H, other=0.0).to(dtype).to(tl.float32)
    pre = (raw + bias[None, :]).to(dtype).to(tl.float32)
    soft = pre
    if SOFTPLUS:
        # torch's softplus returns its input above 20 (beta 1).
        soft = tl.where(pre > 20.0, pre, libdevice.log1p(libdevice.exp(pre))).to(dtype).to(tl.float32)
    clamped = tl.minimum(tl.maximum(soft, lo), hi)
    # torch's clamp keeps a NaN, where Triton's minimum and maximum return the other operand.
    step = tl.where(soft != soft, soft, clamped).to(dtype).to(tl.float32)
    return pre, soft, step


@triton.jit(do_not_specialize=["R"])
def _scan_inputs_fwd_kernel(
    x_ptr,
    dt_ptr,
    bias_ptr,
    a_ptr,
    d_ptr,
    v_ptr,
    g_ptr,
    res_ptr,
    R,
    H,
    P,
    stride_x_row,
    stride_x_head,
    stride_dt_row,
    lo,
    hi,
    SOFTPLUS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    cols = tl.arange(0, BLOCK_P)
    row_head = (rows[:, None] < R) & (heads[None, :] < H)
    _, _, step = _time_step(dt_ptr, bias_ptr, rows, heads, row_head, stride_dt_row, H, lo, hi, SOFTPLUS)
    a = tl.load(a_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    tl.store(g_ptr + rows[:, None] * H + heads[None, :], a[None, :] * step, mask=row_head)
    mask = row_head[:, :, None] & (cols[None, None, :] < P)
    x_offsets = rows[:, None, None] * stride_x_row + heads[None, :, None] * stride_x_head + cols[None, None, :]
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    dense = (rows[:, None, None] * H + heads[None, :, None]) * P + cols[None, None, :]
    tl.store(v_ptr + dense, (x * step[:, :, None]).to(v_ptr.dtype.element_ty), mask=mask)
    d = tl.load(d_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    tl.store(res_ptr + dense, d[None, :, None] * x, mask=mask)


@triton.jit(do_not_specialize=["R"])
def _scan_inputs_bwd_kernel(
    x_ptr,
    dt_ptr,
    bias_ptr,
    a_ptr,
    d_ptr,
    dv_ptr,
    dg_ptr,
    dres_ptr,
    dx_ptr,
    ddt_ptr,
    da_partial_ptr,
    dbias_partial_ptr,
    dd_partial_ptr,
    R,
    H,
    P,
    stride_x_row,
    stride_x_head,
    stride_dt_row,
    lo,
    hi,
    SOFTPLUS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    dtype = dt_ptr.dtype.element_ty
    rows = (tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)).to(tl.int64)
    heads = tl.program_id(1) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)
    cols = tl.arange(0, BLOCK_P)
    row_head = (rows[:, None] < R) & (heads[None, :] < H)
    pre, soft, step = _time_step(dt_ptr, bias_ptr, rows, heads, row_head, stride_dt_row, H, lo, hi, SOFTPLUS)
    mask = row_head[:, :, None] & (cols[None, None, :] < P)
    x_offsets = rows[:, None, None] * stride_x_row + heads[None, :, None] * stride_x_head + cols[None, None, :]
    x = tl.load(x_ptr + x_offsets, mask=mask, other=0.0).to(tl.float32)
    dense = (rows[:, None, None] * H + heads[None, :, None]) * P + cols[None, None, :]
    dv = tl.load(dv_ptr + dense, mask=mask, other=0.0).to(tl.float32)
    dres = tl.load(dres_ptr + dense, mask=mask, other=0.0)
    d = tl.load(d_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    # x's two uses sum in fp32 before the one rounding to its dtype, as eager's fp32 copy of x sums them.
    dx = dv * step[:, :, None] + dres * d[None, :, None]
    tl.store(dx_ptr + dense, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    dg = tl.load(dg_ptr + rows[:, None] * H + heads[None, :], mask=row_head, other=0.0)
    a = tl.load(a_ptr + heads, mask=heads < H, other=0.0).to(tl.float32)
    # The fp32 time step's two uses sum in fp32, then its cast back to the storage dtype rounds once.
    d_step = (tl.sum(dv * x, axis=2) + dg * a[None, :]).to(dtype).to(tl.float32)
    # torch's clamp backward compares the input with each limit cast to the input's dtype.
    lo_kept, hi_kept = lo.to(dtype).to(tl.float32), hi.to(dtype).to(tl.float32)
    d_soft = tl.where((soft >= lo_kept) & (soft <= hi_kept), d_step, 0.0)
    d_pre = d_soft
    if SOFTPLUS:
        z = libdevice.exp(pre)
        d_pre = tl.where(pre > 20.0, d_soft, tl.math.div_rn(d_soft * z, z + 1.0)).to(dtype).to(tl.float32)
    tl.store(ddt_ptr + rows[:, None] * H + heads[None, :], d_pre.to(dtype), mask=row_head)
    partial = tl.program_id(0) * H + heads
    tl.store(da_partial_ptr + partial, tl.sum(tl.where(row_head, dg * step, 0.0), axis=0), mask=heads < H)
    tl.store(dbias_partial_ptr + partial, tl.sum(tl.where(row_head, d_pre, 0.0), axis=0), mask=heads < H)
    tl.store(dd_partial_ptr + partial, tl.sum(tl.sum(dres * x, axis=2), axis=0), mask=heads < H)


@triton.heuristics(
    {
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(configs=_STATE_CONFIGS, key=["BT", "K", "V"], **autotune_cache_kwargs)
@triton.jit(do_not_specialize=["T"])
def _grouped_state_fwd_kernel(
    k,
    v,
    h,
    g,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """fla's ``chunk_fwd_kernel_h`` for a per-token gate and ``[V, K]`` states, one state per chunk, with value head
    ``i_h`` reading the keys of its group ``i_h // (HV // H)``."""
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_h = tl.zeros([BK, BV], dtype=tl.float32)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_h = (o_v[:, None] < V) & (o_k[None, :] < K)
    if USE_INITIAL_STATE:
        p_h0 = h0 + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        b_h = tl.trans(tl.load(p_h0, mask=m_h, other=0.0)).to(tl.float32)

    for i_t in range(NT):
        i_t_int64 = i_t.to(tl.int64)
        o_t = i_t_int64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_k = k + (bos * H + i_h // (HV // H)) * K + o_k[:, None] + o_t[None, :] * (H * K)
        p_v = v + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
        p_h = h + ((boh + i_t_int64) * HV + i_h).to(tl.int64) * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_h, tl.trans(b_h).to(p_h.dtype.element_ty), mask=m_h)
        b_k = tl.load(p_k, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0)
        b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
        last_idx = min((i_t_int64 + 1) * BT, T) - 1
        b_g_last = tl.load(g + bos * HV + last_idx * HV + i_h)
        b_g = tl.load(g + bos * HV + o_t * HV + i_h, mask=m_t, other=0.0)
        b_h *= exp2(b_g_last)
        b_v = (b_v * exp2(b_g_last - b_g)[:, None]).to(b_v.dtype)
        b_h = tl.dot(b_k, b_v, b_h)

    if STORE_FINAL_STATE:
        p_ht = ht + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_ht, tl.trans(b_h).to(p_ht.dtype.element_ty), mask=m_h)


@triton.heuristics(
    {
        "STORE_INITIAL_STATE_GRADIENT": lambda args: args["dh0"] is not None,
        "USE_FINAL_STATE_GRADIENT": lambda args: args["dht"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(configs=_STATE_CONFIGS, key=["BT", "K", "V"], **autotune_cache_kwargs)
# A runtime scale, as fla keeps it on Hopper: a specialized scale of 1 miscompiles a masked load there.
@triton.jit(do_not_specialize=["T", "scale"])
def _grouped_state_bwd_kernel(
    q,
    g,
    do,
    dh,
    dht,
    dh0,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    """fla's ``chunk_bwd_kernel_dh`` for a per-token gate and ``[V, K]`` states, one state per chunk, with value head
    ``i_h`` reading the queries of its group ``i_h // (HV // H)``."""
    i_k, i_v, i_nh = unflatten_program_id(tl.cdiv(K, BK), tl.cdiv(V, BV))
    i_n, i_h = i_nh // HV, i_nh % HV
    if IS_VARLEN:
        bos, eos = tl.load(cu_seqlens + i_n).to(tl.int64), tl.load(cu_seqlens + i_n + 1).to(tl.int64)
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int64)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    b_dh = tl.zeros([BK, BV], dtype=tl.float32)
    o_k = i_k * BK + tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_dh = (o_v[:, None] < V) & (o_k[None, :] < K)
    if USE_FINAL_STATE_GRADIENT:
        p_dht = dht + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        b_dh += tl.trans(tl.load(p_dht, mask=m_dh, other=0.0)).to(tl.float32)

    for i_t in range(NT - 1, -1, -1):
        i_t_int64 = i_t.to(tl.int64)
        p_dh = dh + ((boh + i_t_int64) * HV + i_h).to(tl.int64) * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_dh, tl.trans(b_dh).to(p_dh.dtype.element_ty), mask=m_dh)
        last_idx = min(i_t_int64 * BT + BT, T) - 1
        o_t = i_t_int64 * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_q = q + (bos * H + i_h // (HV // H)) * K + o_k[:, None] + o_t[None, :] * (H * K)
        p_do = do + (bos * HV + i_h) * V + o_t[:, None] * (HV * V) + o_v[None, :]
        b_q = tl.load(p_q, mask=(o_k[:, None] < K) & m_t[None, :], other=0.0)
        b_q = (b_q * scale).to(b_q.dtype)
        b_do = tl.load(p_do, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)
        b_g = tl.load(g + (bos + o_t) * HV + i_h, mask=m_t, other=0.0)
        b_g_last = tl.load(g + (bos + last_idx) * HV + i_h)
        b_q = (b_q * exp2(b_g)[None, :]).to(b_q.dtype)
        b_dh *= exp2(b_g_last)
        b_dh = tl.dot(b_q, b_do.to(b_q.dtype), b_dh)

    if STORE_INITIAL_STATE_GRADIENT:
        p_dh0 = dh0 + i_nh * K * V + o_v[:, None] * K + o_k[None, :]
        tl.store(p_dh0, tl.trans(b_dh).to(p_dh0.dtype.element_ty), mask=m_dh)


def _flat_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor`` with batch and length merged, a view where the layout allows, unit stride on the last axis."""
    rows = tensor.flatten(0, 1)
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _ScanInputs(torch.autograd.Function):
    """``v = x * step``, ``g = A * step`` and the fp32 skip term ``D * x``, with ``step = clamp(softplus(dt + dt_bias))``
    rounded as eager rounds, in one kernel each way. ``x`` and ``dt`` may be strided views of the mixer's projections."""

    @staticmethod
    def forward(ctx, hidden_states, dt, dt_bias, A, D, dt_softplus: bool, dt_limit: tuple[float, float]):
        batch, length, heads, head_dim = hidden_states.shape
        x, step = _flat_rows(hidden_states), _flat_rows(dt)
        rows = x.shape[0]
        v = torch.empty((rows, heads, head_dim), device=x.device, dtype=x.dtype)
        g = torch.empty((rows, heads), device=x.device, dtype=torch.float32)
        residual = torch.empty((rows, heads, head_dim), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(rows, _BLOCK_ROWS), triton.cdiv(heads, _BLOCK_HEADS))
        _scan_inputs_fwd_kernel[grid](
            x,
            step,
            dt_bias,
            A,
            D,
            v,
            g,
            residual,
            rows,
            heads,
            head_dim,
            x.stride(0),
            x.stride(1),
            step.stride(0),
            float(dt_limit[0]),
            float(dt_limit[1]),
            SOFTPLUS=dt_softplus,
            BLOCK_ROWS=_BLOCK_ROWS,
            BLOCK_HEADS=_BLOCK_HEADS,
            BLOCK_P=triton.next_power_of_2(head_dim),
        )
        ctx.save_for_backward(x, step, dt_bias, A, D)
        ctx.shapes = (hidden_states.shape, dt.shape)
        ctx.dt_softplus, ctx.dt_limit = dt_softplus, dt_limit
        return (
            v.view(batch, length, heads, head_dim),
            g.view(batch, length, heads),
            residual.view(batch, length, heads, head_dim),
        )

    @staticmethod
    def backward(ctx, dv, dg, d_residual):
        x, step, dt_bias, A, D = ctx.saved_tensors
        x_shape, dt_shape = ctx.shapes
        rows, heads, head_dim = x.shape
        dv = torch.zeros_like(x) if dv is None else dv.reshape(rows, heads, head_dim).contiguous()
        dg = (
            torch.zeros((rows, heads), device=x.device, dtype=torch.float32)
            if dg is None
            else dg.reshape(rows, heads).float().contiguous()
        )
        d_residual = (
            torch.zeros((rows, heads, head_dim), device=x.device, dtype=torch.float32)
            if d_residual is None
            else d_residual.reshape(rows, heads, head_dim).float().contiguous()
        )
        dx = torch.empty((rows, heads, head_dim), device=x.device, dtype=x.dtype)
        d_dt = torch.empty((rows, heads), device=x.device, dtype=step.dtype)
        programs = triton.cdiv(rows, _BLOCK_ROWS)
        da_partial = torch.empty((programs, heads), device=x.device, dtype=torch.float32)
        dbias_partial = torch.empty((programs, heads), device=x.device, dtype=torch.float32)
        dd_partial = torch.empty((programs, heads), device=x.device, dtype=torch.float32)
        _scan_inputs_bwd_kernel[(programs, triton.cdiv(heads, _BLOCK_HEADS))](
            x,
            step,
            dt_bias,
            A,
            D,
            dv,
            dg,
            d_residual,
            dx,
            d_dt,
            da_partial,
            dbias_partial,
            dd_partial,
            rows,
            heads,
            head_dim,
            x.stride(0),
            x.stride(1),
            step.stride(0),
            float(ctx.dt_limit[0]),
            float(ctx.dt_limit[1]),
            SOFTPLUS=ctx.dt_softplus,
            BLOCK_ROWS=_BLOCK_ROWS,
            BLOCK_HEADS=_BLOCK_HEADS,
            BLOCK_P=triton.next_power_of_2(head_dim),
            # Eager rounds each product before a sum; a fused multiply-add would not.
            enable_fp_fusion=False,
        )
        # Eager adds the bias in dt's dtype, so its gradient rounds to that dtype once.
        d_bias = dbias_partial.sum(0).to(step.dtype).to(dt_bias.dtype)
        d_a = da_partial.sum(0).to(A.dtype)
        d_d = dd_partial.sum(0).to(D.dtype)
        return dx.view(x_shape), d_dt.view(dt_shape), d_bias, d_a, d_d, None, None


def _state_layout(batch: int, length: int, cu_seqlens: torch.Tensor | None) -> tuple[int, int, torch.Tensor | None]:
    """(sequences, stored chunks, each sequence's first chunk or ``None``), as fla's ``chunk_fwd_h`` derives them."""
    if cu_seqlens is None:
        return batch, triton.cdiv(length, _SCAN_CHUNK), None
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, _SCAN_CHUNK)
    return len(cu_seqlens) - 1, chunk_offsets[-1].item(), chunk_offsets


def _grouped_states(k, v, g, initial_state, output_final_state: bool, cu_seqlens, states_in_fp32: bool):
    """The state entering each chunk, ``[B, chunks, HV, V, K]``, and the final states or ``None``."""
    batch, length, groups, key_dim = k.shape
    heads, value_dim = v.shape[2], v.shape[3]
    sequences, chunks, chunk_offsets = _state_layout(batch, length, cu_seqlens)
    states = k.new_empty(batch, chunks, heads, value_dim, key_dim, dtype=torch.float32 if states_in_fp32 else k.dtype)
    final = k.new_empty(sequences, heads, value_dim, key_dim, dtype=torch.float32) if output_final_state else None

    def grid(meta):
        return (triton.cdiv(key_dim, meta["BK"]) * triton.cdiv(value_dim, meta["BV"]) * sequences * heads,)

    _grouped_state_fwd_kernel[grid](
        k=k,
        v=v,
        h=states,
        g=g,
        h0=initial_state,
        ht=final,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        T=length,
        H=groups,
        HV=heads,
        K=key_dim,
        V=value_dim,
        BT=_SCAN_CHUNK,
    )
    return states, final


def _grouped_state_grads(q, g, do, initial_state, dht, cu_seqlens):
    """The fp32 gradient of the state entering each chunk, ``[B, chunks, HV, V, K]``, and of the initial states or
    ``None``."""
    batch, length, groups, key_dim = q.shape
    heads, value_dim = do.shape[2], do.shape[3]
    sequences, chunks, chunk_offsets = _state_layout(batch, length, cu_seqlens)
    dh = q.new_empty(batch, chunks, heads, value_dim, key_dim, dtype=torch.float32)
    dh0 = None if initial_state is None else torch.empty_like(initial_state, dtype=torch.float32)

    def grid(meta):
        return (triton.cdiv(key_dim, meta["BK"]) * triton.cdiv(value_dim, meta["BV"]) * sequences * heads,)

    _grouped_state_bwd_kernel[grid](
        q=q,
        g=g,
        do=do,
        dh=dh,
        dht=dht,
        dh0=dh0,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        scale=1.0,
        T=length,
        H=groups,
        HV=heads,
        K=key_dim,
        V=value_dim,
        BT=_SCAN_CHUNK,
    )
    return dh, dh0


class _GroupedChunkScan(torch.autograd.Function):
    """fla's ``chunk_simple_gla`` at scale 1 with ``[V, K]`` states, ``q`` and ``k`` at their groups' heads: value head
    ``i`` of ``HV`` reads group ``i // (HV // H)``, as a ``repeat_interleave`` of the groups would place it, so no
    per-head copy of ``q`` or ``k`` is made. fla's output and gradient kernels read groups already, and its
    ``chunk_bwd_dqkwg`` sums each group's per-head ``dq`` and ``dk`` as the copy's backward would."""

    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(ctx, q, k, v, g, initial_state, output_final_state: bool, cu_seqlens, cu_seqlens_cpu):
        chunk_indices = (
            None
            if cu_seqlens is None
            else prepare_chunk_indices(cu_seqlens, _SCAN_CHUNK, cu_seqlens_cpu=cu_seqlens_cpu)
        )
        # fla's kernels take the gate's chunk-local cumulative sum in base 2.
        g = chunk_local_cumsum(
            g, chunk_size=_SCAN_CHUNK, scale=RCP_LN2, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )
        states, final_state = _grouped_states(
            k, v, g, initial_state, output_final_state, cu_seqlens, states_in_fp32=False
        )
        o = chunk_fwd_o(
            q=q,
            k=k,
            v=v,
            h=states,
            g=g,
            scale=1.0,
            state_v_first=True,
            cu_seqlens=cu_seqlens,
            chunk_size=_SCAN_CHUNK,
            chunk_indices=chunk_indices,
        )
        ctx.save_for_backward(q, k, v, g, initial_state, chunk_indices)
        ctx.cu_seqlens = cu_seqlens
        return o.to(q.dtype), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do, dht):
        q, k, v, g, initial_state, chunk_indices = ctx.saved_tensors
        cu_seqlens = ctx.cu_seqlens
        states, _ = _grouped_states(k, v, g, initial_state, False, cu_seqlens, states_in_fp32=True)
        dh, dh0 = _grouped_state_grads(q, g, do, initial_state, dht, cu_seqlens)
        layout = {"cu_seqlens": cu_seqlens, "chunk_size": _SCAN_CHUNK, "chunk_indices": chunk_indices}
        dq, dk, _, dg = chunk_bwd_dqkwg(
            q=q, k=k, v=v, do=do, h=states, dh=dh, g=g, scale=1.0, state_v_first=True, **layout
        )
        dv = chunk_bwd_dv(q=q, k=k, do=do, dh=dh, g=g, scale=1.0, state_v_first=True, **layout)
        dg = chunk_local_cumsum(dg, reverse=True, **layout).to(g)
        return dq.to(q), dk.to(k), dv.to(v), dg, dh0, None, None, None


@torch.compiler.disable
def mamba_chunk_scan_fla(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_states: torch.Tensor | None,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    return_final_states: bool,
    *,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Mamba-2 SSD chunk scan on fla's ``chunk_simple_gla`` kernels with ``[V, K]`` states, ``B`` and ``C`` read at
    their groups' heads.

    Returns ``(output_fp32, final_state_or_none)`` matching ``_grouped_chunk_scan``'s shapes and dtype contract.
    """
    batch, length, heads, head_dim = hidden_states.shape
    groups = B.shape[2]
    if heads % groups:
        raise ValueError(
            f"{heads} Mamba heads do not split into {groups} groups: the scan reads head i's B and C at group "
            "i // (heads // groups), which needs the heads to be a multiple of the groups"
        )
    if cu_seqlens is not None and initial_states is not None and initial_states.shape[0] != len(cu_seqlens) - 1:
        raise ValueError(
            f"{initial_states.shape[0]} initial states for {len(cu_seqlens) - 1} documents: the scan starts each "
            "document of cu_seqlens from its own state, so pass one per document or none"
        )
    scan_dtype = hidden_states.dtype

    v, g, residual = _ScanInputs.apply(hidden_states, dt, dt_bias, A.float(), D, dt_softplus, dt_limit)
    k, q = B.to(scan_dtype), C.to(scan_dtype)
    init = (
        None
        if initial_states is None
        else initial_states.to(dtype=torch.float32, device=hidden_states.device).contiguous()
    )

    if cu_seqlens is not None and batch > 1:
        q = q.reshape(1, batch * length, groups, -1)
        k = k.reshape(1, batch * length, groups, -1)
        v = v.reshape(1, batch * length, heads, head_dim)
        g = g.reshape(1, batch * length, heads)

    out, final_state = _GroupedChunkScan.apply(q, k, v, g, init, return_final_states, cu_seqlens, cu_seqlens_cpu)
    if cu_seqlens is not None and batch > 1:
        out = out.reshape(batch, length, heads, head_dim)
    output = out.float() + residual
    return output, final_state


def _cuda_mamba_mixers(model: torch.nn.Module) -> list[torch.nn.Module]:
    """One Mamba-2 mixer with a grouped gated norm per distinct shape, projection layout and device on CUDA."""
    mixers: dict[tuple, torch.nn.Module] = {}
    for module in model.modules():
        if not all(hasattr(module, name) for name in ("A_log", "D", "dt_bias", "time_step_limit")):
            continue
        dims = tuple(getattr(module, name, None) for name in _MIXER_DIMS)
        norm = getattr(module, "norm", None)
        if not (all(isinstance(dim, int) for dim in dims) and isinstance(getattr(norm, "group_size", None), int)):
            continue
        if not isinstance(getattr(norm, "weight", None), torch.Tensor) or module.dt_bias.device.type != "cuda":
            continue
        mixers.setdefault((*dims, module.dt_bias.device), module)
    return list(mixers.values())


def _warm_grouped_scan(mixer: torch.nn.Module, dtype: torch.dtype) -> None:
    device = mixer.dt_bias.device
    cu_cpu = torch.tensor([0, _WARM_TOKENS // 2, _WARM_TOKENS], dtype=torch.int64)
    cu_dev = cu_cpu.to(device=device)
    for cu_seqlens, cu_seqlens_cpu in ((None, None), (cu_dev, cu_cpu)):
        q = torch.zeros(
            1, _WARM_TOKENS, mixer.n_groups, mixer.ssm_state_size, device=device, dtype=dtype, requires_grad=True
        )
        k = torch.zeros_like(q, requires_grad=True)
        v = torch.zeros(
            1, _WARM_TOKENS, mixer.num_heads, mixer.head_dim, device=device, dtype=dtype, requires_grad=True
        )
        g = torch.zeros(1, _WARM_TOKENS, mixer.num_heads, device=device, dtype=torch.float32, requires_grad=True)
        out, _ = _GroupedChunkScan.apply(q, k, v, g, None, False, cu_seqlens, cu_seqlens_cpu)
        out.sum().backward()


def _gated_norm_warm_rows(mixer: torch.nn.Module) -> tuple[int, ...]:
    """Row counts that give fla's grouped norm backward each of the three rows-per-program values Triton specializes:
    1, a multiple of 16, and any other. Its grid, from fla's layer_norm_bwd: ``ns`` programs of ``ceil(rows / ns)``."""
    group_size = mixer.norm.group_size
    block = min(16384, triton.next_power_of_2(group_size))
    warps_per_program = max(block // 256, 1)
    sms = torch.cuda.get_device_properties(mixer.dt_bias.device).multi_processor_count
    ns = -(-sms * -(-4 // min(warps_per_program, 8)) // (mixer.intermediate_size // group_size))
    return 1, 3 * ns, 16 * ns


def _warm_scan_inputs_and_norm(mixer: torch.nn.Module, dtype: torch.dtype) -> None:
    """The scan-input kernels on views laid out as the mixer's projections, since Triton specializes on their strides,
    and the mixer's gated norm, both forward and backward. The parameters are cast to ``dtype``, as FSDP2's mixed
    precision casts them in the run, and are detached, so no parameter's gradient grows."""
    device, heads, inner = mixer.dt_bias.device, mixer.num_heads, mixer.intermediate_size
    projected = torch.zeros(
        1, _WARM_TOKENS, inner + mixer.conv_dim + heads, device=device, dtype=dtype, requires_grad=True
    )
    dt = projected[..., inner + mixer.conv_dim :]
    conv_out = torch.zeros(1, _WARM_TOKENS, mixer.conv_dim, device=device, dtype=dtype, requires_grad=True)
    hidden_states = conv_out[..., :inner].view(1, _WARM_TOKENS, heads, mixer.head_dim)
    A = -torch.exp(mixer.A_log.detach().to(dtype).float())
    dt_bias, D = mixer.dt_bias.detach().to(dtype), mixer.D.detach().to(dtype)
    v, g, residual = _ScanInputs.apply(hidden_states, dt, dt_bias, A, D, True, tuple(mixer.time_step_limit))
    torch.autograd.grad(v.float().sum() + g.sum() + residual.sum(), (conv_out, projected))
    weight = {"weight": mixer.norm.weight.detach().to(dtype)}
    for rows in _gated_norm_warm_rows(mixer):
        scan_output = torch.zeros(1, rows, inner, device=device, dtype=torch.float32, requires_grad=True)
        gate = torch.zeros(1, rows, inner, device=device, dtype=dtype, requires_grad=True)
        normed = torch.func.functional_call(mixer.norm, weight, (scan_output, gate))
        torch.autograd.grad(normed.sum(), (scan_output, gate))


def warm_mamba_scan_kernels(model: torch.nn.Module, *, dtype: torch.dtype) -> None:
    """Compile and autotune the dense and varlen Mamba-2 scan kernels, the scan-input kernels and the gated norm for
    each Mamba-2 mixer layout on CUDA. Rank-local; the caller fences it across ranks."""
    if dtype not in _HALF_DTYPES or not supports_fla_mamba_scan():
        return
    mixers = _cuda_mamba_mixers(model)
    if not mixers:
        return
    with torch.autocast("cuda", enabled=False):
        for mixer in mixers:
            _warm_grouped_scan(mixer, dtype)
            _warm_scan_inputs_and_norm(mixer, dtype)
    logger.info(f"Warmed the Mamba-2 scan, its input kernels and gated norm for {len(mixers)} mixer layout(s)")
