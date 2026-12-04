"""Tiled causal attention for wide heads (``head_dim > 256``): cuBLAS fp32-output GEMMs over bounded ``(Q, K)`` tiles
with fused Triton online softmax forward and recompute backward. Holds ``O(S)`` saved state (``LSE``) instead of an
``[B, H, S, S]`` score matrix and avoids repeating KV heads."""

from __future__ import annotations

import logging

import torch
import triton
import triton.language as tl

from halo.kernels.fp32_matmul import bmm_fp32, to_autocast_dtype

logger = logging.getLogger(__name__)

# Maximum fp32 score-tile bytes per chunk; keeps transient memory bounded even at large batch sizes.
_TILE_BUDGET_BYTES = 256 * 2**20
_MAX_Q_CHUNK = 1024
_MIN_Q_CHUNK = 128
_K_CHUNK = 2048
_FWD_BLOCK_C = 1024
_BWD_BLOCK_C = 512
_HALF_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit(do_not_specialize=["rows", "cols", "q_start", "k_start", "qm"])
def _fwd_tile_softmax_kernel(
    scores_ptr,
    m_ptr,
    l_ptr,
    p_out_ptr,
    alpha_out_ptr,
    rows,
    cols,
    q_start,
    k_start,
    qm,
    scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    q_pos = q_start + (row % qm)
    m_old = tl.load(m_ptr + row)
    l_old = tl.load(l_ptr + row)
    row_base = row.to(tl.int64) * cols

    row_max = m_old
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = c < cols
        s = tl.load(scores_ptr + row_base + c, mask=mask, other=float("-inf")) * scale
        if IS_CAUSAL:
            s = tl.where(k_start + c <= q_pos, s, float("-inf"))
        row_max = tl.maximum(row_max, tl.max(s, axis=0))

    row_sum = 0.0
    for c0 in range(0, cols, BLOCK_C):
        c = c0 + tl.arange(0, BLOCK_C)
        mask = c < cols
        off = row_base + c
        s = tl.load(scores_ptr + off, mask=mask, other=float("-inf")) * scale
        if IS_CAUSAL:
            s = tl.where(k_start + c <= q_pos, s, float("-inf"))
        p = tl.where(mask, tl.exp(s - row_max), 0.0)
        row_sum += tl.sum(p, axis=0)
        tl.store(p_out_ptr + off, p.to(p_out_ptr.dtype.element_ty), mask=mask)

    alpha = tl.exp(m_old - row_max)
    tl.store(m_ptr + row, row_max)
    tl.store(l_ptr + row, l_old * alpha + row_sum)
    tl.store(alpha_out_ptr + row, alpha)


@triton.jit(do_not_specialize=["rows", "cols", "q_start", "k_start", "qm"])
def _bwd_tile_softmax_kernel(
    scores_ptr,
    dp_ptr,
    lse_ptr,
    delta_ptr,
    p_out_ptr,
    ds_out_ptr,
    rows,
    cols,
    q_start,
    k_start,
    qm,
    scale,
    IS_CAUSAL: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    c = col_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < cols
    off = row.to(tl.int64) * cols + c

    lse = tl.load(lse_ptr + row)
    delta = tl.load(delta_ptr + row)
    s = tl.load(scores_ptr + off, mask=mask, other=0.0)
    dp = tl.load(dp_ptr + off, mask=mask, other=0.0)

    p = tl.exp(s * scale - lse)
    if IS_CAUSAL:
        q_pos = q_start + (row % qm)
        p = tl.where(k_start + c <= q_pos, p, 0.0)
    ds = p * (dp - delta) * scale
    tl.store(p_out_ptr + off, p.to(p_out_ptr.dtype.element_ty), mask=mask)
    tl.store(ds_out_ptr + off, ds.to(ds_out_ptr.dtype.element_ty), mask=mask)


def resolve_tile_sizes(batch: int, heads: int, seq_len: int) -> tuple[int, int]:
    """``(q_chunk, k_chunk)`` keeping one fp32 score tile ``[B * H * q_chunk, k_chunk]`` within the tile budget."""
    k_chunk = min(_K_CHUNK, seq_len)
    bytes_per_q_row = batch * heads * k_chunk * 4
    q_chunk = _TILE_BUDGET_BYTES // max(bytes_per_q_row, 1)
    q_chunk = max(_MIN_Q_CHUNK, min(_MAX_Q_CHUNK, (q_chunk // 64) * 64 or _MIN_Q_CHUNK))
    return min(q_chunk, seq_len), k_chunk


class _ChunkedCausalAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
        batch, heads, seq_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        dtype = query.dtype
        q_chunk, k_chunk = resolve_tile_sizes(batch, heads, seq_len)

        q_flat = query.contiguous().view(batch * kv_heads, group, seq_len, dim)
        k_flat = key.contiguous().view(batch * kv_heads, seq_len, dim)
        v_flat = value.contiguous().view(batch * kv_heads, seq_len, dim)

        out = torch.empty((batch * kv_heads, group, seq_len, dim), device=query.device, dtype=dtype)
        lse = torch.empty((batch * kv_heads, group, seq_len), device=query.device, dtype=torch.float32)

        for q0 in range(0, seq_len, q_chunk):
            q1 = min(q0 + q_chunk, seq_len)
            qm = q1 - q0
            q_blk = q_flat[:, :, q0:q1].reshape(batch * kv_heads, group * qm, dim).contiguous()
            n_rows = batch * kv_heads * group * qm
            m_i = torch.full((n_rows,), float("-inf"), device=query.device, dtype=torch.float32)
            l_i = torch.zeros((n_rows,), device=query.device, dtype=torch.float32)
            alpha = torch.empty((n_rows,), device=query.device, dtype=torch.float32)
            acc = torch.zeros((batch * kv_heads, group * qm, dim), device=query.device, dtype=torch.float32)

            for k0 in range(0, q1, k_chunk):
                k1 = min(k0 + k_chunk, q1)
                kn = k1 - k0
                scores = bmm_fp32(q_blk, k_flat[:, k0:k1].transpose(1, 2))
                p_half = torch.empty((batch * kv_heads, group * qm, kn), device=query.device, dtype=dtype)
                _fwd_tile_softmax_kernel[(n_rows,)](
                    scores,
                    m_i,
                    l_i,
                    p_half,
                    alpha,
                    n_rows,
                    kn,
                    q0,
                    k0,
                    qm,
                    scale,
                    IS_CAUSAL=k1 > q0,
                    BLOCK_C=_FWD_BLOCK_C,
                    num_warps=8,
                )
                del scores
                if k0 > 0:
                    acc.mul_(alpha.view(batch * kv_heads, group * qm, 1))
                acc.add_(bmm_fp32(p_half, v_flat[:, k0:k1]))
                del p_half

            acc.div_(l_i.view(batch * kv_heads, group * qm, 1))
            out[:, :, q0:q1] = acc.to(dtype).view(batch * kv_heads, group, qm, dim)
            lse[:, :, q0:q1] = (m_i + torch.log(l_i)).view(batch * kv_heads, group, qm)

        out_4d = out.view(batch, heads, seq_len, dim)
        if any(ctx.needs_input_grad[:3]):
            ctx.save_for_backward(query, key, value, out_4d, lse.view(batch, heads, seq_len))
            ctx.scale = scale
        return out_4d

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        query, key, value, out, lse = ctx.saved_tensors
        needs_q, needs_k, needs_v = ctx.needs_input_grad[:3]
        batch, heads, seq_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        dtype = query.dtype
        scale = ctx.scale
        q_chunk, k_chunk = resolve_tile_sizes(batch, heads, seq_len)

        q_flat = query.contiguous().view(batch * kv_heads, group, seq_len, dim)
        k_flat = key.contiguous().view(batch * kv_heads, seq_len, dim)
        v_flat = value.contiguous().view(batch * kv_heads, seq_len, dim)
        do_flat = grad_out.contiguous().view(batch * kv_heads, group, seq_len, dim)
        delta_all = (do_flat.float() * out.view(batch * kv_heads, group, seq_len, dim).float()).sum(dim=-1)
        lse_all = lse.view(batch * kv_heads, group, seq_len)

        dq_flat = torch.empty_like(q_flat) if needs_q else None
        dk_flat = (
            torch.zeros((batch * kv_heads, seq_len, dim), device=query.device, dtype=torch.float32)
            if needs_k
            else None
        )
        dv_flat = (
            torch.zeros((batch * kv_heads, seq_len, dim), device=query.device, dtype=torch.float32)
            if needs_v
            else None
        )

        for q0 in range(0, seq_len, q_chunk):
            q1 = min(q0 + q_chunk, seq_len)
            qm = q1 - q0
            q_blk = q_flat[:, :, q0:q1].reshape(batch * kv_heads, group * qm, dim).contiguous()
            do_blk = do_flat[:, :, q0:q1].reshape(batch * kv_heads, group * qm, dim).contiguous()
            lse_blk = lse_all[:, :, q0:q1].reshape(-1).contiguous()
            delta_blk = delta_all[:, :, q0:q1].reshape(-1).contiguous()
            n_rows = batch * kv_heads * group * qm
            dq_acc = (
                torch.zeros((batch * kv_heads, group * qm, dim), device=query.device, dtype=torch.float32)
                if needs_q
                else None
            )

            for k0 in range(0, q1, k_chunk):
                k1 = min(k0 + k_chunk, q1)
                kn = k1 - k0
                k_blk = k_flat[:, k0:k1]
                v_blk = v_flat[:, k0:k1]

                scores = bmm_fp32(q_blk, k_blk.transpose(1, 2))
                dp = bmm_fp32(do_blk, v_blk.transpose(1, 2))
                p_half = torch.empty((batch * kv_heads, group * qm, kn), device=query.device, dtype=dtype)
                ds_half = torch.empty((batch * kv_heads, group * qm, kn), device=query.device, dtype=dtype)
                _bwd_tile_softmax_kernel[(n_rows, triton.cdiv(kn, _BWD_BLOCK_C))](
                    scores,
                    dp,
                    lse_blk,
                    delta_blk,
                    p_half,
                    ds_half,
                    n_rows,
                    kn,
                    q0,
                    k0,
                    qm,
                    scale,
                    IS_CAUSAL=k1 > q0,
                    BLOCK_C=_BWD_BLOCK_C,
                    num_warps=4,
                )
                del scores, dp
                if dv_flat is not None:
                    dv_flat[:, k0:k1].add_(bmm_fp32(p_half.transpose(1, 2), do_blk))
                del p_half
                if dq_acc is not None:
                    dq_acc.add_(bmm_fp32(ds_half, k_blk))
                if dk_flat is not None:
                    dk_flat[:, k0:k1].add_(bmm_fp32(ds_half.transpose(1, 2), q_blk))
                del ds_half

            if dq_flat is not None:
                dq_flat[:, :, q0:q1] = dq_acc.to(dtype).view(batch * kv_heads, group, qm, dim)

        return (
            None if dq_flat is None else dq_flat.view(batch, heads, seq_len, dim),
            None if dk_flat is None else dk_flat.to(dtype).view(batch, kv_heads, seq_len, dim),
            None if dv_flat is None else dv_flat.to(dtype).view(batch, kv_heads, seq_len, dim),
            None,
        )


def chunked_causal_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """Causal attention ``[B, S, H, D]`` over half-precision ``[B, H, S, D]`` inputs using tiled cuBLAS GEMMs and
    Triton online softmax."""
    query, key, value = to_autocast_dtype(query, key, value)
    with torch.autocast(query.device.type, enabled=False):
        out = _ChunkedCausalAttention.apply(query, key, value, float(scaling))
    return out.transpose(1, 2).contiguous()


def warm_chunked_attention_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both causal and non-causal tile softmax Triton kernels for ``dtype`` so no step compiles mid-run."""
    if dtype not in _HALF_DTYPES or device.type != "cuda":
        return
    n_rows, cols = 8, 64
    scores = torch.zeros((n_rows, cols), device=device, dtype=torch.float32)
    dp = torch.zeros_like(scores)
    vec = torch.zeros((n_rows,), device=device, dtype=torch.float32)
    out1 = torch.empty((n_rows, cols), device=device, dtype=dtype)
    out2 = torch.empty_like(out1)
    for is_causal in (False, True):
        _fwd_tile_softmax_kernel[(n_rows,)](
            scores,
            vec,
            vec,
            out1,
            vec,
            n_rows,
            cols,
            0,
            0,
            n_rows,
            1.0,
            IS_CAUSAL=is_causal,
            BLOCK_C=_FWD_BLOCK_C,
            num_warps=8,
        )
        _bwd_tile_softmax_kernel[(n_rows, 1)](
            scores,
            dp,
            vec,
            vec,
            out1,
            out2,
            n_rows,
            cols,
            0,
            0,
            n_rows,
            1.0,
            IS_CAUSAL=is_causal,
            BLOCK_C=_BWD_BLOCK_C,
            num_warps=4,
        )
