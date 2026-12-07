"""Fused Triton kernels for Inkling 2's block/message attention residuals and Inkling-2-Mini's message gates (the
normalized ``down_proj`` input and the blend). Eliminates per-call ``torch.cat``, fp32 state copies, eager RMSNorm
chains, and fp32 GEMMs while keeping ``O(N * K)`` saved state instead of ``[N, K, H]`` normalized stacks."""

from __future__ import annotations

import itertools

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

_SUPPORTED_QUERIES = (1, 2, 3, 4)
_GATE_BLOCK = 1024


def _residual_block_h(hidden: int) -> int:
    """Single-pass tile when ``hidden <= 4096`` (Inkling-2-Mini: 2304), else 2048-wide chunks (Small: 4608)."""
    return triton.next_power_of_2(hidden) if hidden <= 4096 else 2048


@triton.jit(do_not_specialize=["n_tokens", "num_blocks"])
def _attn_res_logits_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    rstd_ptr,
    logits_ptr,
    n_tokens,
    num_blocks,
    stride_bt,
    stride_bk,
    stride_pt,
    scale,
    eps,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Grid ``(n_tokens, num_blocks + 1)``: one CTA per ``(t, k)`` computes ``rstd[t, k]`` and ``logits[t, k, m]``."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    k_total = num_blocks + 1
    if t >= n_tokens or k >= k_total:
        return

    ss = 0.0
    d0, d1, d2, d3 = 0.0, 0.0, 0.0, 0.0
    if k < num_blocks:
        b_base = blocks_ptr + t * stride_bt + k * stride_bk
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=0)
            if M >= 1:
                d0 += tl.sum(x * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            if M >= 2:
                d1 += tl.sum(x * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            if M >= 3:
                d2 += tl.sum(x * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            if M >= 4:
                d3 += tl.sum(x * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
    else:
        p_base = partial_ptr + t * stride_pt
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=0)
            if M >= 1:
                d0 += tl.sum(x * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            if M >= 2:
                d1 += tl.sum(x * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            if M >= 3:
                d2 += tl.sum(x * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32), axis=0)
            if M >= 4:
                d3 += tl.sum(x * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32), axis=0)

    rstd = tl.math.rsqrt(ss / H + eps)
    tl.store(rstd_ptr + t * k_total + k, rstd)
    l_base = logits_ptr + (t * k_total + k) * M
    if M >= 1:
        tl.store(l_base + 0, d0 * rstd * scale)
    if M >= 2:
        tl.store(l_base + 1, d1 * rstd * scale)
    if M >= 3:
        tl.store(l_base + 2, d2 * rstd * scale)
    if M >= 4:
        tl.store(l_base + 3, d3 * rstd * scale)


@triton.jit(do_not_specialize=["n_tokens", "num_blocks"])
def _attn_res_combine_kernel(
    blocks_ptr,
    partial_ptr,
    weights_ptr,
    out_ptr,
    n_tokens,
    num_blocks,
    stride_bt,
    stride_bk,
    stride_pt,
    stride_ot,
    stride_om,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Grid ``(n_tokens, cdiv(H, BLOCK_H))``: ``out[t, m, h] = sum_k weights[t, k, m] * x_{t, k, h}`` where
    ``weights = attn * rstd``."""
    t = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1)
    if t >= n_tokens:
        return

    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    k_total = num_blocks + 1
    b_base = blocks_ptr + t * stride_bt
    p_base = partial_ptr + t * stride_pt
    w_base = weights_ptr + t * k_total * M

    x_p = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
    if M >= 1:
        acc0 = tl.load(w_base + num_blocks * M + 0) * x_p
    if M >= 2:
        acc1 = tl.load(w_base + num_blocks * M + 1) * x_p
    if M >= 3:
        acc2 = tl.load(w_base + num_blocks * M + 2) * x_p
    if M >= 4:
        acc3 = tl.load(w_base + num_blocks * M + 3) * x_p

    for k in range(num_blocks):
        x = tl.load(b_base + k * stride_bk + offs, mask=mask, other=0.0).to(tl.float32)
        if M >= 1:
            acc0 += tl.load(w_base + k * M + 0) * x
        if M >= 2:
            acc1 += tl.load(w_base + k * M + 1) * x
        if M >= 3:
            acc2 += tl.load(w_base + k * M + 2) * x
        if M >= 4:
            acc3 += tl.load(w_base + k * M + 3) * x

    o_base = out_ptr + t * stride_ot
    if M >= 1:
        tl.store(o_base + offs, acc0, mask=mask)
    if M >= 2:
        tl.store(o_base + stride_om + offs, acc1, mask=mask)
    if M >= 3:
        tl.store(o_base + 2 * stride_om + offs, acc2, mask=mask)
    if M >= 4:
        tl.store(o_base + 3 * stride_om + offs, acc3, mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "num_blocks"])
def _attn_res_bwd_da_kernel(
    blocks_ptr,
    partial_ptr,
    do_ptr,
    rstd_ptr,
    da_ptr,
    n_tokens,
    num_blocks,
    stride_bt,
    stride_bk,
    stride_pt,
    stride_dot,
    stride_dom,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Grid ``(n_tokens, num_blocks + 1)``: ``dA[t, k, m] = rstd[t, k] * sum_h dO[t, m, h] * x_{t, k, h}``."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    k_total = num_blocks + 1
    if t >= n_tokens or k >= k_total:
        return

    rstd = tl.load(rstd_ptr + t * k_total + k)
    do_base = do_ptr + t * stride_dot
    d0, d1, d2, d3 = 0.0, 0.0, 0.0, 0.0
    if k < num_blocks:
        b_base = blocks_ptr + t * stride_bt + k * stride_bk
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 1:
                d0 += tl.sum(tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
            if M >= 2:
                d1 += tl.sum(tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
            if M >= 3:
                d2 += tl.sum(tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
            if M >= 4:
                d3 += tl.sum(tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
    else:
        p_base = partial_ptr + t * stride_pt
        for h0 in range(0, H, BLOCK_H):
            offs = h0 + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 1:
                d0 += tl.sum(tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
            if M >= 2:
                d1 += tl.sum(tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
            if M >= 3:
                d2 += tl.sum(tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)
            if M >= 4:
                d3 += tl.sum(tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32) * x, axis=0)

    da_base = da_ptr + (t * k_total + k) * M
    if M >= 1:
        tl.store(da_base + 0, d0 * rstd)
    if M >= 2:
        tl.store(da_base + 1, d1 * rstd)
    if M >= 3:
        tl.store(da_base + 2, d2 * rstd)
    if M >= 4:
        tl.store(da_base + 3, d3 * rstd)


@triton.jit(do_not_specialize=["n_tokens", "num_blocks"])
def _attn_res_bwd_dx_kernel(
    blocks_ptr,
    partial_ptr,
    queries_ptr,
    do_ptr,
    rstd_ptr,
    attn_ptr,
    dlogits_ptr,
    dblocks_ptr,
    dpartial_ptr,
    n_tokens,
    num_blocks,
    stride_bt,
    stride_bk,
    stride_pt,
    stride_dot,
    stride_dom,
    stride_dbt,
    stride_dbk,
    stride_dpt,
    scale,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Grid ``(n_tokens, num_blocks + 1)``: one CTA per ``(t, k)`` computes ``dx[t, k, :]`` through RMSNorm."""
    t = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    k_total = num_blocks + 1
    if t >= n_tokens or k >= k_total:
        return

    rstd = tl.load(rstd_ptr + t * k_total + k)
    a_base = attn_ptr + (t * k_total + k) * M
    dl_base = dlogits_ptr + (t * k_total + k) * M
    do_base = do_ptr + t * stride_dot

    a0 = tl.load(a_base + 0) if M >= 1 else 0.0
    a1 = tl.load(a_base + 1) if M >= 2 else 0.0
    a2 = tl.load(a_base + 2) if M >= 3 else 0.0
    a3 = tl.load(a_base + 3) if M >= 4 else 0.0
    dl0 = tl.load(dl_base + 0) * scale if M >= 1 else 0.0
    dl1 = tl.load(dl_base + 1) * scale if M >= 2 else 0.0
    dl2 = tl.load(dl_base + 2) * scale if M >= 3 else 0.0
    dl3 = tl.load(dl_base + 3) * scale if M >= 4 else 0.0

    if k < num_blocks:
        b_base = blocks_ptr + t * stride_bt + k * stride_bk
        db_base = dblocks_ptr + t * stride_dbt + k * stride_dbk
        if H <= BLOCK_H:
            offs = tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.zeros([BLOCK_H], dtype=tl.float32)
            if M >= 1:
                dy += a0 * tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl0 * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 2:
                dy += a1 * tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl1 * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 3:
                dy += a2 * tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl2 * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 4:
                dy += a3 * tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl3 * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
            coeff = (rstd * rstd / H) * tl.sum(dy * (x * rstd), axis=0)
            tl.store(db_base + offs, (rstd * dy - coeff * x).to(dblocks_ptr.dtype.element_ty), mask=mask)
        else:
            dot_dy_y = 0.0
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                x = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.zeros([BLOCK_H], dtype=tl.float32)
                if M >= 1:
                    dy += a0 * tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl0 * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 2:
                    dy += a1 * tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl1 * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 3:
                    dy += a2 * tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl2 * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 4:
                    dy += a3 * tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl3 * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
                dot_dy_y += tl.sum(dy * (x * rstd), axis=0)
            coeff = (rstd * rstd / H) * dot_dy_y
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                x = tl.load(b_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.zeros([BLOCK_H], dtype=tl.float32)
                if M >= 1:
                    dy += a0 * tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl0 * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 2:
                    dy += a1 * tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl1 * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 3:
                    dy += a2 * tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl2 * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 4:
                    dy += a3 * tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl3 * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(db_base + offs, (rstd * dy - coeff * x).to(dblocks_ptr.dtype.element_ty), mask=mask)
    else:
        p_base = partial_ptr + t * stride_pt
        dp_base = dpartial_ptr + t * stride_dpt
        if H <= BLOCK_H:
            offs = tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
            dy = tl.zeros([BLOCK_H], dtype=tl.float32)
            if M >= 1:
                dy += a0 * tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl0 * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 2:
                dy += a1 * tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl1 * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 3:
                dy += a2 * tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl2 * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
            if M >= 4:
                dy += a3 * tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                dy += dl3 * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
            coeff = (rstd * rstd / H) * tl.sum(dy * (x * rstd), axis=0)
            tl.store(dp_base + offs, (rstd * dy - coeff * x).to(dpartial_ptr.dtype.element_ty), mask=mask)
        else:
            dot_dy_y = 0.0
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                x = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.zeros([BLOCK_H], dtype=tl.float32)
                if M >= 1:
                    dy += a0 * tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl0 * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 2:
                    dy += a1 * tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl1 * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 3:
                    dy += a2 * tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl2 * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 4:
                    dy += a3 * tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl3 * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
                dot_dy_y += tl.sum(dy * (x * rstd), axis=0)
            coeff = (rstd * rstd / H) * dot_dy_y
            for h0 in range(0, H, BLOCK_H):
                offs = h0 + tl.arange(0, BLOCK_H)
                mask = offs < H
                x = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
                dy = tl.zeros([BLOCK_H], dtype=tl.float32)
                if M >= 1:
                    dy += a0 * tl.load(do_base + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl0 * tl.load(queries_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 2:
                    dy += a1 * tl.load(do_base + stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl1 * tl.load(queries_ptr + H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 3:
                    dy += a2 * tl.load(do_base + 2 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl2 * tl.load(queries_ptr + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
                if M >= 4:
                    dy += a3 * tl.load(do_base + 3 * stride_dom + offs, mask=mask, other=0.0).to(tl.float32)
                    dy += dl3 * tl.load(queries_ptr + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(dp_base + offs, (rstd * dy - coeff * x).to(dpartial_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "num_blocks"])
def _attn_res_bwd_dq_kernel(
    blocks_ptr,
    partial_ptr,
    rstd_ptr,
    dlogits_ptr,
    dq_partial_ptr,
    n_tokens,
    num_blocks,
    stride_bt,
    stride_bk,
    stride_pt,
    scale,
    H: tl.constexpr,
    M: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Split-T partial reduction for ``dQ[m, h] = scale * sum_{t, k} dlogit[t, k, m] * rstd[t, k] * x_{t, k, h}``."""
    pid_tb = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_m = tl.program_id(2)

    t0 = pid_tb.to(tl.int64) * BLOCK_T
    t1 = tl.minimum(t0 + BLOCK_T, n_tokens)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    k_total = num_blocks + 1

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for t in range(t0, t1):
        b_base = blocks_ptr + t * stride_bt
        p_base = partial_ptr + t * stride_pt
        r_base = rstd_ptr + t * k_total
        dl_base = dlogits_ptr + t * k_total * M + pid_m
        for k in range(num_blocks):
            w = tl.load(dl_base + k * M) * tl.load(r_base + k)
            x = tl.load(b_base + k * stride_bk + offs, mask=mask, other=0.0).to(tl.float32)
            acc += w * x
        w_p = tl.load(dl_base + num_blocks * M) * tl.load(r_base + num_blocks)
        x_p = tl.load(p_base + offs, mask=mask, other=0.0).to(tl.float32)
        acc += w_p * x_p
    acc *= scale
    out_off = (pid_tb.to(tl.int64) * M + pid_m) * H + offs
    tl.store(dq_partial_ptr + out_off, acc, mask=mask)


class _FusedAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        block_states: torch.Tensor,
        partial: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        lead_shape = partial.shape[:-1]
        num_blocks, hidden = block_states.shape[-2], partial.shape[-1]
        num_queries = queries.shape[0]
        n_tokens = partial[..., 0].numel()
        scale = hidden**-0.5
        block_h = _residual_block_h(hidden)

        blocks_3d = block_states.contiguous().view(n_tokens, num_blocks, hidden)
        partial_2d = partial.contiguous().view(n_tokens, hidden)
        q_2d = queries.float().contiguous().view(num_queries, hidden)

        k_total = num_blocks + 1
        rstd = torch.empty((n_tokens, k_total), device=partial.device, dtype=torch.float32)
        logits = torch.empty((n_tokens, k_total, num_queries), device=partial.device, dtype=torch.float32)
        _attn_res_logits_kernel[(n_tokens, k_total)](
            blocks_3d,
            partial_2d,
            q_2d,
            rstd,
            logits,
            n_tokens,
            num_blocks,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            scale,
            eps,
            H=hidden,
            M=num_queries,
            BLOCK_H=block_h,
            num_warps=4,
        )
        attn = logits.softmax(dim=1)
        weights = (attn * rstd.unsqueeze(-1)).contiguous()

        out = torch.empty((n_tokens, num_queries, hidden), device=partial.device, dtype=torch.float32)
        combine_block_h = 1024
        _attn_res_combine_kernel[(n_tokens, triton.cdiv(hidden, combine_block_h))](
            blocks_3d,
            partial_2d,
            weights,
            out,
            n_tokens,
            num_blocks,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            out.stride(0),
            out.stride(1),
            H=hidden,
            M=num_queries,
            BLOCK_H=combine_block_h,
            num_warps=4,
        )
        ctx.save_for_backward(blocks_3d, partial_2d, q_2d, rstd, attn)
        ctx.lead_shape = lead_shape
        ctx.queries_dtype = queries.dtype
        ctx.scale = scale
        return out.view(*lead_shape, num_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        blocks_3d, partial_2d, q_2d, rstd, attn = ctx.saved_tensors
        n_tokens, num_blocks, hidden = blocks_3d.shape
        num_queries = q_2d.shape[0]
        k_total = num_blocks + 1
        block_h = _residual_block_h(hidden)

        do_3d = grad_out.contiguous().view(n_tokens, num_queries, hidden)
        da = torch.empty((n_tokens, k_total, num_queries), device=blocks_3d.device, dtype=torch.float32)
        _attn_res_bwd_da_kernel[(n_tokens, k_total)](
            blocks_3d,
            partial_2d,
            do_3d,
            rstd,
            da,
            n_tokens,
            num_blocks,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            do_3d.stride(0),
            do_3d.stride(1),
            H=hidden,
            M=num_queries,
            BLOCK_H=block_h,
            num_warps=4,
        )
        dlogits = (attn * (da - (attn * da).sum(dim=1, keepdim=True))).contiguous()

        dblocks = torch.empty_like(blocks_3d)
        dpartial = torch.empty_like(partial_2d)
        _attn_res_bwd_dx_kernel[(n_tokens, k_total)](
            blocks_3d,
            partial_2d,
            q_2d,
            do_3d,
            rstd,
            attn,
            dlogits,
            dblocks,
            dpartial,
            n_tokens,
            num_blocks,
            blocks_3d.stride(0),
            blocks_3d.stride(1),
            partial_2d.stride(0),
            do_3d.stride(0),
            do_3d.stride(1),
            dblocks.stride(0),
            dblocks.stride(1),
            dpartial.stride(0),
            ctx.scale,
            H=hidden,
            M=num_queries,
            BLOCK_H=block_h,
            num_warps=4,
        )

        dq = None
        if ctx.needs_input_grad[2]:
            block_t = 64
            dq_block_h = 1024
            n_tb = triton.cdiv(n_tokens, block_t)
            dq_partial = torch.empty((n_tb, num_queries, hidden), device=blocks_3d.device, dtype=torch.float32)
            _attn_res_bwd_dq_kernel[(n_tb, triton.cdiv(hidden, dq_block_h), num_queries)](
                blocks_3d,
                partial_2d,
                rstd,
                dlogits,
                dq_partial,
                n_tokens,
                num_blocks,
                blocks_3d.stride(0),
                blocks_3d.stride(1),
                partial_2d.stride(0),
                ctx.scale,
                H=hidden,
                M=num_queries,
                BLOCK_T=block_t,
                BLOCK_H=dq_block_h,
                num_warps=4,
            )
            dq = dq_partial.sum(dim=0).to(ctx.queries_dtype)

        return (
            dblocks.view(*ctx.lead_shape, num_blocks, hidden),
            dpartial.view(*ctx.lead_shape, hidden),
            dq,
            None,
        )


@triton.jit(do_not_specialize=["n_elements"])
def _message_gate_blend_fwd_kernel(h_ptr, m_ptr, fg_ptr, mg_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask).to(tl.float32)
    fg = tanh(tl.load(fg_ptr + offs, mask=mask).to(tl.float32))
    mg = tanh(tl.load(mg_ptr + offs, mask=mask).to(tl.float32))
    tl.store(out_ptr + offs, (1.0 - fg) * h + mg * m, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _message_gate_blend_bwd_kernel(
    h_ptr,
    m_ptr,
    fg_ptr,
    mg_ptr,
    do_ptr,
    dh_ptr,
    dm_ptr,
    dfg_ptr,
    dmg_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    h = tl.load(h_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask).to(tl.float32)
    tf = tanh(tl.load(fg_ptr + offs, mask=mask).to(tl.float32))
    tm = tanh(tl.load(mg_ptr + offs, mask=mask).to(tl.float32))
    do = tl.load(do_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dh_ptr + offs, (do * (1.0 - tf)).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(dm_ptr + offs, (do * tm).to(dm_ptr.dtype.element_ty), mask=mask)
    tl.store(dfg_ptr + offs, (-do * h * (1.0 - tf * tf)).to(dfg_ptr.dtype.element_ty), mask=mask)
    tl.store(dmg_ptr + offs, (do * m * (1.0 - tm * tm)).to(dmg_ptr.dtype.element_ty), mask=mask)


class _FusedMessageGateBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, forget_pre: torch.Tensor, msg_pre: torch.Tensor):
        h, m, fg, mg = (t.contiguous() for t in (hidden, message, forget_pre, msg_pre))
        n_elements = h.numel()
        out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
        _message_gate_blend_fwd_kernel[(triton.cdiv(n_elements, _GATE_BLOCK),)](
            h, m, fg, mg, out, n_elements, BLOCK=_GATE_BLOCK, num_warps=4
        )
        ctx.save_for_backward(h, m, fg, mg)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, m, fg, mg = ctx.saved_tensors
        do = grad_out.contiguous()
        n_elements = h.numel()
        dh, dm, dfg, dmg = (torch.empty_like(t) for t in (h, m, fg, mg))
        _message_gate_blend_bwd_kernel[(triton.cdiv(n_elements, _GATE_BLOCK),)](
            h, m, fg, mg, do, dh, dm, dfg, dmg, n_elements, BLOCK=_GATE_BLOCK, num_warps=4
        )
        return dh, dm, dfg, dmg


@triton.jit
def _gate_norm_concat_fwd_kernel(h_ptr, m_ptr, out_ptr, eps, H: tl.constexpr, BLOCK_H: tl.constexpr):
    """Grid ``(n_tokens,)``: ``out[t] = [h[t] * rstd(h[t]), m[t] * rstd(m[t])]``, each half rounded once from fp32."""
    t = tl.program_id(0).to(tl.int64)
    h_base = h_ptr + t * H
    m_base = m_ptr + t * H
    ss_h = 0.0
    ss_m = 0.0
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        h = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss_h += tl.sum(h * h, axis=0)
        ss_m += tl.sum(m * m, axis=0)
    rstd_h = tl.math.rsqrt(ss_h / H + eps)
    rstd_m = tl.math.rsqrt(ss_m / H + eps)
    o_base = out_ptr + t * (2 * H)
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        h = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(o_base + offs, (h * rstd_h).to(out_ptr.dtype.element_ty), mask=mask)
        tl.store(o_base + H + offs, (m * rstd_m).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gate_norm_concat_bwd_kernel(h_ptr, m_ptr, dout_ptr, dh_ptr, dm_ptr, eps, H: tl.constexpr, BLOCK_H: tl.constexpr):
    """Grid ``(n_tokens,)``: per half, ``dx = dz * rstd - x * (rstd^3 / H) * sum(dz * x)``, with ``rstd`` recomputed."""
    t = tl.program_id(0).to(tl.int64)
    h_base = h_ptr + t * H
    m_base = m_ptr + t * H
    g_base = dout_ptr + t * (2 * H)
    ss_h = 0.0
    ss_m = 0.0
    dot_h = 0.0
    dot_m = 0.0
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        h = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        ss_h += tl.sum(h * h, axis=0)
        ss_m += tl.sum(m * m, axis=0)
        dot_h += tl.sum(tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32) * h, axis=0)
        dot_m += tl.sum(tl.load(g_base + H + offs, mask=mask, other=0.0).to(tl.float32) * m, axis=0)
    rstd_h = tl.math.rsqrt(ss_h / H + eps)
    rstd_m = tl.math.rsqrt(ss_m / H + eps)
    pull_h = dot_h * rstd_h * rstd_h * rstd_h / H
    pull_m = dot_m * rstd_m * rstd_m * rstd_m / H
    for h0 in range(0, H, BLOCK_H):
        offs = h0 + tl.arange(0, BLOCK_H)
        mask = offs < H
        h = tl.load(h_base + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_base + offs, mask=mask, other=0.0).to(tl.float32)
        dz_h = tl.load(g_base + offs, mask=mask, other=0.0).to(tl.float32)
        dz_m = tl.load(g_base + H + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + t * H + offs, (dz_h * rstd_h - h * pull_h).to(dh_ptr.dtype.element_ty), mask=mask)
        tl.store(dm_ptr + t * H + offs, (dz_m * rstd_m - m * pull_m).to(dm_ptr.dtype.element_ty), mask=mask)


class _FusedGateNormConcat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype):
        h, m = hidden.contiguous(), message.contiguous()
        width = h.shape[-1]
        out = torch.empty((*h.shape[:-1], 2 * width), device=h.device, dtype=out_dtype)
        _gate_norm_concat_fwd_kernel[(h.numel() // width,)](
            h, m, out, eps, H=width, BLOCK_H=_residual_block_h(width), num_warps=4
        )
        ctx.save_for_backward(h, m)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, m = ctx.saved_tensors
        width = h.shape[-1]
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        _gate_norm_concat_bwd_kernel[(h.numel() // width,)](
            h, m, grad_out.contiguous(), dh, dm, ctx.eps, H=width, BLOCK_H=_residual_block_h(width), num_warps=4
        )
        return dh, dm, None, None


def fused_attention_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    norm: torch.nn.Module,
) -> torch.Tensor | None:
    """``[..., M, H]`` fp32 weighted sum of RMS-normalized ``[block_states, partial]`` on CUDA for weightless RMSNorm
    and ``M in (1, 2, 3, 4)``; returns ``None`` off CUDA or outside that contract."""
    num_queries = queries.shape[0]
    if not block_states.is_cuda or getattr(norm, "weight", None) is not None or num_queries not in _SUPPORTED_QUERIES:
        return None
    eps = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-6)))
    return _FusedAttentionResidual.apply(block_states, partial_block_states, queries, eps)


def fused_message_gate_blend(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_pre: torch.Tensor,
    message_pre: torch.Tensor,
) -> torch.Tensor:
    """``(1 - tanh(forget_pre)) * hidden_states + tanh(message_pre) * message`` in fp32, fused on CUDA."""
    if hidden_states.is_cuda:
        return _FusedMessageGateBlend.apply(hidden_states, message, forget_pre, message_pre)
    return (1 - torch.tanh(forget_pre.float())) * hidden_states.float() + torch.tanh(
        message_pre.float()
    ) * message.float()


def fused_gate_norm_concat(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor | None:
    """``cat([rms_norm(hidden_states.float()), rms_norm(message.float())], -1).to(out_dtype)`` under the weightless RMS
    norm, the input of a message gate's ``down_proj``, as one kernel; returns ``None`` off CUDA, on no tokens or when
    the two shapes differ."""
    if not hidden_states.is_cuda or hidden_states.shape != message.shape or hidden_states.numel() == 0:
        return None
    return _FusedGateNormConcat.apply(hidden_states, message, eps, out_dtype)


def warm_inkling2_residual_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the Inkling 2 residual and message-gate Triton kernels for each ``(hidden, num_queries)`` signature on
    CUDA so no rank compiles mid-run. Triton builds one binary per pointer dtype, and a state, partial or gate input
    arrives in the run dtype or in fp32, so each kernel is warmed at both."""
    if not torch.cuda.is_available():
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    residual_sigs: set[tuple[int, int]] = set()
    gate_widths: set[int] = set()
    for module in model.modules():
        name = type(module).__name__
        if name.endswith("BlockAttentionResidual") and hasattr(module, "query"):
            q = module.query
            hidden = q.shape[-1]
            m = 1 if q.ndim == 1 else q.shape[0]
            if m in _SUPPORTED_QUERIES:
                residual_sigs.add((hidden, m))
        elif name.endswith("MessageAttentionResidual") and hasattr(module, "query"):
            q = module.query
            if q.ndim >= 2 and q.shape[-2] in _SUPPORTED_QUERIES:
                residual_sigs.add((q.shape[-1], q.shape[-2]))
        elif name.endswith("MessageGate"):
            gate_widths.add(module.down_proj.in_features // 2)

    dtypes = sorted({dtype, torch.float32}, key=str)
    for (hidden, m), blocks_dtype, partial_dtype in itertools.product(sorted(residual_sigs), dtypes, dtypes):
        blocks = torch.zeros((1, 4, 2, hidden), device=device, dtype=blocks_dtype, requires_grad=True)
        partial = torch.zeros((1, 4, hidden), device=device, dtype=partial_dtype, requires_grad=True)
        queries = torch.zeros((m, hidden), device=device, dtype=torch.float32, requires_grad=True)
        out = _FusedAttentionResidual.apply(blocks, partial, queries, 1e-6)
        out.sum().backward()
    if not gate_widths:
        return
    for hidden_dtype, message_dtype, gate_dtype in itertools.product(dtypes, dtypes, dtypes):
        h = torch.zeros((1, 4, 64), device=device, dtype=hidden_dtype, requires_grad=True)
        msg = torch.zeros((1, 4, 64), device=device, dtype=message_dtype, requires_grad=True)
        fg = torch.zeros((1, 4, 64), device=device, dtype=gate_dtype, requires_grad=True)
        mg = torch.zeros_like(fg, requires_grad=True)
        _FusedMessageGateBlend.apply(h, msg, fg, mg).sum().backward()
        # The norm kernel takes the width as a constant, and ``gate_dtype`` stands for ``down_proj``'s.
        for width in sorted(gate_widths):
            h = torch.zeros((1, 4, width), device=device, dtype=hidden_dtype, requires_grad=True)
            msg = torch.zeros((1, 4, width), device=device, dtype=message_dtype, requires_grad=True)
            _FusedGateNormConcat.apply(h, msg, 1e-6, gate_dtype).sum().backward()
