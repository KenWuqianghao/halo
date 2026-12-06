"""Far keys of an Inkling 2 full layer on the GPU's causal flash kernel.

The near band stays on FlexAttention, which reads the relative logits. Past ``rel_extent`` a score has no
bias, so one causal flash call covers that block when the row is a single document. The flash backward is
handed the merged output and the sink-inclusive log-sum-exp, which is the joint softmax over both bands.
"""

from __future__ import annotations

import importlib
import logging
import os

import torch

from halo.hardware import is_blackwell_gpu, is_hopper_gpu, supports_flash_attention
from halo.log import warn_once
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Flash's widest head, and the alignment its bf16/fp16 kernels require on the head dimension.
_FLASH_MAX_HEAD_DIM = 256
_FLASH_HEAD_ALIGNMENT = 8
# transformers turns deterministic flash on only for this value.
_DETERMINISTIC_ENV = "FLASH_ATTENTION_DETERMINISTIC"

_OPS_UNSET = object()
_ops_cache: tuple | None | object = _OPS_UNSET
_warned: set[str] = set()


class _FlashCallError(RuntimeError):
    """The installed flash forward does not take this call."""


def merge_disjoint_attention(
    near: torch.Tensor, near_lse: torch.Tensor, far: torch.Tensor, far_lse: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 output and the lse of one softmax over two disjoint key sets, from each set's output and lse. A query
    that reaches no key in either keeps lse -inf and a zero output."""
    # The result does not depend on the shift, so it carries no gradient.
    top = torch.maximum(near_lse, far_lse).detach()
    top = torch.where(torch.isfinite(top), top, 0.0)
    near_weight, far_weight = torch.exp(near_lse - top), torch.exp(far_lse - top)
    total = near_weight + far_weight
    reached = total > 0
    total = torch.where(reached, total, 1.0)
    out = near.float() * (near_weight / total).unsqueeze(-1) + far.float() * (far_weight / total).unsqueeze(-1)
    return out, torch.where(reached, top + torch.log(total), -torch.inf)


def far_query_slice(length: int, extent: int) -> tuple[slice, slice]:
    """Query rows ``[extent, length)`` and key rows ``[0, length - extent)``.

    Causal attention on that pair is exactly the keys at distance ``>= extent``. The near band is the other causal
    keys, distances ``0`` through ``extent - 1``."""
    if extent < 1 or length <= extent:
        raise ValueError(f"a far slice needs length > extent >= 1, got length {length} and extent {extent}.")
    return slice(extent, length), slice(0, length - extent)


def dense_far_geometry(
    *,
    sliding_window: int | None,
    attention_mask: torch.Tensor | None,
    one_document: bool,
    head_dim: int,
    q_heads: int,
    kv_heads: int,
    dtype: torch.dtype,
    cuda: bool,
) -> bool:
    """The far block is one dense causal flash call. A window, a padding mask or a packed restart is not."""
    if not cuda or not one_document or sliding_window is not None or attention_mask is not None:
        return False
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if kv_heads < 1 or q_heads % kv_heads != 0:
        return False
    return head_dim % _FLASH_HEAD_ALIGNMENT == 0 and 0 < head_dim <= _FLASH_MAX_HEAD_DIM


def merge_with_sink(
    near: torch.Tensor,
    near_lse: torch.Tensor,
    far: torch.Tensor,
    far_lse: torch.Tensor,
    sinks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[batch, seq, heads, dim]`` output and the sink-inclusive lse ``[batch, heads, seq]``.

    ``sinks`` is ``[batch, heads, seq, 1]``. The output dtype is ``near``'s. A sink of value 0 leaves the merged
    output, and the lse is ``logaddexp`` of the merged lse and the sink logit."""
    merged, lse = merge_disjoint_attention(near, near_lse, far, far_lse)
    sink = sinks.squeeze(-1).float()
    share = torch.sigmoid(lse - sink)
    out = (merged.float() * share.unsqueeze(-1)).to(near.dtype)
    return out.transpose(1, 2).contiguous(), torch.logaddexp(lse, sink)


def _candidate_modules() -> tuple[str, ...]:
    if not supports_flash_attention():
        return ()
    if is_blackwell_gpu():
        return ("flash_attn.cute", "flash_attn_interface", "flash_attn")
    if is_hopper_gpu():
        return ("flash_attn_interface", "flash_attn_3", "flash_attn")
    return ("flash_attn",)


def _find_ops() -> tuple | None:
    for module_name in _candidate_modules():
        try:
            module = importlib.import_module(module_name)  # noqa: PLC0415
        except ImportError:
            continue
        forward = getattr(module, "_flash_attn_forward", None)
        backward = getattr(module, "_flash_attn_backward", None)
        if forward is not None and backward is not None:
            return module_name, forward, backward
    return None


def _ops() -> tuple | None:
    global _ops_cache
    if _ops_cache is _OPS_UNSET:
        _ops_cache = _find_ops()
    return _ops_cache


def _reject_ops(reason: str) -> None:
    global _ops_cache
    _ops_cache = None
    if is_global_main_process():
        warn_once(
            logger,
            _warned,
            "flash-far",
            "Inkling 2 far attention stays on FlexAttention: the flash call does not match this build (%s).",
            reason,
        )


def _deterministic() -> bool:
    return os.environ.get(_DETERMINISTIC_ENV, "0") == "1"


def _flash_forward(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    ops = _ops()
    if ops is None:
        raise _FlashCallError("no flash forward is installed")
    _module_name, forward, _backward = ops
    try:
        # The Hopper FA3 forward: optional cache, varlen and rotary arguments, then the scale and the causal flag.
        out, lse, *_rest = forward(
            q,
            k,
            v,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scale,
            causal=True,
            window_size_left=-1,
            window_size_right=-1,
            attention_chunk=0,
            softcap=0.0,
            num_splits=1,
            pack_gqa=None,
            sm_margin=0,
        )
    except TypeError as error:
        raise _FlashCallError(str(error)) from error
    return out, lse


def _as_bhs(lse: torch.Tensor, batch: int, heads: int, seq: int) -> torch.Tensor:
    if lse.shape == (batch, heads, seq):
        return lse
    if batch == 1 and lse.shape == (heads, seq):
        return lse.unsqueeze(0)
    if heads != seq and lse.shape == (batch, seq, heads):
        return lse.transpose(1, 2).contiguous()
    raise ValueError(
        f"flash log-sum-exp shape {tuple(lse.shape)} is not [batch, heads, seq] ({batch}, {heads}, {seq})."
    )


def _lse_like(total_bhs: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    if like.shape == total_bhs.shape:
        return total_bhs.contiguous()
    if like.dim() == 2 and total_bhs.shape[0] == 1 and like.shape == total_bhs.shape[1:]:
        return total_bhs.squeeze(0).contiguous()
    if like.dim() == 3 and like.shape == (total_bhs.shape[0], total_bhs.shape[2], total_bhs.shape[1]):
        return total_bhs.transpose(1, 2).contiguous()
    raise ValueError(
        f"cannot put the merged log-sum-exp {tuple(total_bhs.shape)} into the flash layout {tuple(like.shape)}."
    )


def _flash_backward(
    grad: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ops = _ops()
    if ops is None:
        raise _FlashCallError("no flash backward is installed")
    _module_name, _forward, backward = ops
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    try:
        result = backward(
            grad,
            q,
            k,
            v,
            out,
            lse,
            None,
            None,
            None,
            None,
            None,
            None,
            dq,
            dk,
            dv,
            scale,
            True,
            -1,
            -1,
            0.0,
            _deterministic(),
            0,
        )
    except TypeError as error:
        raise _FlashCallError(str(error)) from error
    if isinstance(result, tuple) and len(result) >= 3 and result[0] is not None:
        dq, dk, dv = result[0], result[1], result[2]
    return dq, dk, dv


def _full_far(near: torch.Tensor, near_lse: torch.Tensor, far_out: torch.Tensor, far_lse: torch.Tensor, extent: int):
    far = torch.zeros_like(near)
    far_lse_full = torch.full_like(near_lse, float("-inf"))
    far[:, :, extent:] = far_out
    far_lse_full[:, :, extent:] = far_lse
    return far, far_lse_full


class _FarFlashMerge(torch.autograd.Function):
    """Joint softmax of a FlexAttention near band and a causal flash far block, sinks included."""

    @staticmethod
    def forward(
        ctx,
        near: torch.Tensor,
        near_lse: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sinks: torch.Tensor,
        scale: float,
        extent: int,
    ) -> torch.Tensor:
        extent = int(extent)
        scale = float(scale)
        batch, heads, length, _head_dim = query.shape
        q_slice, k_slice = far_query_slice(length, extent)
        q_far = query[:, :, q_slice].transpose(1, 2).contiguous()
        k_far = key[:, :, k_slice].transpose(1, 2).contiguous()
        v_far = value[:, :, k_slice].transpose(1, 2).contiguous()
        with torch.no_grad():
            out_far, lse_far = _flash_forward(q_far, k_far, v_far, scale)
            if out_far.shape != q_far.shape:
                raise ValueError(
                    f"flash far output shape {tuple(out_far.shape)} is not the query shape {tuple(q_far.shape)}."
                )
            lse_bhs = _as_bhs(lse_far, batch, heads, q_far.shape[1])
            far_out = out_far.transpose(1, 2).contiguous()
            out, lse_tot = merge_with_sink(near, near_lse, *_full_far(near, near_lse, far_out, lse_bhs, extent), sinks)
        ctx.save_for_backward(
            q_far,
            k_far,
            v_far,
            near,
            near_lse,
            far_out,
            lse_bhs,
            sinks,
            out[:, q_slice].contiguous(),
            _lse_like(lse_tot[:, :, q_slice], lse_far),
        )
        ctx.scale = scale
        ctx.extent = extent
        ctx.length = length
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q_far, k_far, v_far, near, near_lse, far_out, lse_bhs, sinks, out_far, lse_far = ctx.saved_tensors
        need_near, need_lse, need_q, need_k, need_v, need_sinks, _scale, _extent = ctx.needs_input_grad
        near_in = near.detach().requires_grad_(need_near)
        lse_in = near_lse.detach().requires_grad_(need_lse)
        sinks_in = sinks.detach().requires_grad_(need_sinks)
        far, far_lse = _full_far(near, near_lse, far_out, lse_bhs, ctx.extent)
        watched = [
            tensor for tensor, needed in ((near_in, need_near), (lse_in, need_lse), (sinks_in, need_sinks)) if needed
        ]
        grads: tuple = ()
        if watched:
            with torch.enable_grad():
                out, _lse_tot = merge_with_sink(near_in, lse_in, far, far_lse, sinks_in)
                grads = torch.autograd.grad(out, watched, grad_out, allow_unused=False)
        grad_iter = iter(grads)
        grad_near = next(grad_iter) if need_near else None
        grad_lse = next(grad_iter) if need_lse else None
        grad_sinks = next(grad_iter) if need_sinks else None
        grad_q = grad_k = grad_v = None
        if need_q or need_k or need_v:
            q_slice, k_slice = far_query_slice(ctx.length, ctx.extent)
            dq, dk, dv = _flash_backward(
                grad_out[:, q_slice].contiguous(),
                q_far,
                k_far,
                v_far,
                out_far,
                lse_far,
                ctx.scale,
            )
            if need_q:
                grad_q = torch.zeros(
                    near.shape[0], ctx.length, q_far.shape[2], q_far.shape[3], dtype=dq.dtype, device=dq.device
                )
                # query is [batch, heads, seq, dim]; flash returns [batch, seq_far, heads, dim].
                grad_q[:, q_slice] = dq
                grad_q = grad_q.transpose(1, 2).contiguous()
            if need_k:
                grad_k = torch.zeros(
                    near.shape[0], ctx.length, k_far.shape[2], k_far.shape[3], dtype=dk.dtype, device=dk.device
                )
                grad_k[:, k_slice] = dk
                grad_k = grad_k.transpose(1, 2).contiguous()
            if need_v:
                grad_v = torch.zeros(
                    near.shape[0], ctx.length, v_far.shape[2], v_far.shape[3], dtype=dv.dtype, device=dv.device
                )
                grad_v[:, k_slice] = dv
                grad_v = grad_v.transpose(1, 2).contiguous()
        return grad_near, grad_lse, grad_q, grad_k, grad_v, grad_sinks, None, None


def merge_far_flash(
    near: torch.Tensor,
    near_lse: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    extent: int,
) -> torch.Tensor | None:
    """The merged ``[batch, seq, heads, dim]`` output, or None when no flash build takes the call.

    ``query`` / ``key`` / ``value`` are ``[batch, heads, seq, dim]`` over the real tokens. ``near`` and ``near_lse``
    are that same length. A build whose forward does not match leaves the caller on the FlexAttention far call."""
    if _ops() is None:
        return None
    try:
        return _FarFlashMerge.apply(near, near_lse, query, key, value, sinks, float(scale), int(extent))
    except _FlashCallError as error:
        _reject_ops(str(error))
        return None


def warm_far_flash(
    *,
    heads: int,
    kv_heads: int,
    head_dim: int,
    extent: int,
    seq: int,
    scale: float,
    dtype: torch.dtype,
    device: torch.device,
    records_grad: bool,
) -> None:
    """Load the far flash kernel for one attention signature. Rank-local; a no-op off CUDA or without the build."""
    if device.type != "cuda" or _ops() is None:
        return
    if not dense_far_geometry(
        sliding_window=None,
        attention_mask=None,
        one_document=True,
        head_dim=head_dim,
        q_heads=heads,
        kv_heads=kv_heads,
        dtype=dtype,
        cuda=True,
    ):
        return

    def zeros(*shape) -> torch.Tensor:
        return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

    query, key, value = (
        zeros(1, heads, seq, head_dim),
        zeros(1, kv_heads, seq, head_dim),
        zeros(1, kv_heads, seq, head_dim),
    )
    near = zeros(1, heads, seq, head_dim)
    near_lse = torch.zeros(1, heads, seq, device=device, dtype=torch.float32, requires_grad=records_grad)
    sinks = zeros(1, heads, seq, 1)
    out = merge_far_flash(near, near_lse, query, key, value, sinks, scale, extent)
    if out is not None and records_grad:
        out.sum().backward()
