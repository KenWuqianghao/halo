"""Hopper backward for the per-token gated delta rule. Triton 3.4.0 to 3.7.0 miscompiles FLA's fused
kernel on SM90 (fla #640). Use separate score and state kernels at the Qwen dimensions and the torch reference
for the remaining calls refused by FLA. TileLang retains its higher dispatch priority."""

import torch
import triton
import triton.language as tl
from fla.backends import BaseBackend, register
from fla.ops.common import chunk_o as fla_chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend
from fla.ops.utils import prepare_chunk_indices

# Chunks per slice: bounds the fp32 transients (per value head, two [K, V] states and four [BT, K|V] tiles a chunk).
_CHUNKS_PER_SLICE = 64


def uses_torch_gated_backward() -> bool:
    """Whether fla refuses its Triton kernel for a gated ``chunk_bwd_dqkwg`` in this process, read off the flags its own
    check reads: fla evaluates them once at import, on device 0."""
    return fla_chunk_o.IS_NVIDIA_HOPPER and fla_chunk_o.TRITON_ABOVE_3_4_0 and not fla_chunk_o.TRITON_ABOVE_3_7_1


def _chunk_layout(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(token index into the flattened ``[B * T]`` rows, validity), each ``[chunks, BT]``, chunks in fla's state
    order: row-major over (batch, chunk), or ``chunk_indices`` order over the ``cu_seqlens`` segments."""
    offsets = torch.arange(chunk_size, device=device)
    if cu_seqlens is None:
        starts = torch.arange(0, length, chunk_size, device=device)
        rows = torch.arange(batch, device=device)[:, None] * length + starts[None, :]
        ends = (rows - starts[None, :] + length).flatten()
        starts = rows.flatten()
    else:
        if chunk_indices is None:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            counts = (lengths + chunk_size - 1) // chunk_size
            segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
            first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
            chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
        segment, chunk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
        starts = cu_seqlens[segment].long() + chunk * chunk_size
        ends = cu_seqlens[segment + 1].long()
    index = starts[:, None] + offsets[None, :]
    valid = index < ends[:, None]
    return index.clamp(max=batch * length - 1), valid


def chunk_bwd_dqkwg_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """fla's gated ``chunk_bwd_kernel_dqkwg`` in torch: returns ``(dq, dk, dw, dg)`` as fla's ``chunk_bwd_dqkwg`` does,
    with the kernel's casts (``h`` to the input dtype in its matmuls, the intra-chunk score gradient to ``k``'s dtype)
    and fp32 accumulation (the input's precision when wider), with autocast off as in the kernel. Raises without ``g``
    or with ``g_gamma``, which the verifier leaves to fla."""
    if g is None or g_gamma is not None:
        raise ValueError("chunk_bwd_dqkwg_torch implements the per-token gate only: g set, g_gamma None")
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    group = value_heads // heads
    scale = key_dim**-0.5 if scale is None else scale
    index, valid = _chunk_layout(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
    states = h.reshape(-1, value_heads, *h.shape[-2:])
    state_grads = dh.reshape(-1, value_heads, *dh.shape[-2:])

    dq = q.new_zeros(batch * length, value_heads, key_dim)
    dk = k.new_zeros(batch * length, value_heads, key_dim)
    dw = None if w is None else w.new_zeros(batch * length, value_heads, key_dim)
    dg = torch.zeros(batch * length, value_heads, dtype=torch.promote_types(g.dtype, torch.float32), device=g.device)
    flat = {
        "q": q.reshape(batch * length, heads, key_dim),
        "k": k.reshape(batch * length, heads, key_dim),
        "v": v.reshape(batch * length, value_heads, -1),
        "do": do.reshape(batch * length, value_heads, -1),
        "g": g.reshape(batch * length, value_heads),
    }
    if dv is not None:
        flat["dv"] = dv.reshape(batch * length, value_heads, -1)

    # fla's backward restores the forward's autocast, which would round every matmul below to its dtype.
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, index.shape[0], _CHUNKS_PER_SLICE):
            rows, mask = index[start : start + _CHUNKS_PER_SLICE], valid[start : start + _CHUNKS_PER_SLICE]
            result = _chunk_bwd_slice(
                flat,
                states[start : start + _CHUNKS_PER_SLICE],
                state_grads[start : start + _CHUNKS_PER_SLICE],
                rows,
                mask,
                group,
                scale,
                state_v_first,
                torch.promote_types(q.dtype, torch.float32),
            )
            targets = rows[mask]
            dq[targets] = result["dq"][mask].to(dq.dtype)
            dk[targets] = result["dk"][mask].to(dk.dtype)
            dg[targets] = result["dg"][mask]
            if dw is not None:
                dw[targets] = result["dw"][mask].to(dw.dtype)

        dq = dq.view(batch, length, value_heads, key_dim)
        dk = dk.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq = dq.view(batch, length, heads, group, key_dim).sum(3)
            dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    return dq, dk, None if dw is None else dw.view_as(w), dg.view_as(g)


def _chunk_bwd_slice(flat, states, state_grads, rows, mask, group, scale, state_v_first, compute) -> dict:
    """One slice of chunks, computed ``[chunks, HV, BT, ...]`` in ``compute`` (fp32 or wider) and returned
    ``[chunks, BT, HV, ...]``; rows past a chunk's end are zero."""

    def gather(name: str, repeat: int = 1, cast: torch.dtype | None = None) -> torch.Tensor:
        tiles = flat[name][rows]
        tiles = tiles.masked_fill(~mask.view(*mask.shape, *([1] * (tiles.dim() - 2))), 0)
        if cast is not None:
            tiles = tiles.to(cast)
        return tiles.repeat_interleave(repeat, dim=2).transpose(1, 2).to(compute)

    def transposed_state(state: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[chunks, HV, V, K]`` rounded to ``dtype``, as the kernel casts a state before each matmul."""
        return (state if state_v_first else state.transpose(-1, -2)).to(dtype).to(compute)

    q, k = gather("q", group), gather("k", group)
    v, do, g = gather("v"), gather("do"), gather("g")
    value_dtype, k_dtype = flat["v"].dtype, flat["k"].dtype
    last = (mask.sum(1) - 1).view(-1, 1, 1).expand(-1, g.shape[1], 1)
    g_last = g.gather(2, last)

    dg_last = (states.to(compute) * state_grads.to(compute)).sum((-2, -1)) * torch.exp2(g_last.squeeze(2))
    dq = do @ transposed_state(states, flat["do"].dtype) * torch.exp2(g)[..., None] * scale
    dk = v @ transposed_state(state_grads, value_dtype) * torch.exp2(g_last - g)[..., None]
    dg_last = dg_last + (dk * k).sum((-2, -1))

    causal = torch.ones(mask.shape[1], mask.shape[1], dtype=torch.bool, device=mask.device).tril()
    # Validity too: a padding row's zeroed gate against a strongly decayed one overflows exp2.
    scores_mask = causal & mask[:, None, :, None] & mask[:, None, None, :]
    scores = do @ v.transpose(-1, -2)
    scores = torch.where(scores_mask, scores * torch.exp2(g[..., :, None] - g[..., None, :]), 0) * scale
    scores = scores.to(k_dtype).to(compute)
    dq = dq + scores @ k
    dk = dk + scores.transpose(-1, -2) @ q

    dg = ((dq * q).sum(-1) - (dk * k).sum(-1)).scatter_add(2, last, dg_last[..., None])
    result = {"dq": dq.transpose(1, 2), "dk": dk.transpose(1, 2), "dg": dg.transpose(1, 2)}
    if "dv" in flat:
        dv = gather("dv", cast=value_dtype)
        result["dw"] = -(dv @ transposed_state(states, value_dtype)).transpose(1, 2)
    return result


@triton.jit
def _chunk_bounds(Cu, Indices, length, chunk, BT: tl.constexpr):
    if Cu is None:
        count = tl.cdiv(length, BT)
        batch = chunk // count
        return batch * length + (chunk % count) * BT, (batch + 1) * length
    else:
        segment = tl.load(Indices + 2 * chunk).to(tl.int64)
        local_chunk = tl.load(Indices + 2 * chunk + 1)
        return tl.load(Cu + segment).to(tl.int64) + local_chunk * BT, tl.load(Cu + segment + 1).to(tl.int64)


@triton.jit
def _gated_score_bwd(
    V, Do, G, Scores, Cu, Indices, length, scale, HV: tl.constexpr, D: tl.constexpr, BT: tl.constexpr
):
    chunk = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    start, end = _chunk_bounds(Cu, Indices, length, chunk, BT)
    t = tl.arange(0, BT)
    row = start + t
    valid = row < end
    offset = ((row * HV + head) * D)[:, None] + tl.arange(0, D)[None, :]
    grad = tl.load(Do + offset, valid[:, None], 0)
    value = tl.load(V + offset, valid[:, None], 0)
    gate = tl.load(G + row * HV + head, valid, 0)
    causal = (t[:, None] >= t[None, :]) & valid[:, None] & valid[None, :]
    decay = tl.exp2(tl.where(causal, gate[:, None] - gate[None, :], -float("inf")))
    score = tl.dot(grad, tl.trans(value)) * decay * scale
    tl.store(Scores + (chunk * HV + head) * BT * BT + t[:, None] * BT + t[None, :], score)


@triton.jit
def _gated_state_bwd(
    Q,
    K,
    V,
    Do,
    State,
    Dh,
    Dv,
    G,
    Scores,
    Dq,
    Dk,
    Dw,
    Dg,
    Cu,
    Indices,
    length,
    tokens,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    V_FIRST: tl.constexpr,
):
    chunk = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    tile = tl.program_id(2)
    start, end = _chunk_bounds(Cu, Indices, length, chunk, BT)
    t = tl.arange(0, BT)
    row = start + t
    valid = row < end
    last = tl.minimum(start + BT, end) - 1
    gate = tl.load(G + row * HV + head, valid, 0)
    last_gate = tl.load(G + last * HV + head)
    key_col = tile * BK + tl.arange(0, BK)
    val_col = tl.arange(0, D)
    state_offset = (chunk * HV + head) * D * D
    if V_FIRST:
        state_offset += val_col[:, None] * D + key_col[None, :]
    else:
        state_offset += val_col[:, None] + key_col[None, :] * D
    state = tl.load(State + state_offset)
    dh = tl.load(Dh + state_offset)
    v_offset = ((row * HV + head) * D)[:, None] + val_col[None, :]
    q_offset = ((row * H + head // (HV // H)) * D)[:, None] + key_col[None, :]
    q = tl.load(Q + q_offset, valid[:, None], 0)
    k = tl.load(K + q_offset, valid[:, None], 0)
    grad = tl.load(Do + v_offset, valid[:, None], 0)
    v = tl.load(V + v_offset, valid[:, None], 0)
    dq = tl.dot(grad, state.to(grad.dtype)) * (tl.exp2(gate) * scale)[:, None]
    dk = tl.dot(v, dh.to(v.dtype)) * tl.exp2(last_gate - gate)[:, None]
    # The terminal gate also differentiates the carry into the next chunk.
    terminal = tl.sum(tl.sum(state.to(tl.float32) * dh.to(tl.float32), 0), 0) * tl.exp2(last_gate)
    terminal += tl.sum(tl.sum(dk * k.to(tl.float32), 1), 0)
    score = tl.load(Scores + (chunk * HV + head) * BT * BT + t[:, None] * BT + t[None, :])
    dq += tl.dot(score, k)
    dk += tl.dot(tl.trans(score), q)
    dg = tl.sum(dq * q.to(tl.float32) - dk * k.to(tl.float32), 1) + tl.where(row == last, terminal, 0)
    out = ((row * HV + head) * D)[:, None] + key_col[None, :]
    tl.store(Dq + out, dq, valid[:, None])
    tl.store(Dk + out, dk, valid[:, None])
    tl.store(Dg + (tile.to(tl.int64) * tokens + row) * HV + head, dg, valid)
    if Dw is not None:
        dv = tl.load(Dv + v_offset, valid[:, None], 0).to(v.dtype)
        tl.store(Dw + out, -tl.dot(dv, state.to(v.dtype)), valid[:, None])


def _chunk_bwd_hopper(
    q,
    k,
    v,
    do,
    h,
    dh,
    w=None,
    g=None,
    g_gamma=None,
    dv=None,
    scale=None,
    state_v_first=False,
    cu_seqlens=None,
    chunk_size=64,
    chunk_indices=None,
):
    """Split the causal score gradient from the state contractions. Each key tile owns its contribution to dg."""
    batch, length, heads, width = q.shape
    value_heads = v.shape[2]
    if not (
        q.is_cuda
        and width == v.shape[-1] == 128
        and chunk_size == 64
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.dtype == k.dtype == v.dtype == do.dtype
        and g is not None
        and g.dtype == torch.float32
        and g_gamma is None
    ):
        return chunk_bwd_dqkwg_torch(
            q, k, v, do, h, dh, w, g, g_gamma, dv, scale, state_v_first, cu_seqlens, chunk_size, chunk_indices
        )
    if cu_seqlens is not None:
        cu_seqlens = cu_seqlens.contiguous()
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
        else:
            chunk_indices = chunk_indices.contiguous()
    chunks = batch * triton.cdiv(length, chunk_size) if cu_seqlens is None else len(chunk_indices)
    scale = width**-0.5 if scale is None else scale
    dq = q.new_empty(batch, length, value_heads, width)
    dk = torch.empty_like(dq)
    dw = w.new_empty(w.shape) if w is not None else None
    key_tile = 32
    partial = g.new_empty(width // key_tile, batch, length, value_heads)
    scores = q.new_empty(chunks, value_heads, chunk_size, chunk_size)
    do, v, g = do.contiguous(), v.contiguous(), g.contiguous()
    _gated_score_bwd[(chunks, value_heads)](
        v, do, g, scores, cu_seqlens, chunk_indices, length, scale, value_heads, width, chunk_size
    )
    _gated_state_bwd[(chunks, value_heads, width // key_tile)](
        q.contiguous(),
        k.contiguous(),
        v,
        do,
        h.contiguous(),
        dh.contiguous(),
        dv.contiguous() if dw is not None else None,
        g,
        scores,
        dq,
        dk,
        dw,
        partial,
        cu_seqlens,
        chunk_indices,
        length,
        batch * length,
        scale,
        heads,
        value_heads,
        width,
        chunk_size,
        key_tile,
        state_v_first,
    )
    if heads != value_heads:
        dq = dq.view(batch, length, heads, value_heads // heads, width).sum(3)
        dk = dk.view(batch, length, heads, value_heads // heads, width).sum(3)
    return dq, dk, dw, partial.sum(0)


class TorchGatedBackwardBackend(BaseBackend):
    """Halo backward for calls FLA refuses, after the TileLang backend in dispatch order."""

    backend_type = "halo_torch"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, **kwargs):
        """Accepts the gated calls fla refuses, by fla's flags (device 0); a call with ``g_gamma`` too stays fla's."""
        if g is None or g_gamma is not None:
            return False, "the Hopper backward covers the per-token gate only"
        if not uses_torch_gated_backward():
            return False, "fla runs its Triton kernel on this device and Triton release"
        return True, None

    chunk_bwd_dqkwg = staticmethod(_chunk_bwd_hopper)


def register_torch_gated_backward() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(TorchGatedBackwardBackend)
