"""Fused Triton Mamba-2 SSD chunk scan backed by ``fla.ops.chunk_simple_gla``. Runs bf16/fp16 CUDA scans on tensor
cores with fp32 state accumulation and native ``cu_seqlens`` document isolation, and pre-warms both dense and varlen
kernels at model load so no rank autotunes mid-run."""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
import triton
from fla.ops.simple_gla import chunk_simple_gla

from halo.hardware import is_hopper_gpu

logger = logging.getLogger(__name__)

_HALF_DTYPES = (torch.bfloat16, torch.float16)
# Triton >= 3.4.0 and < 3.7.1 miscompiles FLA's gated chunk_bwd_dqkwg kernel on Hopper (SM90).
_HOPPER_BUG_MIN = (3, 4, 0)
_HOPPER_BUG_MAX = (3, 7, 1)
_WARM_TOKENS = 128


def _triton_version() -> tuple[int, int, int]:
    parts = triton.__version__.split("+")[0].split(".")
    return tuple(int(part) for part in parts[:3])


def supports_fla_mamba_scan() -> bool:
    """Whether this CUDA stack runs FLA's gated ``chunk_simple_gla`` forward and backward accurately."""
    if not torch.cuda.is_available():
        return False
    return not (is_hopper_gpu() and _HOPPER_BUG_MIN <= _triton_version() < _HOPPER_BUG_MAX)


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
    """Mamba-2 SSD chunk scan via ``fla.ops.chunk_simple_gla`` with ``state_v_first=True``.

    Returns ``(output_fp32, final_state_or_none)`` matching ``_grouped_chunk_scan``'s shapes and dtype contract.
    """
    batch, length, heads, head_dim = hidden_states.shape
    groups = B.shape[2]
    heads_per_group = heads // groups
    scan_dtype = hidden_states.dtype

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    x_f = hidden_states.float()
    v = (x_f * dt[..., None]).to(scan_dtype)
    g = A.float() * dt
    k = B.repeat_interleave(heads_per_group, dim=2).to(scan_dtype) if heads_per_group > 1 else B.to(scan_dtype)
    q = C.repeat_interleave(heads_per_group, dim=2).to(scan_dtype) if heads_per_group > 1 else C.to(scan_dtype)
    init = (
        None
        if initial_states is None
        else initial_states.to(dtype=torch.float32, device=hidden_states.device).contiguous()
    )

    if cu_seqlens is not None and batch > 1:
        q = q.reshape(1, batch * length, heads, -1)
        k = k.reshape(1, batch * length, heads, -1)
        v = v.reshape(1, batch * length, heads, head_dim)
        g = g.reshape(1, batch * length, heads)

    out, final_state = chunk_simple_gla(
        q=q,
        k=k,
        v=v,
        g=g,
        scale=1.0,
        initial_state=init,
        output_final_state=return_final_states,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    if cu_seqlens is not None and batch > 1:
        out = out.reshape(batch, length, heads, head_dim)
    output = out.float() + D[..., None].float() * x_f
    return output, final_state


def _mamba_mixer_signatures(model: torch.nn.Module) -> set[tuple[int, int, int, torch.device]]:
    signatures: set[tuple[int, int, int, torch.device]] = set()
    for module in model.modules():
        if not hasattr(module, "A_log"):
            continue
        heads = getattr(module, "num_heads", None)
        head_dim = getattr(module, "head_dim", None)
        state_size = getattr(module, "ssm_state_size", None)
        if not (isinstance(heads, int) and isinstance(head_dim, int) and isinstance(state_size, int)):
            continue
        param = next(module.parameters(), None)
        if param is not None and param.device.type == "cuda":
            signatures.add((heads, head_dim, state_size, param.device))
    return signatures


def warm_mamba_scan_kernels(model: torch.nn.Module, *, dtype: torch.dtype) -> None:
    """Compile and autotune FLA's dense and varlen Mamba-2 scan kernels for each mixer signature on CUDA. Rank-local;
    the caller fences it across ranks."""
    if dtype not in _HALF_DTYPES or not supports_fla_mamba_scan():
        return
    signatures = _mamba_mixer_signatures(model)
    if not signatures:
        return
    for heads, head_dim, state_size, device in sorted(signatures, key=str):
        cu_cpu = torch.tensor([0, _WARM_TOKENS // 2, _WARM_TOKENS], dtype=torch.int64)
        cu_dev = cu_cpu.to(device=device)
        for cu_seqlens, cu_seqlens_cpu in ((None, None), (cu_dev, cu_cpu)):
            q = torch.zeros(1, _WARM_TOKENS, heads, state_size, device=device, dtype=dtype, requires_grad=True)
            k = torch.zeros_like(q, requires_grad=True)
            v = torch.zeros(1, _WARM_TOKENS, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
            g = torch.zeros(1, _WARM_TOKENS, heads, device=device, dtype=torch.float32, requires_grad=True)
            with torch.autocast(device.type, enabled=False):
                out, _ = chunk_simple_gla(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    scale=1.0,
                    output_final_state=False,
                    state_v_first=True,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
                out.sum().backward()
    logger.info(f"Warmed FLA Mamba-2 scan kernels (dense and varlen) for {len(signatures)} mixer signature(s)")
