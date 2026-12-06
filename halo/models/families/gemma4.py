"""Gemma 4's text rotary embedding on Halo's Triton kernel: the eager chain runs five kernels a tensor forward and
about ten backward over query heads 4,096 to 8,192 values wide per token, twice per decoder layer. The kernel returns
the chain's bits in one pass each way; CPU tensors, DTensors and the vision tower's split heads keep upstream's."""

import inspect

import torch
from torch import nn
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.rotary import rotary_embed, warm_rotary_kernels
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The function transformers ships, before apply_gemma4_patches replaces it.
UPSTREAM_APPLY_ROTARY_POS_EMB = modeling_gemma4.apply_rotary_pos_emb
# The head dtypes the load warms the kernel for: a bf16 run, whose masters may be fp32, and an fp32 one.
_KERNEL_DTYPES = (torch.bfloat16, torch.float32)


def _runs_kernels(*tensors: torch.Tensor) -> bool:
    """Plain CUDA tensors by exact type: a DTensor is a subclass, and this layer imports no ``torch.distributed``."""
    return all(type(t) is torch.Tensor and t.is_cuda for t in tensors)


def _fits_kernel_layout(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Contiguous ``[B, S, H, D]`` heads with one constant ``[S, D]`` table per row or per batch, as the text
    attention passes them; the vision tower's heads arrive split along ``D`` and are not contiguous."""
    return (
        not (cos.requires_grad or sin.requires_grad)
        and x.dim() == 4
        and x.is_contiguous()
        and x.shape[-1] % 2 == 0
        and cos.dim() == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1:] == (x.shape[1], x.shape[3])
        and cos.dtype == sin.dtype == x.dtype
        and x.dtype in _KERNEL_DTYPES
    )


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    if unsqueeze_dim != 2 or not (_runs_kernels(x, cos, sin) and _fits_kernel_layout(x, cos, sin)):
        return UPSTREAM_APPLY_ROTARY_POS_EMB(x, cos, sin, unsqueeze_dim)
    return rotary_embed(x, cos.contiguous(), sin.contiguous())


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Compile the rotary kernel of a CUDA Gemma 4 at each head width its text attention runs, in each dtype the
    replacement sends to it."""
    widths = {m.head_dim for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextAttention)}
    parameter = next(model.parameters(), None)
    if parameter is None or parameter.device.type != "cuda":
        return
    for dtype in _KERNEL_DTYPES:
        for width in widths:
            warm_rotary_kernels(parameter.device, dtype, width)


def apply_gemma4_patches() -> None:
    """Idempotent."""
    if modeling_gemma4.apply_rotary_pos_emb is not _apply_rotary_pos_emb:
        verify_upstream_parameters(
            UPSTREAM_APPLY_ROTARY_POS_EMB, ("x", "cos", "sin", "unsqueeze_dim"), "_apply_rotary_pos_emb"
        )
        attention_forward = inspect.unwrap(modeling_gemma4.Gemma4TextAttention.forward)
        if "apply_rotary_pos_emb" not in attention_forward.__code__.co_names:
            raise RuntimeError(
                "Gemma4TextAttention.forward no longer rotates through the module-level apply_rotary_pos_emb, so "
                "_apply_rotary_pos_emb cannot reach it: re-derive the replacement on this transformers release."
            )
        modeling_gemma4.apply_rotary_pos_emb = _apply_rotary_pos_emb
    register_kernel_warmup(warm_gemma4_kernels)
