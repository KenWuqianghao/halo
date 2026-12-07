"""Gemma 4 on Halo's Triton kernels, each returning upstream's bits: the text rotary embedding in one pass each way
where the eager chain runs five kernels forward and about ten backward, and the router's per-expert scale indexed with a
backward that skips the stock index backward's serial duplicate count. CPU tensors, DTensors and the vision tower's
split heads keep upstream's code."""

import inspect

import torch
from torch import nn
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.expert_scale import scale_at_experts, warm_expert_scale_kernels
from halo.kernels.rotary import rotary_embed, warm_rotary_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The function transformers ships, before apply_gemma4_patches replaces it.
UPSTREAM_APPLY_ROTARY_POS_EMB = modeling_gemma4.apply_rotary_pos_emb
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward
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


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``Gemma4TextRouter.forward`` with the per-expert scale indexed by ``scale_at_experts``."""
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * scale_at_experts(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


def warm_gemma4_kernels(model: nn.Module) -> None:
    """Compile the rotary kernel of a CUDA Gemma 4 at each head width its text attention runs, in each dtype the
    replacement sends to it, and the per-expert scale indexing at each router's expert count and top-k."""
    widths = {m.head_dim for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextAttention)}
    routings = {
        (m.config.num_experts, m.config.top_k_experts)
        for m in model.modules()
        if isinstance(m, modeling_gemma4.Gemma4TextRouter)
    }
    parameter = next(model.parameters(), None)
    if parameter is None or parameter.device.type != "cuda":
        return
    for dtype in _KERNEL_DTYPES:
        for width in widths:
            warm_rotary_kernels(parameter.device, dtype, width)
    for num_experts, top_k in routings:
        warm_expert_scale_kernels(num_experts, top_k, parameter.device)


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
    if modeling_gemma4.Gemma4TextRouter.forward is not _router_forward:
        verify_upstream_parameters(UPSTREAM_ROUTER_FORWARD, ("self", "hidden_states"), "_router_forward")
        patch_layer_forward(modeling_gemma4.Gemma4TextRouter, _router_forward)
    register_kernel_warmup(warm_gemma4_kernels)
