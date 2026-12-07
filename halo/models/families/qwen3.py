"""Dense Qwen3's attention with the q/k norms and the rotary embedding on one Triton kernel. With Liger on, a layer
launches its RMSNorm on the queries, on the keys, and its RoPE, forward, recompute and backward, and at short rows
the host time of those launches bounds the step. The kernel returns Liger's bits in one autograd node; a call Liger
does not serve all three of and tensors the kernel does not take keep the upstream sequence."""

import torch
from liger_kernel.transformers.rms_norm import LigerRMSNorm
from liger_kernel.transformers.rope import liger_rotary_pos_emb
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3 import modeling_qwen3

from halo.kernels.rms_norm_rotary import rms_norm_rotary, warm_rms_norm_rotary_kernels
from halo.models.attention.layout import attention_call
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forward transformers ships, before apply_qwen3_patches replaces it.
UPSTREAM_ATTENTION_FORWARD = modeling_qwen3.Qwen3Attention.forward
# Liger's block RMSNorm, whose row sums the kernel reproduces, serves rows up to this width.
_MAX_HEAD_DIM = 256
# The kernel saves two launches a layer and spends more device time per element than Liger's three: on an H200 it is
# the faster path under about 2**25 query elements (8,192 positions of Qwen3-4B's 32 heads of 128).
_KERNEL_BELOW_QUERY_ELEMENTS = 2**25


def _is_liger_llama_norm(norm: nn.Module) -> bool:
    """Liger's forward as a class attribute, a bound method or a partial, in the mode the kernel computes."""
    forward = norm.forward
    return (
        getattr(forward, "__func__", getattr(forward, "func", None)) is LigerRMSNorm.forward
        and norm.casting_mode == "llama"
        and norm.offset == 0.0
        and not norm.row_mode
        and norm.weight is not None
    )


def _liger_serves_norms_and_rotary(attn: nn.Module) -> bool:
    return (
        modeling_qwen3.apply_rotary_pos_emb is liger_rotary_pos_emb
        and _is_liger_llama_norm(attn.q_norm)
        and _is_liger_llama_norm(attn.k_norm)
    )


def _runs_kernel(query: torch.Tensor, key: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *weights) -> bool:
    """Plain bf16 CUDA tensors by exact type (a DTensor is a subclass): ``[B, S, H, D]`` heads under the size where
    Liger's launches are faster, and constant ``[B or 1, S, D]`` tables."""
    tensors = (query, key, cos, sin, *weights)
    return (
        all(type(t) in (torch.Tensor, nn.Parameter) and t.is_cuda and t.dtype == torch.bfloat16 for t in tensors)
        and not (cos.requires_grad or sin.requires_grad)
        and query.dim() == 4
        and query.shape[-1] % 2 == 0
        and query.shape[-1] <= _MAX_HEAD_DIM
        and query.numel() < _KERNEL_BELOW_QUERY_ELEMENTS
        and cos.dim() == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, query.shape[0])
        and cos.shape[1:] == (query.shape[1], query.shape[3])
    )


def _attention_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    """Upstream's forward, with the norms and the rotary in one kernel where it takes the tensors. Upstream keeps a
    call under the deprecated ``past_key_values``, which only its own wrapper renames."""
    if "past_key_values" in kwargs or not _liger_serves_norms_and_rotary(self):
        return UPSTREAM_ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, cache, **kwargs)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_proj(hidden_states).view(hidden_shape)
    key_states = self.k_proj(hidden_states).view(hidden_shape)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q_norm, k_norm = self.q_norm, self.k_norm
    if _runs_kernel(query_states, key_states, cos, sin, q_norm.weight, k_norm.weight):
        query_states, key_states = rms_norm_rotary(
            query_states, q_norm.weight, q_norm.variance_epsilon,
            key_states, k_norm.weight, k_norm.variance_epsilon, cos.contiguous(), sin.contiguous(),
        )  # fmt: skip
        query_states, key_states = query_states.transpose(1, 2), key_states.transpose(1, 2)
    else:
        query_states, key_states = modeling_qwen3.apply_rotary_pos_emb(
            q_norm(query_states).transpose(1, 2), k_norm(key_states).transpose(1, 2), cos, sin
        )
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_qwen3.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), attn_weights


def _kernel_head_layouts(model: nn.Module) -> set[tuple[int, int, int]]:
    """``(head width, query heads, key heads)`` of each patched attention as this rank runs it: a TP shard projects
    its share of the heads, which the kernel compiles for, so the TP plan is applied before this reads them."""
    calls = {attention_call(module) for module in model.modules() if type(module).forward is _attention_forward}
    return {
        (call.head_dim, call.heads, call.kv_heads)
        for call in calls
        if call is not None and call.head_dim % 2 == 0 and call.head_dim <= _MAX_HEAD_DIM
    }


def warm_qwen3_kernels(model: nn.Module) -> None:
    """Compile the q/k kernel of a CUDA dense Qwen3 at each head width and head counts its attentions run."""
    layouts = _kernel_head_layouts(model)
    device = next(model.parameters()).device if layouts else None
    if device is None or device.type != "cuda":
        return
    for width, q_heads, k_heads in layouts:
        warm_rms_norm_rotary_kernels(device, width, q_heads, k_heads)


def apply_qwen3_patches() -> None:
    """Idempotent."""
    attention = modeling_qwen3.Qwen3Attention
    if attention.forward is not _attention_forward:
        verify_upstream_parameters(
            UPSTREAM_ATTENTION_FORWARD,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attention, _attention_forward)
    register_kernel_warmup(warm_qwen3_kernels)
