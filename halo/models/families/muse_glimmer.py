"""Muse Glimmer's RMS norms, SwiGLU and rotary embedding on Halo's Triton kernels: each upstream norm runs about eight
eager fp32 kernels per call, four centered norms and two head norms per decoder layer, forward, recompute and backward,
the MLP's ``act(gate) * up`` two more, and the rotary chain five per tensor on a strided view. The kernels compute the
same function in one pass each way, the decoder layer's post-attention norm, residual add and pre-MLP norm in one and
an attention's head norm, query scale and rotary in one; CPU tensors and DTensors keep the upstream forwards."""

import inspect

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.rms_norm import (
    rms_norm,
    rms_norm_add_rms_norm,
    warm_rms_norm_add_rms_norm_kernels,
    warm_rms_norm_kernels,
)
from halo.kernels.rotary import (
    head_norm_rotary_embed,
    rotary_embed,
    warm_head_norm_rotary_kernels,
    warm_rotary_kernels,
)
from halo.models.attention.layout import TP_OUTPUT_SHARD_SIZE_ATTR
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_APPLY_ROTARY_POS_EMB = modeling_muse_glimmer.apply_rotary_pos_emb
UPSTREAM_ATTENTION_FORWARD = modeling_muse_glimmer.MuseGlimmerTextAttention.forward
_ROTARY_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Rows the GLU warm-up runs; the kernel binary is keyed on the width alone.
_GLU_WARM_ROWS = 8


def _runs_kernels(*tensors: torch.Tensor) -> bool:
    """Plain CUDA tensors by exact type: a DTensor is a subclass, and this layer imports no ``torch.distributed``."""
    return all(type(t) in (torch.Tensor, nn.Parameter) and t.is_cuda for t in tensors)


def _rows_first(x: torch.Tensor) -> bool:
    """The attention's head norm gets ``[B, H, S, D]`` views of a ``[B, S, H, D]`` buffer."""
    return x.dim() == 4 and not x.is_contiguous() and x.transpose(1, 2).is_contiguous()


def _norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, one_plus: bool = False) -> torch.Tensor:
    """In ``x``'s layout, as upstream's elementwise ops keep it, so the flash call that follows copies nothing."""
    if _rows_first(x):
        return rms_norm(x.transpose(1, 2), weight, eps, one_plus=one_plus).transpose(1, 2)
    return rms_norm(x, weight, eps, one_plus=one_plus)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not _runs_kernels(hidden_states, *((self.weight,) if self.with_scale else ())):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    return _norm(hidden_states, self.weight.float() if self.with_scale else None, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _runs_kernels(x, self.weight):
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    # The kernel forms upstream's fp32 ``1 + w``, which costs the host two launches a call here.
    return _norm(x, self.weight, self.eps, one_plus=True)


def _glu_combine(mlp: nn.Module) -> GluCombine | None:
    """Latched per module at first use, as the activation probe runs on the host."""
    if not hasattr(mlp, "_halo_glu_combine"):
        mlp._halo_glu_combine = resolve_fused_glu_mul(mlp.act_fn)
    return mlp._halo_glu_combine


def _mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    combine = _glu_combine(self)
    if combine is None or not _runs_kernels(x):
        return UPSTREAM_MLP_FORWARD(self, x)
    return self.down_proj(combine(self.gate_proj(x), self.up_proj(x)))


def _rotates_in_kernel(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """A ``[B, H, S, D]`` view of ``[B, S, H, D]`` heads with one constant ``[S, D]`` table per row or per batch."""
    return (
        _runs_kernels(x, cos, sin)
        and not (cos.requires_grad or sin.requires_grad)
        and _rows_first(x)
        and x.shape[-1] % 2 == 0
        and cos.dim() == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1:] == x.shape[2:]
        and cos.dtype == sin.dtype == x.dtype
        and x.dtype in _ROTARY_DTYPES
    )


def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """In the heads' layout, as upstream's elementwise ops keep it."""
    if unsqueeze_dim != 1 or not (_rotates_in_kernel(q, cos, sin) and _rotates_in_kernel(k, cos, sin)):
        return UPSTREAM_APPLY_ROTARY_POS_EMB(q, k, cos, sin, unsqueeze_dim)
    cos, sin = cos.contiguous(), sin.contiguous()
    return tuple(rotary_embed(x.transpose(1, 2), cos, sin).transpose(1, 2) for x in (q, k))


def _projects_plain(projection: nn.Linear) -> bool:
    """A plain CUDA weight, or a TP shard whose local forward returns this rank's heads as a plain tensor on the
    input's device."""
    return _runs_kernels(projection.weight) or hasattr(projection, TP_OUTPUT_SHARD_SIZE_ATTR)


def _runs_head_kernel(module: nn.Module, hidden_states: torch.Tensor, position_embeddings, kwargs: dict) -> bool:
    """The weightless head norm on plain CUDA projections of the model dtype, with the constant ``[B or 1, S, D]``
    tables :func:`_rotates_in_kernel` takes; a ``past_key_values`` caller keeps upstream's renaming of it."""
    norm, weight = module.qk_norm, module.q_proj.weight
    if norm.with_scale or "past_key_values" in kwargs or hidden_states.dim() != 3 or module.head_dim % 2:
        return False
    if not (_runs_kernels(hidden_states) and _projects_plain(module.q_proj) and _projects_plain(module.k_proj)):
        return False
    if hidden_states.dtype not in _ROTARY_DTYPES:
        return False
    if hidden_states.dtype != weight.dtype or torch.is_autocast_enabled(hidden_states.device.type):
        return False
    if position_embeddings is None:
        return True
    cos, sin = position_embeddings
    return (
        _runs_kernels(cos, sin)
        and not (cos.requires_grad or sin.requires_grad)
        and cos.dim() == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, hidden_states.shape[0])
        and cos.shape[1:] == (hidden_states.shape[1], module.head_dim)
        and cos.dtype == sin.dtype == hidden_states.dtype
    )


def _attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
    """Upstream's attention with each of the query and key heads' norm, scale and rotary in one kernel, which costs the
    host one launch where the chain costs it three for the queries and two for the keys."""
    if not _runs_head_kernel(self, hidden_states, position_embeddings, kwargs):
        # The cache by keyword only where the caller gave one, as upstream renames a past_key_values beside it.
        if cache is not None:
            kwargs["cache"] = cache
        return UPSTREAM_ATTENTION_FORWARD(self, hidden_states, position_embeddings, attention_mask, **kwargs)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    tables = (None, None) if position_embeddings is None else tuple(t.contiguous() for t in position_embeddings)
    eps, scale = self.qk_norm.eps, self.qk_scale_factor
    query_states = head_norm_rotary_embed(self.q_proj(hidden_states).view(hidden_shape), eps, scale, *tables)
    key_states = head_norm_rotary_embed(self.k_proj(hidden_states).view(hidden_shape), eps, 1.0, *tables)
    query_states, key_states = query_states.transpose(1, 2), key_states.transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
    attention_interface = modeling_muse_glimmer.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, modeling_muse_glimmer.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(self.gate_proj(hidden_states))
    return self.o_proj(attn_output), attn_weights


def _decoder_layer_forward(
    self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
):
    """Upstream's layer with the post-attention norm, the residual add and the pre-MLP norm in one kernel."""
    residual = hidden_states
    hidden_states, _ = self.self_attn(
        hidden_states=self.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        **kwargs,
    )
    post, pre = self.post_attention_layernorm, self.pre_feedforward_layernorm
    if _runs_kernels(hidden_states, residual, post.weight, pre.weight):
        residual, hidden_states = rms_norm_add_rms_norm(
            hidden_states, residual, post.weight, post.eps, pre.weight, pre.eps, one_plus=True
        )
    else:
        residual = residual + post(hidden_states)
        hidden_states = pre(residual)
    return residual + self.post_feedforward_layernorm(self.mlp(hidden_states))


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile the kernels of a CUDA Muse Glimmer: the hidden-size norms with their weight (the final norm's in fp32,
    a centered norm's ``1 + w`` in its own dtype) and without (the embedding norm), the weightless head norm, the
    residual junction, the rotary embedding, alone and behind the head norm, and the MLP's GLU, at fp32 and at the
    load dtype, as the trainer may upcast later."""
    text_config = getattr(model.config, "text_config", model.config)
    if getattr(text_config, "model_type", None) != "muse_glimmer_text":
        return
    parameter = next(model.parameters())
    if parameter.device.type != "cuda":
        return
    hidden_size = text_config.hidden_size
    dtypes = {torch.float32, parameter.dtype}
    layouts = [(hidden_size, torch.float32, False), (hidden_size, None, False), (text_config.head_dim, None, False)]
    layouts += [(hidden_size, weight_dtype, True) for weight_dtype in dtypes]
    combines = {
        _glu_combine(module)
        for module in model.modules()
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP)
    }
    for dtype in dtypes:
        warm_rms_norm_kernels(parameter.device, dtype, layouts)
        for weight_dtype in dtypes:
            warm_rms_norm_add_rms_norm_kernels(parameter.device, dtype, hidden_size, weight_dtype, one_plus=True)
        warm_rotary_kernels(parameter.device, dtype, text_config.head_dim)
        warm_head_norm_rotary_kernels(parameter.device, dtype, text_config.head_dim)
        for combine in combines - {None}:
            gate, up = (
                torch.zeros(
                    _GLU_WARM_ROWS, text_config.intermediate_size, device=parameter.device, dtype=dtype
                ).requires_grad_()
                for _ in range(2)
            )
            torch.autograd.grad(combine(gate, up).sum(), (gate, up))


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    norm, centered = modeling_muse_glimmer.MuseGlimmerRMSNorm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    mlp, layer = modeling_muse_glimmer.MuseGlimmerTextMLP, modeling_muse_glimmer.MuseGlimmerTextDecoderLayer
    attention = modeling_muse_glimmer.MuseGlimmerTextAttention
    if modeling_muse_glimmer.apply_rotary_pos_emb is not _apply_rotary_pos_emb:
        verify_upstream_parameters(
            UPSTREAM_APPLY_ROTARY_POS_EMB, ("q", "k", "cos", "sin", "unsqueeze_dim"), "_apply_rotary_pos_emb"
        )
        if "apply_rotary_pos_emb" not in inspect.unwrap(UPSTREAM_ATTENTION_FORWARD).__code__.co_names:
            raise RuntimeError(
                "MuseGlimmerTextAttention.forward no longer rotates through the module-level apply_rotary_pos_emb, "
                "so _apply_rotary_pos_emb cannot reach it: re-derive the replacement on this transformers release."
            )
        modeling_muse_glimmer.apply_rotary_pos_emb = _apply_rotary_pos_emb
    if centered.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(norm.forward, ("self", "hidden_states"), "_rms_norm_forward")
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
        verify_upstream_parameters(
            layer.forward,
            ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
            "_decoder_layer_forward",
        )
        patch_layer_forward(norm, _rms_norm_forward)
        patch_layer_forward(centered, _centered_rms_norm_forward)
        patch_layer_forward(mlp, _mlp_forward)
        patch_layer_forward(layer, _decoder_layer_forward)
    if attention.forward is not _attention_forward:
        verify_upstream_parameters(
            inspect.unwrap(UPSTREAM_ATTENTION_FORWARD),
            ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"),
            "_attention_forward",
        )
        patch_layer_forward(attention, _attention_forward)
    register_kernel_warmup(warm_muse_glimmer_kernels)
