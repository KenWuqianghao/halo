"""Muse Glimmer's RMS norms and SwiGLU on Halo's Triton kernels: each upstream norm runs about eight eager fp32 kernels
per call, four centered norms and two head norms per decoder layer, forward, recompute and backward, and the MLP's
``act(gate) * up`` two more. The kernels compute the same function in one pass each way, the decoder layer's
post-attention norm, residual add and pre-MLP norm in one; CPU and sharded tensors keep the upstream forwards."""

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.rms_norm import (
    rms_norm,
    rms_norm_add_rms_norm,
    warm_rms_norm_add_rms_norm_kernels,
    warm_rms_norm_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_muse_glimmer.MuseGlimmerTextDecoderLayer.forward
# Rows the GLU warm-up runs; the kernel binary is keyed on the width alone.
_GLU_WARM_ROWS = 8


def _runs_kernels(x: torch.Tensor) -> bool:
    """A Triton kernel takes a plain CUDA tensor; a CPU or sharded one keeps the upstream forward."""
    return x.is_cuda and not isinstance(x, DTensor)


def _rows_first(x: torch.Tensor) -> bool:
    """The attention's head norm gets ``[B, H, S, D]`` views of a ``[B, S, H, D]`` buffer."""
    return x.dim() == 4 and not x.is_contiguous() and x.transpose(1, 2).is_contiguous()


def _norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """In ``x``'s layout, as upstream's elementwise ops keep it, so the flash call that follows copies nothing."""
    if _rows_first(x):
        return rms_norm(x.transpose(1, 2), weight, eps).transpose(1, 2)
    return rms_norm(x, weight, eps)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not _runs_kernels(hidden_states):
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    return _norm(hidden_states, self.weight.float() if self.with_scale else None, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not _runs_kernels(x):
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    return _norm(x, 1.0 + self.weight.float(), self.eps)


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


def _decoder_layer_forward(
    self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, cache=None, **kwargs
):
    """Upstream's layer with the post-attention norm, the residual add and the pre-MLP norm in one kernel."""
    if not _runs_kernels(hidden_states):
        return UPSTREAM_DECODER_LAYER_FORWARD(
            self, hidden_states, position_embeddings, attention_mask, position_ids, cache, **kwargs
        )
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
    residual, hidden_states = rms_norm_add_rms_norm(
        hidden_states, residual, 1.0 + post.weight.float(), post.eps, 1.0 + pre.weight.float(), pre.eps
    )
    return residual + self.post_feedforward_layernorm(self.mlp(hidden_states))


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile the kernels of a CUDA Muse Glimmer: the hidden-size norms with their fp32 weight and without (the
    embedding norm), the weightless head norm, the residual junction and the MLP's GLU, at fp32 and at the load dtype,
    as the trainer may upcast later."""
    text_config = getattr(model.config, "text_config", model.config)
    if getattr(text_config, "model_type", None) != "muse_glimmer_text":
        return
    parameter = next(model.parameters())
    if parameter.device.type != "cuda":
        return
    layouts = ((text_config.hidden_size, torch.float32), (text_config.hidden_size, None), (text_config.head_dim, None))
    combines = {
        _glu_combine(module)
        for module in model.modules()
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextMLP)
    }
    for dtype in {torch.float32, parameter.dtype}:
        warm_rms_norm_kernels(parameter.device, dtype, layouts)
        warm_rms_norm_add_rms_norm_kernels(parameter.device, dtype, text_config.hidden_size)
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
    register_kernel_warmup(warm_muse_glimmer_kernels)
