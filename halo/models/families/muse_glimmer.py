"""Muse Glimmer's RMS norms on Halo's Triton kernel: each upstream norm runs about eight eager fp32 kernels per call,
four centered norms and two head norms per decoder layer, forward, recompute and backward. The kernel computes the
same fp32 function in one pass each way; CPU tensors keep the upstream forward."""

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.rms_norm import rms_norm, warm_rms_norm_kernels
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_glimmer_patches replaces them.
UPSTREAM_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
UPSTREAM_CENTERED_RMS_NORM_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward


def _rows_first(x: torch.Tensor) -> bool:
    """The attention's head norm gets ``[B, H, S, D]`` views of a ``[B, S, H, D]`` buffer."""
    return x.dim() == 4 and not x.is_contiguous() and x.transpose(1, 2).is_contiguous()


def _norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """In ``x``'s layout, as upstream's elementwise ops keep it, so the flash call that follows copies nothing."""
    if _rows_first(x):
        return rms_norm(x.transpose(1, 2), weight, eps).transpose(1, 2)
    return rms_norm(x, weight, eps)


def _rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if not hidden_states.is_cuda:
        return UPSTREAM_RMS_NORM_FORWARD(self, hidden_states)
    return _norm(hidden_states, self.weight.float() if self.with_scale else None, self.eps)


def _centered_rms_norm_forward(self, x: torch.Tensor) -> torch.Tensor:
    if not x.is_cuda:
        return UPSTREAM_CENTERED_RMS_NORM_FORWARD(self, x)
    return _norm(x, 1.0 + self.weight.float(), self.eps)


def warm_muse_glimmer_norm_kernels(model: nn.Module) -> None:
    """Compile the norm kernels of a CUDA Muse Glimmer: the hidden-size norms with their fp32 weight and without (the
    embedding norm), the weightless head norm, at fp32 and at the load dtype, as the trainer may upcast later."""
    text_config = getattr(model.config, "text_config", model.config)
    if getattr(text_config, "model_type", None) != "muse_glimmer_text":
        return
    parameter = next(model.parameters())
    if parameter.device.type != "cuda":
        return
    layouts = ((text_config.hidden_size, torch.float32), (text_config.hidden_size, None), (text_config.head_dim, None))
    for dtype in {torch.float32, parameter.dtype}:
        warm_rms_norm_kernels(parameter.device, dtype, layouts)


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    norm, centered = modeling_muse_glimmer.MuseGlimmerRMSNorm, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    if centered.forward is not _centered_rms_norm_forward:
        verify_upstream_parameters(norm.forward, ("self", "hidden_states"), "_rms_norm_forward")
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rms_norm_forward")
        patch_layer_forward(norm, _rms_norm_forward)
        patch_layer_forward(centered, _centered_rms_norm_forward)
    register_kernel_warmup(warm_muse_glimmer_norm_kernels)
