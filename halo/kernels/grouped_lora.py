"""A grouped LoRA delta as one autograd node: ``base + scaling * B(A(dropped))`` per expert group through the grouped
GEMMs the unfused chain calls, so the output and every gradient are bit-identical, without the output-wide scale pass
of the forward, the recompute and the backward."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from halo.kernels.grouped_mm import grouped_mm_grads


def is_power_of_two(value: float) -> bool:
    """Whether multiplying by ``value`` is exact on every normal float, so it commutes with a GEMM's rounding."""
    return math.frexp(abs(value))[0] == 0.5


class _GroupedLoraAddFunction(torch.autograd.Function):
    """``base + scaling * grouped_mm(grouped_mm(dropped, lora_a), lora_b)``, each product rounded where the unfused
    chain rounds it. A power-of-two ``scaling`` multiplies exactly, so it moves off the ``[rows, N]`` tensors: into the
    add of the forward and onto the rank-``r`` products of the backward."""

    @staticmethod
    def forward(ctx, base, dropped, lora_a, lora_b, offs, scaling):
        offs = offs.to(torch.int32)
        low = F.grouped_mm(dropped, lora_a, offs=offs)
        delta = F.grouped_mm(low, lora_b, offs=offs)
        ctx.save_for_backward(dropped, low, lora_a, lora_b, offs)
        ctx.scaling = scaling
        if is_power_of_two(scaling):
            return torch.add(base, delta, alpha=scaling)
        return torch.add(base, delta.mul_(scaling))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        dropped, low, lora_a, lora_b, offs = ctx.saved_tensors
        needs_base, needs_dropped, needs_a, needs_b, _, _ = ctx.needs_input_grad
        exact = is_power_of_two(ctx.scaling)
        grad_delta = grad_out if exact else grad_out * ctx.scaling
        grad_low, grad_b = grouped_mm_grads(
            low, lora_b, grad_delta, offs, needs_a=needs_dropped or needs_a, needs_b=needs_b
        )
        if exact:
            grad_low = grad_low.mul_(ctx.scaling) if grad_low is not None else None
            grad_b = grad_b.mul_(ctx.scaling) if grad_b is not None else None
        grad_dropped = grad_a = None
        if grad_low is not None:
            grad_dropped, grad_a = grouped_mm_grads(
                dropped, lora_a, grad_low, offs, needs_a=needs_dropped, needs_b=needs_a
            )
        return grad_out if needs_base else None, grad_dropped, grad_a, grad_b, None, None


def grouped_lora_add(
    base: torch.Tensor,
    dropped: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    offs: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """``base`` (``[rows, N]``) plus the LoRA delta of ``dropped`` (``[rows, K]``, stacked by expert, ``offs`` the group
    ends) through ``lora_a`` (``[E, K, r]``) and ``lora_b`` (``[E, r, N]``), all in one dtype."""
    return _GroupedLoraAddFunction.apply(base, dropped, lora_a, lora_b, offs, scaling)
