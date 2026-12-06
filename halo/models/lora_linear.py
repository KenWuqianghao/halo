"""PEFT's LoRA linear as one autograd node: the base projection plus ``scaling * B(A(dropout(x)))`` through the calls
PEFT's own forward makes, so the output and every gradient are bit-identical, with one backward in place of the
autograd records and saved tensors each adapted layer otherwise adds to both passes of a checkpointed step."""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear
from torch.autograd.function import once_differentiable


class _FusedOperands(NamedTuple):
    dropout: torch.nn.Module
    weight: torch.Tensor
    bias: torch.Tensor | None
    lora_a: torch.Tensor
    lora_b: torch.Tensor
    scaling: float


def _is_power_of_two(value: float) -> bool:
    return math.frexp(abs(value))[0] == 0.5


def _require_unmodified(tensor: torch.Tensor, version: int, name: str) -> torch.Tensor:
    """``tensor`` where it still holds what the forward read, the check autograd makes on a tensor it saved."""
    if tensor._version != version:
        raise RuntimeError(
            f"{name} of a LoRA linear was modified in place between the forward and the backward (version "
            f"{tensor._version}, read at {version}), so the backward would differentiate another function. Apply the "
            f"in-place update after the backward, or to a clone."
        )
    return tensor


class _LoraLinearFunction(torch.autograd.Function):
    """``linear(x, weight, bias) + scaling * linear(linear(dropped, lora_a), lora_b)``, each product rounded where
    PEFT's forward rounds it. ``weight`` and ``bias`` take no gradient. A power-of-two ``scaling`` multiplies exactly,
    so it moves off the output-wide tensors: into the add of the forward and into the products of the backward."""

    @staticmethod
    def forward(ctx, x, dropped, weight, bias, lora_a, lora_b, scaling):
        out = F.linear(x, weight, bias)
        low = F.linear(dropped, lora_a)
        delta = F.linear(low, lora_b)
        if _is_power_of_two(scaling):
            out.add_(delta, alpha=scaling)
        else:
            out.add_(delta.mul_(scaling))
        ctx.save_for_backward(dropped, low)
        # Parameters, which outlive the node: kept off save_for_backward, whose tensors a non-reentrant checkpoint
        # packs and unpacks through Python hooks.
        ctx.weight, ctx.lora_a, ctx.lora_b, ctx.scaling = weight, lora_a, lora_b, scaling
        ctx.versions = weight._version, lora_a._version, lora_b._version
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        dropped, low = ctx.saved_tensors
        scaling, (weight_version, a_version, b_version) = ctx.scaling, ctx.versions
        needs_x, needs_dropped, _, _, needs_a, needs_b, _ = ctx.needs_input_grad
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        dropped_rows, low_rows = dropped.reshape(-1, dropped.shape[-1]), low.reshape(-1, low.shape[-1])
        scaled, alpha = (grad, scaling) if _is_power_of_two(scaling) else (grad * scaling, 1.0)
        grad_x = grad_dropped = grad_a = grad_b = None
        if needs_x:
            grad_x = grad.mm(_require_unmodified(ctx.weight, weight_version, "The base weight")).view(dropped.shape)
        # addmm at beta=0 ignores its first operand, which only shapes the product, and scales inside the GEMM. The
        # gradient of a transposed factor is the transposed product, as autograd computes it.
        if needs_dropped or needs_a:
            lora_b = _require_unmodified(ctx.lora_b, b_version, "lora_B.weight")
            grad_low = torch.addmm(low_rows, scaled, lora_b, beta=0, alpha=alpha)
            if needs_dropped:
                lora_a = _require_unmodified(ctx.lora_a, a_version, "lora_A.weight")
                grad_dropped = grad_low.mm(lora_a).view(dropped.shape)
            if needs_a:
                grad_a = grad_low.t().mm(dropped_rows)
        if needs_b:
            grad_b = torch.addmm(ctx.lora_b, scaled.t(), low_rows, beta=0, alpha=alpha)
        return grad_x, grad_dropped, None, None, grad_a, grad_b, None


def _is_plain_call(module: torch.nn.Module) -> bool:
    """Whether calling ``module`` is its class's ``forward`` and nothing else."""
    return "forward" not in vars(module) and not (
        module._forward_hooks or module._forward_pre_hooks or module._backward_hooks or module._backward_pre_hooks
    )


def _find_fused_operands(layer: LoraLinear, x: torch.Tensor) -> _FusedOperands | None:
    """What :class:`_LoraLinearFunction` takes where this call of ``layer`` is exactly that function: one active plain
    LoRA adapter over a frozen ``nn.Linear``, unmerged, in the input's dtype outside autocast, with no hook on the
    modules the function calls past, on a contiguous input of more than one row."""
    if layer.disable_adapters or layer.merged or torch.compiler.is_compiling():
        return None
    # Autograd returns the gradient of a column-major left factor as a transposed product, which rounds differently:
    # a strided input, or a single row.
    if not x.is_contiguous() or x.numel() == x.shape[-1]:
        return None
    # Autocast picks each product's dtype in the forward and none in the backward, which would meet fp32 masters.
    if x.is_meta or torch.is_autocast_enabled(x.device.type):
        return None
    active, adapters = layer.active_adapters, layer.lora_A
    if len(active) != 1 or active[0] not in adapters or active[0] in layer.lora_variant:
        return None
    adapter = active[0]
    base, lora_a, lora_b = layer.base_layer, adapters[adapter], layer.lora_B[adapter]
    if type(base) is not torch.nn.Linear:
        return None
    weight, bias, a_weight, b_weight = base.weight, base.bias, lora_a.weight, lora_b.weight
    if weight.requires_grad or (bias is not None and bias.requires_grad) or lora_b.bias is not None:
        return None
    if not (x.dtype == weight.dtype == a_weight.dtype == b_weight.dtype):
        return None
    if not (_is_plain_call(base) and _is_plain_call(lora_a) and _is_plain_call(lora_b)):
        return None
    return _FusedOperands(layer.lora_dropout[adapter], weight, bias, a_weight, b_weight, layer.scaling[adapter])


def _fused_or_stock_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    operands = None if args or kwargs else _find_fused_operands(self, x)
    if operands is None:
        return LoraLinear.forward(self, x, *args, **kwargs)
    dropout, *tensors = operands
    # A view made ahead of the dropout: autograd then adds the base term to the input's gradient after the adapter
    # term, PEFT's order, so an input several adapted layers share accumulates the same sum to the last bit.
    base_input = x.view_as(x)
    return _LoraLinearFunction.apply(base_input, dropout(x), *tensors)


def apply_fused_lora_linear(model: torch.nn.Module) -> int:
    """Give every PEFT LoRA layer over a plain ``nn.Linear`` the one-node forward; returns how many now hold it. A
    call in a state the node does not express still takes PEFT's own forward. Idempotent."""
    fused = 0
    for module in model.modules():
        if type(module) is not LoraLinear or type(module.base_layer) is not torch.nn.Linear or module.fan_in_fan_out:
            continue
        bound = vars(module).get("forward")
        if bound is None:
            # A partial, which pickles the function by reference where a bound method would not.
            module.forward = functools.partial(_fused_or_stock_forward, module)
        elif getattr(bound, "func", None) is not _fused_or_stock_forward:
            continue
        fused += 1
    return fused
