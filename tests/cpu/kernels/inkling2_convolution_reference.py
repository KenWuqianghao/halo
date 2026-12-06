"""Inkling 2's fused short convolutions against the upstream modules, and their launch keys against the warm-up's,
under ``TRITON_INTERPRET=1`` set before Triton is imported. The interpreter truncates a cast to bf16, so the
comparisons run in fp32."""

import itertools
from unittest import mock

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2DynamicShortConvolution, Inkling2ShortConvolution

from halo.kernels import inkling2_convolutions
from tests.common.triton_launch_keys import moved_arguments, recorded_launch_keys

KERNEL_SIZE = 4
# One full 128-channel block and a partial one.
STATIC_CHANNELS = 160
# Three heads of 24 channels: a 32-lane tile wider than its head.
DYNAMIC_CHANNELS, DYNAMIC_HEADS, DYNAMIC_INPUT = 72, 3, 24
# (batch, tokens): rows that end mid-tile, and a batch whose taps must not reach the previous row.
UPSTREAM_SHAPES = ((1, 37), (2, 70))
_RUN_DTYPE = torch.bfloat16
_DTYPES = (_RUN_DTYPE, torch.float32)
# (batch, tokens, input dtype, weight dtype): every token-count class at the run dtype, every dtype pair at one shape.
LAUNCH_CASES = (
    *((batch, tokens, _RUN_DTYPE, _RUN_DTYPE) for batch, tokens in ((1, 1), (3, 17), (2, 32), (5, 47))),
    *((2, 23, x_dtype, param_dtype) for x_dtype, param_dtype in itertools.product(_DTYPES, _DTYPES)),
)


def _modules() -> tuple[Inkling2ShortConvolution, Inkling2DynamicShortConvolution]:
    static = Inkling2ShortConvolution(STATIC_CHANNELS, KERNEL_SIZE, layer_idx=0, conv_idx=0)
    dynamic = Inkling2DynamicShortConvolution(
        DYNAMIC_CHANNELS, DYNAMIC_INPUT, DYNAMIC_HEADS, KERNEL_SIZE, layer_idx=0, conv_idx=1
    )
    torch.nn.init.normal_(static.conv1d.weight, std=0.5)
    torch.nn.init.normal_(dynamic.static_weight, std=0.5)
    return static, dynamic


def _forward_backward(call, inputs: list[torch.Tensor], params: list[torch.Tensor], probe: torch.Tensor):
    """``[output, *input grads, *param grads]`` of ``call`` under the loss ``sum(output * probe)``."""
    for param in params:
        param.grad = None
    leaves = [tensor.detach().clone().requires_grad_() for tensor in inputs]
    out = call(*leaves)
    (out * probe).sum().backward()
    return [out.detach(), *(leaf.grad for leaf in leaves), *(param.grad.clone() for param in params)]


def upstream_mismatches() -> list[str]:
    """Each output or gradient of the fused convolutions off the upstream module's beyond fp32 rounding, at every shape
    and with the static weight frozen and trained."""
    static, dynamic = _modules()
    findings = []
    for (batch, tokens), weight_grad in itertools.product(UPSTREAM_SHAPES, (False, True)):
        generator = torch.Generator().manual_seed(batch * tokens)
        static.conv1d.weight.requires_grad_(weight_grad)
        dynamic.static_weight.requires_grad_(weight_grad)
        x = torch.randn(batch, tokens, STATIC_CHANNELS, generator=generator)
        probe = torch.randn(batch, tokens, STATIC_CHANNELS, generator=generator)
        params = [static.conv1d.weight] if weight_grad else []
        cases = {
            "static": (
                _forward_backward(static, [x], params, probe),
                _forward_backward(
                    lambda h: inkling2_convolutions._FusedShortConvolution.apply(
                        h, static.conv1d.weight.squeeze(1), None
                    ),
                    [x],
                    params,
                    probe,
                ),
            )
        }
        x = torch.randn(batch, tokens, DYNAMIC_CHANNELS, generator=generator)
        dynamic_input = torch.randn(batch, tokens, DYNAMIC_INPUT, generator=generator)
        probe = torch.randn(batch, tokens, DYNAMIC_CHANNELS, generator=generator)
        params = [dynamic.weight_proj.weight, *([dynamic.static_weight] if weight_grad else [])]
        cases["dynamic"] = (
            _forward_backward(dynamic, [x, dynamic_input], params, probe),
            _forward_backward(
                lambda h, d: inkling2_convolutions._FusedShortConvolution.apply(
                    h, dynamic.static_weight, dynamic.weight_proj(d)
                ),
                [x, dynamic_input],
                params,
                probe,
            ),
        )
        for name, (want, got) in cases.items():
            for index, (expected, actual) in enumerate(zip(want, got, strict=True)):
                if actual.shape != expected.shape or not torch.allclose(actual, expected, rtol=1e-5, atol=1e-5):
                    error = (actual - expected).abs().max().item() if actual.shape == expected.shape else "shape"
                    findings.append(
                        f"{name} at batch {batch}, {tokens} tokens, weight grad {weight_grad}: tensor {index} off by "
                        f"{error}"
                    )
    return findings


def launch_key_findings() -> list[str]:
    """Each launch at a batch and token count the warm-up did not run whose Triton specialization the warm-up did not
    build, which a GPU would compile mid-step. Kernels are read off the module, so a probe may rebind one first."""
    kernels = [inkling2_convolutions._short_conv_fwd_kernel, inkling2_convolutions._short_conv_bwd_kernel]
    static, dynamic = _modules()
    findings = []
    with recorded_launch_keys(kernels) as launches:
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            inkling2_convolutions.warm_inkling2_convolution_kernels(
                torch.nn.ModuleList([static, dynamic]), dtype=_RUN_DTYPE, device=torch.device("cpu")
            )
        # Keys hold lists, so the warm-up's are kept as pairs rather than hashed.
        warm = [(name, key) for name, _, key in launches]
        for (batch, tokens, x_dtype, param_dtype), weight_grad in itertools.product(LAUNCH_CASES, (False, True)):
            for channels, weight_shape, dyn_width in (
                (STATIC_CHANNELS, (STATIC_CHANNELS, KERNEL_SIZE), None),
                (DYNAMIC_CHANNELS, (KERNEL_SIZE, DYNAMIC_CHANNELS), DYNAMIC_HEADS * KERNEL_SIZE),
            ):
                launches.clear()
                x = torch.randn(batch, tokens, channels, dtype=x_dtype, requires_grad=True)
                weight = torch.randn(weight_shape, dtype=param_dtype, requires_grad=weight_grad)
                dyn = None
                if dyn_width is not None:
                    dyn = torch.randn(batch, tokens, dyn_width, dtype=param_dtype, requires_grad=True)
                inkling2_convolutions._FusedShortConvolution.apply(x, weight, dyn).float().sum().backward()
                for name, names, key in launches:
                    if (name, key) in warm:
                        continue
                    nearest = min(
                        (moved_arguments(names, key, warm_key) for warm_name, warm_key in warm if warm_name == name),
                        key=len,
                    )
                    findings.append(
                        f"{name} at {channels} channels, batch {batch}, {tokens} tokens, {x_dtype} input, "
                        f"{param_dtype} weights, weight grad {weight_grad}: no warm-up launch matches, nearest moved "
                        f"on {', '.join(nearest)}"
                    )
    return findings
