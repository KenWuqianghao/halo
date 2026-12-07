#!/usr/bin/env python
"""Inkling 2's fused short convolutions (``halo/kernels/inkling2_convolutions.py``): the CPU fallback contract, the
kernels against the upstream modules and the warm-up's launch keys under Triton's interpreter in a fresh process, and
a compile for each GPU target."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import inkling2_convolutions
from halo.kernels.inkling2_convolutions import fused_dynamic_short_convolution, fused_short_convolution
from tests.common.repo import probe_findings

_MARKER = "INKLING2_CONVOLUTION_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from halo.kernels import inkling2_convolutions
{setup}from tests.cpu.kernels.inkling2_convolution_reference import {check}
print({marker!r} + "|".join({check}()))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def test_both_convolutions_return_none_off_cuda():
    hidden_states = torch.randn(1, 5, 64)
    assert fused_short_convolution(hidden_states, torch.randn(64, 4)) is None
    assert fused_dynamic_short_convolution(hidden_states, torch.randn(1, 5, 8), torch.randn(4, 64)) is None


def test_the_kernels_match_the_upstream_modules():
    probe = _PROBE.format(setup="", check="upstream_mismatches", marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


def test_every_batch_and_token_count_launches_a_binary_the_warm_up_built():
    probe = _PROBE.format(setup="", check="launch_key_findings", marker=_MARKER)
    assert probe_findings(probe, _MARKER) == []


def test_the_launch_key_check_fails_its_negative_control():
    """A forward kernel that specializes the token count."""
    rebuild = (
        "import triton\n"
        "inkling2_convolutions._short_conv_fwd_kernel = triton.jit(inkling2_convolutions._short_conv_fwd_kernel.fn)\n"
    )
    findings = probe_findings(_PROBE.format(setup=rebuild, check="launch_key_findings", marker=_MARKER), _MARKER)
    assert findings and all("seq_len" in finding for finding in findings), findings


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize(("has_dynamic", "weight_grad"), [(False, False), (False, True), (True, False), (True, True)])
def test_the_kernels_compile_for_every_target(target, has_dynamic, weight_grad):
    channels = 1024 if has_dynamic else 2304
    constexprs = {"C": channels, "K": 4, "GROUP": 128, "HAS_DYNAMIC": has_dynamic, "BLOCK_T": 16, "BLOCK_C": 128}
    scalar_types = {"seq_len": "i32", "scale": "fp32", "dw_partial_ptr": "*fp32" if weight_grad else "*bf16"}
    for kernel, extra in (
        (inkling2_convolutions._short_conv_fwd_kernel, {}),
        (inkling2_convolutions._short_conv_bwd_kernel, {"WEIGHT_GRAD": weight_grad}),
    ):
        kernel_constexprs = constexprs | extra
        signature = {
            name: "constexpr" if name in kernel_constexprs else scalar_types.get(name, "*bf16")
            for name in kernel.arg_names
        }
        asm = triton.compile(
            ASTSource(fn=kernel, signature=signature, constexprs=kernel_constexprs), target=target
        ).asm
        assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], (
            f"{kernel.__name__} not compiled for sm_{target.arch}"
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
