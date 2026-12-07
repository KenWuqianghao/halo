#!/usr/bin/env python
"""The per-expert scale indexing's backward (``halo/kernels/expert_scale.py``) against CUDA's index-backward add order
written out in fp32, bit for bit, under Triton's interpreter in a fresh process; the data's control; the dispatch off
CUDA; and a compile for each GPU target. The oracle against CUDA itself runs in
``tests/gpu/kernels/test_expert_scale.py``."""

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import expert_scale
from halo.kernels.expert_scale import scale_at_experts
from tests.common.repo import probe_findings
from tests.cpu.kernels.expert_scale_reference import control_findings

_MARKER = "EXPERT_SCALE_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.expert_scale_reference import kernel_mismatches
print({marker!r} + "|".join(kernel_mismatches("cpu")))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))


def test_the_kernel_adds_in_cudas_index_backward_order():
    assert probe_findings(_PROBE.format(marker=_MARKER), _MARKER) == []


def test_the_data_tells_that_order_from_a_serial_one():
    assert control_findings() == []


def test_a_cpu_scale_indexes_with_upstreams_gradient(monkeypatch):
    monkeypatch.setattr(expert_scale._ScaleAtExperts, "apply", None)
    scale = torch.randn(8, requires_grad=True)
    experts = torch.tensor([[0, 3], [3, 7]])
    out = scale_at_experts(scale, experts)
    assert torch.equal(out, scale.detach()[experts])
    (grad,) = torch.autograd.grad(out.sum(), scale)
    assert torch.equal(grad, torch.tensor([1.0, 0, 0, 2, 0, 0, 0, 1]))


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_the_kernel_compiles_for_every_target(target, dtype):
    kernel = expert_scale._index_order_sum_kernel
    signature = {"sorted_ptr": f"*{dtype}", "ends_ptr": "*i32", "out_ptr": "*fp32", "WARP": "constexpr"}
    asm = triton.compile(
        ASTSource(fn=kernel, signature=signature, constexprs={"WARP": expert_scale.WARP}), target=target
    ).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
