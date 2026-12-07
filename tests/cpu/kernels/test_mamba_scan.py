#!/usr/bin/env python
"""Unit tests for the FLA Mamba-2 scan guard and mixer signature discovery, the grouped scan against fla's on per-head
copies of ``B`` and ``C`` under Triton's interpreter in a fresh process, and a compile of its state kernels for each GPU
target."""

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels import mamba_scan
from halo.kernels.fla_launch import triton_autotuner
from tests.common.repo import probe_findings

_MARKER = "GROUPED_SCAN_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.mamba_scan_reference import grouped_scan_mismatches
print({_MARKER!r} + "|".join(grouped_scan_mismatches()))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (90, 100, 103))
# Lightning's Mamba layout: 64 heads of 64 values in 8 groups of 128 state dims.
_LIGHTNING_SCAN = {"H": 8, "HV": 64, "K": 128, "V": 64, "BT": 64, "BK": 64, "BV": 64}


class _FakeMambaMixer(nn.Module):
    def __init__(self, heads: int, head_dim: int, state_size: int):
        super().__init__()
        self.num_heads = heads
        self.head_dim = head_dim
        self.ssm_state_size = state_size
        self.A_log = nn.Parameter(torch.zeros(heads))


@pytest.mark.parametrize(
    ("cuda_available", "torch_backward", "dispatch_disabled", "expected"),
    [
        (False, False, False, False),
        (True, False, False, True),
        (True, False, True, True),
        (True, True, False, True),
        (True, True, True, False),
    ],
)
def test_the_scan_needs_fla_dispatch_where_fla_refuses_its_kernel(
    monkeypatch, cuda_available, torch_backward, dispatch_disabled, expected
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(mamba_scan, "uses_torch_gated_backward", lambda: torch_backward)
    monkeypatch.setattr(mamba_scan.fla_backends, "_DISPATCH_DISABLED", dispatch_disabled)
    assert mamba_scan.supports_fla_mamba_scan() is expected


def test_warm_mamba_scan_kernels_is_noop_off_cuda(monkeypatch):
    monkeypatch.setattr(mamba_scan, "supports_fla_mamba_scan", lambda: False)
    model = nn.Sequential(_FakeMambaMixer(64, 64, 128))
    mamba_scan.warm_mamba_scan_kernels(model, dtype=torch.bfloat16)


def test_the_scan_refuses_heads_that_do_not_split_into_groups():
    hidden_states, dt = torch.zeros(1, 4, 6, 8), torch.zeros(1, 4, 6)
    B = C = torch.zeros(1, 4, 4, 16)
    with pytest.raises(ValueError, match="multiple of the groups"):
        mamba_scan.mamba_chunk_scan_fla(
            hidden_states, dt, torch.zeros(6), B, C, torch.zeros(6), torch.zeros(6), None, True, (0.0, 1.0), False
        )


def test_the_grouped_scan_equals_fla_on_per_head_copies():
    """Output, final state and every gradient, dense and packed, bit for bit on the same first-fit configs."""
    assert probe_findings(_PROBE, _MARKER) == []


@pytest.mark.parametrize("target", _TARGETS, ids=lambda target: f"sm_{target.arch}")
@pytest.mark.parametrize(
    ("kernel_name", "flags"),
    [
        ("_grouped_state_fwd_kernel", ("USE_INITIAL_STATE", "STORE_FINAL_STATE", "IS_VARLEN")),
        ("_grouped_state_bwd_kernel", ("STORE_INITIAL_STATE_GRADIENT", "USE_FINAL_STATE_GRADIENT", "IS_VARLEN")),
    ],
)
@pytest.mark.parametrize("flag_value", [False, True])
def test_the_state_kernels_compile_for_every_target(target, kernel_name, flags, flag_value):
    kernel = triton_autotuner(getattr(mamba_scan, kernel_name)).fn
    constexprs = _LIGHTNING_SCAN | dict.fromkeys(flags, flag_value)
    scalar_types = {"T": "i32", "scale": "fp32", "cu_seqlens": "*i64", "chunk_offsets": "*i64"}
    activations = {"k", "v", "q", "do", "h"}
    signature = {
        name: "constexpr"
        if name in constexprs
        else scalar_types.get(name, "*bf16" if name in activations else "*fp32")
        for name in kernel.arg_names
    }
    asm = triton.compile(ASTSource(fn=kernel, signature=signature, constexprs=constexprs), target=target).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"{kernel_name} not compiled for sm_{target.arch}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
