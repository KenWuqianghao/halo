#!/usr/bin/env python
"""Unit tests for the FLA Mamba-2 scan guard and mixer signature discovery."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.kernels import mamba_scan


class _FakeMambaMixer(nn.Module):
    def __init__(self, heads: int, head_dim: int, state_size: int):
        super().__init__()
        self.num_heads = heads
        self.head_dim = head_dim
        self.ssm_state_size = state_size
        self.A_log = nn.Parameter(torch.zeros(heads))


@pytest.mark.parametrize(
    ("cuda_available", "hopper", "triton_version", "expected"),
    [
        (False, False, "3.6.0", False),
        (True, False, "3.6.0", True),
        (True, True, "3.3.1", True),
        (True, True, "3.4.0", False),
        (True, True, "3.6.0", False),
        (True, True, "3.7.0", False),
        (True, True, "3.7.1", True),
    ],
)
def test_supports_fla_mamba_scan_guards_hopper_triton_bug(
    monkeypatch, cuda_available, hopper, triton_version, expected
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(mamba_scan, "is_hopper_gpu", lambda: hopper)
    monkeypatch.setattr(mamba_scan, "triton", SimpleNamespace(__version__=triton_version))
    assert mamba_scan.supports_fla_mamba_scan() is expected


def test_warm_mamba_scan_kernels_is_noop_off_cuda(monkeypatch):
    monkeypatch.setattr(mamba_scan, "supports_fla_mamba_scan", lambda: False)
    model = nn.Sequential(_FakeMambaMixer(64, 64, 128))
    mamba_scan.warm_mamba_scan_kernels(model, dtype=torch.bfloat16)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
