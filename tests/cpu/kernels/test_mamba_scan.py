#!/usr/bin/env python
"""Unit tests for the FLA Mamba-2 scan guard and mixer signature discovery."""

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
