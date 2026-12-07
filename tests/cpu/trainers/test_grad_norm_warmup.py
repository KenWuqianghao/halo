#!/usr/bin/env python
"""Installing the EP and TP clips warms ``sum_of_squares`` for exactly the trainable parameters' dtypes on this
rank's device, so the first clip compiles nothing; a host without CUDA warms nothing."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from halo.trainers.parallelism import grad_clipping
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin, warm_grad_norm_kernels

_DEVICE = torch.device("cuda", 3)


def _model() -> nn.Module:
    model = nn.Module()
    model.bf16 = nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    model.fp32 = nn.Parameter(torch.zeros(2))
    model.frozen = nn.Parameter(torch.zeros(2, dtype=torch.float16), requires_grad=False)
    return model


@pytest.fixture
def warmed(monkeypatch) -> list:
    calls = []
    monkeypatch.setattr(grad_clipping, "current_device", lambda: _DEVICE)
    monkeypatch.setattr(
        grad_clipping, "warm_sum_of_squares_kernels", lambda device, dtypes: calls.append((device, dtypes))
    )
    return calls


class _Host(GradientClippingMixin):
    def __init__(self, model: nn.Module):
        self.model = model
        self.accelerator = SimpleNamespace(clip_grad_norm_=None)
        self.parallelism_config = SimpleNamespace(is_tp_mode=False)
        self._ep_layers = lambda: [object()]
        self._ep_config = SimpleNamespace()

    def _sync_tp_replicated_grads(self, params) -> None:
        pass


def test_warm_reads_the_trainable_dtypes(warmed):
    warm_grad_norm_kernels(_model())

    assert warmed == [(_DEVICE, {torch.bfloat16, torch.float32})]


@pytest.mark.parametrize("install", ["_install_ep_clip", "_install_tp_clip"])
def test_installing_a_clip_warms_its_kernels(warmed, install):
    host = _Host(_model())

    getattr(host, install)()

    assert host.accelerator.clip_grad_norm_ is not None
    assert warmed == [(_DEVICE, {torch.bfloat16, torch.float32})]


def test_no_cuda_warms_nothing(warmed, monkeypatch):
    monkeypatch.setattr(grad_clipping, "current_device", lambda: torch.device("cpu"))

    warm_grad_norm_kernels(_model())

    assert warmed == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
