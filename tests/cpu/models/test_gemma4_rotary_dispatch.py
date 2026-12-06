#!/usr/bin/env python
"""Which calls of Gemma 4's ``apply_rotary_pos_emb`` run Halo's rotary kernel, with the kernel replaced by the eager
chain: the text attention's contiguous ``[B, S, H, D]`` heads do, and every other call keeps upstream's function. The
kernel itself runs in ``tests/gpu/kernels/test_rotary_kernel.py``."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.models.families import gemma4
from halo.models.families.gemma4 import UPSTREAM_APPLY_ROTARY_POS_EMB, apply_gemma4_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.tiny_models import TINY_MOE_FAMILIES

BATCH, POSITIONS, HEADS, WIDTH = 2, 5, 3, 8


@pytest.fixture(autouse=True)
def _installed():
    apply_gemma4_patches()


@pytest.fixture
def kernel_calls(monkeypatch):
    """The shapes the kernel would take, with every tensor counted as a plain CUDA one."""
    calls = []

    def eager(x, cos, sin):
        calls.append(tuple(x.shape))
        return UPSTREAM_APPLY_ROTARY_POS_EMB(x, cos, sin, 2)

    monkeypatch.setattr(gemma4, "rotary_embed", eager)
    monkeypatch.setattr(gemma4, "_runs_kernels", lambda *tensors: True)
    return calls


def _heads_and_tables(table_batch: int = BATCH, dtype=torch.float32):
    torch.manual_seed(0)
    x = torch.randn(BATCH, POSITIONS, HEADS, WIDTH, dtype=dtype)
    angles = torch.rand(table_batch, POSITIONS, WIDTH)
    return x, angles.cos().to(dtype), angles.sin().to(dtype)


@pytest.mark.parametrize("table_batch", [1, BATCH])
def test_the_text_attention_layout_runs_the_kernel(kernel_calls, table_batch):
    x, cos, sin = _heads_and_tables(table_batch)
    out = modeling_gemma4.apply_rotary_pos_emb(x, cos, sin, unsqueeze_dim=2)
    assert kernel_calls == [tuple(x.shape)]
    assert torch.equal(out, UPSTREAM_APPLY_ROTARY_POS_EMB(x, cos, sin, 2))


def test_every_other_call_keeps_upstream(kernel_calls):
    x, cos, sin = _heads_and_tables()
    rows_first = x.transpose(1, 2).contiguous()
    split = [torch.split(t, WIDTH // 2, dim=-1) for t in (x, cos, sin)]
    calls = {
        "heads before positions": (rows_first, cos, sin, 1),
        "the vision tower's split heads": (split[0][1], split[1][1], split[2][1], 2),
        "a trainable table": (x, cos.clone().requires_grad_(), sin, 2),
        "a table of another dtype": (x, cos.double(), sin.double(), 2),
        "a table of another length": (x, cos[:, :1], sin[:, :1], 2),
    }
    for name, (heads, cos_table, sin_table, unsqueeze_dim) in calls.items():
        out = modeling_gemma4.apply_rotary_pos_emb(heads, cos_table, sin_table, unsqueeze_dim=unsqueeze_dim)
        assert kernel_calls == [], name
        assert torch.equal(out, UPSTREAM_APPLY_ROTARY_POS_EMB(heads, cos_table, sin_table, unsqueeze_dim)), name


def test_a_cpu_model_runs_and_warms_no_kernel(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a CPU Gemma 4 reached the rotary kernel")

    monkeypatch.setattr(gemma4, "rotary_embed", refuse)
    monkeypatch.setattr(gemma4, "warm_rotary_kernels", refuse)
    model = TINY_MOE_FAMILIES["gemma4_text"].build({})
    warm_registered_kernels(model)
    input_ids = torch.arange(1, 9).unsqueeze(0)
    assert torch.isfinite(model(input_ids=input_ids, labels=input_ids).loss)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
