#!/usr/bin/env python
"""Gemma 4's patched router: upstream's outputs and gradients bit for bit, with its per-expert scale indexed through
``scale_at_experts`` once a forward, and a CPU model warms no kernel. The kernel's backward against CUDA's runs in
``tests/gpu/kernels/test_expert_scale.py``."""

import pytest
import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels.expert_scale import scale_at_experts
from halo.models.families import gemma4
from halo.models.families.gemma4 import UPSTREAM_ROUTER_FORWARD, apply_gemma4_patches
from halo.models.kernel_warmups import warm_registered_kernels
from tests.common.tiny_models import TINY_MOE_FAMILIES


@pytest.fixture(autouse=True)
def _installed():
    apply_gemma4_patches()


def _router_and_tokens():
    torch.manual_seed(0)
    model = TINY_MOE_FAMILIES["gemma4_text"].build({})
    router = next(m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextRouter))
    with torch.no_grad():
        router.per_expert_scale.uniform_(0.5, 1.5)
    return router, torch.randn(13, router.hidden_size)


def _outputs_and_gradients(router, tokens, forward):
    router.zero_grad(set_to_none=True)
    probabilities, weights, index = forward(router, tokens)
    (probabilities.square().sum() + weights.square().sum()).backward()
    return [probabilities, weights, index, *(p.grad for p in router.parameters())]


def test_the_router_indexes_once_and_keeps_upstreams_bits(monkeypatch):
    calls = []

    def counted(scale, experts):
        calls.append(tuple(experts.shape))
        return scale_at_experts(scale, experts)

    monkeypatch.setattr(gemma4, "scale_at_experts", counted)
    router, tokens = _router_and_tokens()
    assert modeling_gemma4.Gemma4TextRouter.forward is gemma4._router_forward
    ours = _outputs_and_gradients(router, tokens, modeling_gemma4.Gemma4TextRouter.forward)
    assert calls == [(13, router.config.top_k_experts)]
    theirs = _outputs_and_gradients(router, tokens, UPSTREAM_ROUTER_FORWARD)
    assert len(ours) == len(theirs) == 6 and theirs[-1].abs().sum() > 0
    for index, (a, b) in enumerate(zip(ours, theirs, strict=True)):
        assert a.dtype == b.dtype and torch.equal(a, b), f"output {index} differs"


def test_a_cpu_model_runs_and_warms_no_expert_scale_kernel(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a CPU Gemma 4 reached the expert-scale kernel")

    monkeypatch.setattr(gemma4, "warm_expert_scale_kernels", refuse)
    model = TINY_MOE_FAMILIES["gemma4_text"].build({})
    warm_registered_kernels(model)
    input_ids = torch.arange(1, 9).unsqueeze(0)
    loss = model(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    assert torch.isfinite(loss)
    scales = [m.per_expert_scale.grad for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextRouter)]
    assert scales and all(g is not None and g.abs().sum() > 0 for g in scales)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
