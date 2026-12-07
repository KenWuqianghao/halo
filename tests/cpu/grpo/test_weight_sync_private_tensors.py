#!/usr/bin/env python
"""A push copies a tensor only where the copy protects something: a live weight is sent as a snapshot, and a tensor the
push made itself (a gathered bank, a folded adapter) is sent as it is, with no second copy on the sync GPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import _HubForwarder
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from tests.common.weight_sync import Wire, offline_client


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        self.register_buffer("table", torch.arange(8, dtype=torch.float32))


def _forwarded(model: nn.Module, tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """What the client buffers for ``tensors``, sent through the push's own forwarder."""
    client = Wire().attach(offline_client(VLLMWeightSyncClient))
    guard = DeferredRankFailure("test push")
    forwarder = _HubForwarder(client, model, {}, None, guard)
    for name, tensor in tensors.items():
        forwarder.send(name, tensor)
    assert guard.reason is None, guard.reason
    return dict(client._param_buffer)


def test_a_tensor_the_push_made_is_sent_without_a_copy():
    model = _Model()
    made = model.proj.weight.data + 1.0

    buffered = _forwarded(model, {"proj.weight": made})

    assert buffered["proj.weight"] is made


@pytest.mark.parametrize(
    "alias",
    [
        lambda model: model.proj.weight.data,
        lambda model: model.proj.weight.data[:2],
        lambda model: model.proj.weight.data.view(-1),
        lambda model: model.table,
    ],
    ids=["parameter", "rows of a parameter", "view of a parameter", "buffer"],
)
def test_a_live_weight_is_sent_as_a_snapshot(alias):
    model = _Model()
    live = alias(model)
    expected = live.clone()

    sent = _forwarded(model, {"w": live})["w"]
    live.add_(1.0)  # the optimizer steps before the chunk goes out

    assert torch.equal(sent, expected)


def test_a_view_of_a_larger_made_tensor_is_copied():
    """A chunk that buffers the view would keep the whole bank alive past its layer."""
    bank = torch.arange(16, dtype=torch.float32)

    sent = _forwarded(_Model(), {"w": bank[:8]})["w"]

    assert sent.untyped_storage().nbytes() == sent.nbytes
    assert torch.equal(sent, bank[:8])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
