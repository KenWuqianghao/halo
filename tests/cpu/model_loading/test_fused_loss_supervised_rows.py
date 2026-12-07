#!/usr/bin/env python
"""The fused loss over its supervised rows: the value, both gradients and the predicted tokens of the whole-row call,
with the ignored rows kept away from the kernel. Liger's kernel is Triton-only, so a torch contraction stands in for
it here and ``tests/gpu/kernels/test_fused_loss_supervised_rows.py`` runs the real one."""

import pytest
import torch
import torch.nn.functional as F
from liger_kernel.transformers.functional import CrossEntropyOutput
from liger_kernel.transformers.model import loss_utils as liger_loss_utils
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import (
    _LIGER_FIXED_FLCE,
    fused_loss_on_supervised_rows,
    patch_fused_loss_supervised_rows,
)
from halo.model_loading.liger.dispatch import sanitize_liger_config

_ROWS, _HIDDEN, _VOCAB = 32, 8, 23


def _torch_fixed_flce(
    hidden_states,
    lm_head_weight,
    target,
    num_items_in_batch=None,
    ignore_index=LABEL_IGNORE_INDEX,
    final_logit_softcapping=None,
    return_predicted_tokens=False,
    **kwargs,
):
    """``fixed_fused_linear_cross_entropy``'s contract on any device: a sum over ``num_items_in_batch`` when given,
    else the mean over supervised rows, and ``-1`` for an ignored row's predicted token."""
    logits = hidden_states @ lm_head_weight.T
    if num_items_in_batch is None:
        loss = F.cross_entropy(logits, target, ignore_index=ignore_index)
    else:
        loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction="sum") / num_items_in_batch
    if not return_predicted_tokens:
        return loss
    predicted = logits.argmax(-1).masked_fill(target == ignore_index, -1)
    return CrossEntropyOutput(loss=loss, predicted_tokens=predicted)


@pytest.fixture
def kernel_rows(monkeypatch):
    """The row count of each call that reaches the stand-in kernel."""
    seen = []

    def kernel(hidden_states, lm_head_weight, target, *args, **kwargs):
        seen.append(target.numel())
        return _torch_fixed_flce(hidden_states, lm_head_weight, target, *args, **kwargs)

    monkeypatch.setattr(cross_entropy, "_LIGER_FIXED_FLCE", kernel)
    return seen


def _operands(ignored: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(_ROWS, _HIDDEN, dtype=torch.float64, generator=generator).requires_grad_()
    weight = torch.randn(_VOCAB, _HIDDEN, dtype=torch.float64, generator=generator).requires_grad_()
    target = torch.randint(0, _VOCAB, (_ROWS,), generator=generator)
    target[torch.randperm(_ROWS, generator=generator)[:ignored]] = LABEL_IGNORE_INDEX
    return hidden, weight, target


@pytest.mark.parametrize("num_items_in_batch", [None, 40])
def test_the_value_and_both_gradients_are_the_whole_row_call(kernel_rows, num_items_in_batch):
    hidden, weight, target = _operands(ignored=11)
    _torch_fixed_flce(hidden, weight, target, num_items_in_batch).backward()
    whole_hidden, whole_weight = hidden.grad.clone(), weight.grad.clone()
    hidden.grad = weight.grad = None

    loss = fused_loss_on_supervised_rows(hidden, weight, target, num_items_in_batch)
    loss.backward()

    assert kernel_rows == [_ROWS - 11], "the ignored rows still reached the kernel"
    assert torch.allclose(loss, _torch_fixed_flce(hidden, weight, target, num_items_in_batch), rtol=1e-12)
    assert torch.allclose(hidden.grad, whole_hidden, rtol=1e-12, atol=0)
    assert torch.allclose(weight.grad, whole_weight, rtol=1e-12, atol=1e-15)
    assert hidden.grad[target == LABEL_IGNORE_INDEX].abs().max() == 0
    assert hidden.grad[target != LABEL_IGNORE_INDEX].abs().min() > 0


def test_predicted_tokens_keep_their_rows_and_mark_the_ignored_ones(kernel_rows):
    hidden, weight, target = _operands(ignored=11)
    whole = _torch_fixed_flce(hidden, weight, target, return_predicted_tokens=True)
    result = fused_loss_on_supervised_rows(hidden, weight, target, return_predicted_tokens=True)
    assert kernel_rows == [_ROWS - 11]
    assert torch.equal(result.predicted_tokens, whole.predicted_tokens)
    assert (result.predicted_tokens[target == LABEL_IGNORE_INDEX] == -1).all()


@pytest.mark.parametrize("ignored", [0, 1, _ROWS])
def test_rows_stay_whole_where_dropping_them_cannot_pay(kernel_rows, ignored):
    """A causal row always ends on one ignored label, and a rank's batch can hold no supervised row at all."""
    hidden, weight, target = _operands(ignored=ignored)
    fused_loss_on_supervised_rows(hidden, weight, target, 40)
    assert kernel_rows == [_ROWS]


def test_ligers_causal_lm_loss_reaches_the_patch(kernel_rows, monkeypatch):
    """If Liger stopped reading the function off its module at call time, the patch would do nothing with every
    assert above still green."""
    monkeypatch.setattr(
        liger_loss_utils, "fixed_fused_linear_cross_entropy", liger_loss_utils.fixed_fused_linear_cross_entropy
    )
    patch_fused_loss_supervised_rows()
    hidden, weight, target = _operands(ignored=11)
    labels = target.view(2, -1)
    supervised_after_shift = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())

    loss = liger_loss_utils.LigerForCausalLMLoss(hidden.view(2, -1, _HIDDEN), weight, labels, _HIDDEN)

    assert kernel_rows == [supervised_after_shift]
    logits = (hidden @ weight.T).view(2, -1, _VOCAB)
    # transformers scores the logits in fp32.
    assert torch.allclose(loss.float(), ForCausalLMLoss(logits, labels, vocab_size=_VOCAB), rtol=1e-5)


def test_both_liger_applications_install_the_patch(monkeypatch):
    """``sanitize_liger_config`` is the one call the load-time application and HF Trainer's own share."""
    monkeypatch.setattr(liger_loss_utils, "fixed_fused_linear_cross_entropy", _LIGER_FIXED_FLCE)
    sanitize_liger_config({}, needs_ep_layers=False, model_config=CONFIG_MAPPING["gpt_oss"]())
    assert liger_loss_utils.fixed_fused_linear_cross_entropy is fused_loss_on_supervised_rows


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
