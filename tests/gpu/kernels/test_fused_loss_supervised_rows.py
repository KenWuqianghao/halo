#!/usr/bin/env python
"""Liger's fused linear cross-entropy over its supervised rows against the same kernel over every row: the loss, the
token accuracy, the predicted tokens and both gradients, in fp32 where the two agree to rounding and in bf16 where
they train. An ignored row's hidden state takes an exact zero gradient either way."""

import torch
from liger_kernel.transformers.model import loss_utils as liger_loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import (
    _LIGER_FIXED_FLCE,
    fused_loss_on_supervised_rows,
    patch_fused_loss_supervised_rows,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

DEV = "cuda"
# Liger cuts these rows into 128-row chunks, so dropping rows moves every chunk boundary.
ROWS, HIDDEN, VOCAB = 3000, 256, 8192
NUM_ITEMS = 4321
# A sum over a different row order, in the loss and in the weight gradient's chunk accumulation.
TOL_FP32 = 1e-5
TOL_BF16 = 2e-2


def _operands(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(0)
    hidden = torch.randn(ROWS, HIDDEN, device=DEV, generator=generator).to(dtype).requires_grad_()
    weight = (torch.randn(VOCAB, HIDDEN, device=DEV, generator=generator) * 0.05).to(dtype).requires_grad_()
    target = torch.randint(0, VOCAB, (ROWS,), device=DEV, generator=generator)
    # Runs of ignored rows, as a prompt's tokens are, plus scattered single ones.
    target[400:1100] = LABEL_IGNORE_INDEX
    target[torch.randperm(ROWS, device=DEV, generator=generator)[:150]] = LABEL_IGNORE_INDEX
    return hidden, weight, target


def _scored(loss_fn, dtype: torch.dtype, num_items_in_batch):
    hidden, weight, target = _operands(dtype)
    result = loss_fn(
        hidden, weight, target, num_items_in_batch, return_token_accuracy=True, return_predicted_tokens=True
    )
    result.loss.backward()
    return result, hidden.grad, weight.grad, target


def _check_against_every_row(dtype: torch.dtype, num_items_in_batch, tol: float) -> None:
    whole, whole_hidden, whole_weight, target = _scored(_LIGER_FIXED_FLCE, dtype, num_items_in_batch)
    kept, kept_hidden, kept_weight, _ = _scored(fused_loss_on_supervised_rows, dtype, num_items_in_batch)
    ignored = target == LABEL_IGNORE_INDEX

    loss_err = abs(kept.loss.item() - whole.loss.item()) / abs(whole.loss.item())
    hidden_err = fro_rel_err(kept_hidden, whole_hidden)
    weight_err = fro_rel_err(kept_weight, whole_weight)
    assert loss_err < TOL_FP32, f"loss moved by {loss_err:.2e}"
    assert hidden_err < tol, f"hidden-state gradient moved by {hidden_err:.2e}"
    assert weight_err < tol, f"head gradient moved by {weight_err:.2e}"
    assert kept_hidden[ignored].abs().max().item() == 0.0, "an ignored row took a gradient"
    # Anti-vacuity: an all-zero gradient would satisfy the line above.
    assert kept_hidden[~ignored].abs().sum(-1).min().item() > 0.0, "a supervised row took no gradient"
    assert torch.equal(kept.predicted_tokens, whole.predicted_tokens), "predicted tokens moved rows"
    assert (kept.predicted_tokens[ignored] == -1).all()
    assert abs(kept.token_accuracy.item() - whole.token_accuracy.item()) < 1e-6
    log(f"  {dtype} num_items={num_items_in_batch}: loss {loss_err:.1e} dh {hidden_err:.1e} dW {weight_err:.1e} PASS")


def test_ligers_causal_lm_loss_runs_the_kernel_on_supervised_rows_only():
    """Through ``LigerForCausalLMLoss`` as a fused forward calls it, counting the rows that reach the kernel."""
    hidden, weight, target = _operands(torch.float32)
    labels = target.view(3, -1)
    supervised_after_shift = int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum())
    kernel_rows = []

    def kernel(hidden_states, lm_head_weight, target, *args, **kwargs):
        kernel_rows.append(target.numel())
        return _LIGER_FIXED_FLCE(hidden_states, lm_head_weight, target, *args, **kwargs)

    plain = liger_loss_utils.LigerForCausalLMLoss(hidden.view(3, -1, HIDDEN), weight, labels, HIDDEN)
    original = liger_loss_utils.fixed_fused_linear_cross_entropy
    cross_entropy._LIGER_FIXED_FLCE = kernel
    patch_fused_loss_supervised_rows()
    try:
        patched = liger_loss_utils.LigerForCausalLMLoss(hidden.view(3, -1, HIDDEN), weight, labels, HIDDEN)
    finally:
        liger_loss_utils.fixed_fused_linear_cross_entropy = original
        cross_entropy._LIGER_FIXED_FLCE = _LIGER_FIXED_FLCE
    assert kernel_rows == [supervised_after_shift], f"the kernel ran {kernel_rows} rows"
    err = abs(patched.item() - plain.item()) / abs(plain.item())
    assert err < TOL_FP32, f"loss moved by {err:.2e}"
    log(f"  LigerForCausalLMLoss on {supervised_after_shift} of {ROWS} rows: loss {err:.1e} PASS")


@gpu_test_main(exact_world_size=1, prefix="fused_loss_supervised_rows", partial_state=False)
def run(ctx) -> dict:
    log(f"Fused loss over supervised rows on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    for dtype, tol in ((torch.float32, TOL_FP32), (torch.bfloat16, TOL_BF16)):
        for num_items_in_batch in (None, NUM_ITEMS):
            record_check(
                checks,
                f"matches_every_row[{dtype},{num_items_in_batch}]",
                lambda dtype=dtype, tol=tol, n=num_items_in_batch: _check_against_every_row(dtype, n, tol),
            )
    record_check(
        checks,
        "causal_lm_loss_runs_supervised_rows_only",
        test_ligers_causal_lm_loss_runs_the_kernel_on_supervised_rows_only,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
