#!/usr/bin/env python
"""``MoEExpertBiasAdd``: the eager ``x + bias[eids]`` bit for bit, written over ``x`` when the dtype allows, and an
atomic-free expert-bias gradient, each expert's run of sorted rows summed in fp32, in place of the ``index_add_`` that
serializes under eids duplication (~12% of the step)."""

import torch

from halo.kernels import moe_permute
from halo.kernels.moe_permute import MoEExpertBiasAdd
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

E, DIM, N = 32, 256, 512


def _case(dtype, device="cuda", empty_expert=None):
    """``eids`` sorted, as the real dispatch hands them and the backward requires."""
    g = torch.Generator(device=device).manual_seed(0)
    eids = torch.randint(0, E, (N,), generator=g, device=device)
    if empty_expert is not None:
        eids = eids[eids != empty_expert]  # Guarantees one expert receives no tokens.
    eids = eids.sort().values
    bias = torch.randn(E, DIM, generator=g, device=device, dtype=dtype)
    grad = torch.randn(eids.shape[0], DIM, generator=g, device=device, dtype=dtype)
    return bias, eids, grad


def _fp64_bias_grad(eids, grad):
    """The fp64 sum of each expert's rows, and the fp32 rounding bound of a sum of that many."""
    want = torch.zeros(E, DIM, device=grad.device, dtype=torch.float64).index_add_(0, eids, grad.double())
    magnitude = torch.zeros_like(want).index_add_(0, eids, grad.double().abs())
    return want, eids.numel() * 2**-24 * magnitude


def _reference_bias_grad(bias, eids, grad):
    b = bias.clone().requires_grad_(True)
    (b.index_select(0, eids) * grad).sum().backward()
    return b.grad


def _fix_bias_grad(bias, eids, grad):
    b = bias.clone().requires_grad_(True)
    x = torch.zeros(eids.shape[0], DIM, device=eids.device, dtype=bias.dtype, requires_grad=True)
    (MoEExpertBiasAdd.apply(x * 1, b, eids) * grad).sum().backward()
    assert torch.equal(x.grad, grad), "the gradient of x is not grad_out"
    return b.grad


def test_forward_matches_the_eager_add_in_place():
    bias, eids, _ = _case(torch.bfloat16)
    x = torch.randn(eids.shape[0], DIM, device=eids.device, dtype=torch.bfloat16)
    want, before = x + bias.index_select(0, eids), x.data_ptr()
    out = MoEExpertBiasAdd.apply(x, bias, eids)
    assert torch.equal(out, want)  # Byte-identical to the eager add.
    assert out.data_ptr() == before and torch.equal(x, want), "a same-dtype add must write over x"


def test_fp32_bias_promotes_like_the_eager_add():
    """An fp32 master bias under ``fp32_experts`` makes the sum fp32, so x keeps its values."""
    bias, eids, _ = _case(torch.float32)
    x = torch.randn(eids.shape[0], DIM, device=eids.device, dtype=torch.bfloat16)
    kept = x.clone()
    out = MoEExpertBiasAdd.apply(x, bias, eids)
    assert out.dtype == torch.float32 and torch.equal(out, x + bias.index_select(0, eids))
    assert torch.equal(x, kept)


def test_bias_grad_matches_reference_fp32():
    bias, eids, grad = _case(torch.float32)
    (want, rounding), fix = _fp64_bias_grad(eids, grad), _fix_bias_grad(bias, eids, grad)
    assert bool(((fix.double() - want).abs() <= rounding).all()), (
        f"fp32 bias-grad error {max_abs_rel_err(fix, want):.2e}"
    )
    assert torch.equal(fix, _fix_bias_grad(bias, eids, grad)), "two runs of the bias gradient differ"


def test_bias_grad_matches_reference_bf16():
    bias, eids, grad = _case(torch.bfloat16)
    ref, fix = _reference_bias_grad(bias, eids, grad), _fix_bias_grad(bias, eids, grad)
    rel = max_abs_rel_err(fix, ref)
    assert rel < 5e-2, f"bf16 bias-grad rel error {rel:.2e} exceeds accumulation tolerance"


def test_bias_grad_rounds_the_fp32_sum_once():
    """Thousands of rows per expert at gpt-oss's width: the bf16 gradient is the fp32 sum rounded once to bf16."""
    g = torch.Generator(device="cuda").manual_seed(1)
    width, rows = 2880, 40_000
    eids = torch.randint(0, E, (rows,), generator=g, device="cuda").sort().values
    grad = torch.randn(rows, width, generator=g, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(E, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x = torch.zeros(rows, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    MoEExpertBiasAdd.apply(x * 1, bias, eids).backward(grad)
    want = torch.zeros(E, width, device="cuda", dtype=torch.float64).index_add_(0, eids, grad.double())
    magnitude = torch.zeros_like(want).index_add_(0, eids, grad.double().abs())
    bound = rows * 2**-24 * magnitude + 2**-8 * want.abs()
    assert bool(((bias.grad.double() - want).abs() <= bound).all()), max_abs_rel_err(bias.grad, want)


def test_one_compile_serves_every_row_count():
    """The receive's row count changes every step and must select no new binary."""
    kernel = moe_permute._expert_bias_grad_kernel
    bias = torch.zeros(E, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    def run(rows: int) -> None:
        eids = torch.arange(rows, device="cuda") % E
        x = torch.zeros(rows, DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        MoEExpertBiasAdd.apply(x * 1, bias, eids.sort().values).sum().backward()

    kernel.device_caches.clear()
    run(64)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for rows in (1, 3, 17, 4096, 81_823):
        run(rows)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a row count compiled a new binary"


def test_empty_expert_gets_zero_grad():
    empty = 7
    bias, eids, grad = _case(torch.float32, empty_expert=empty)
    assert (eids == empty).sum() == 0
    fix = _fix_bias_grad(bias, eids, grad)
    assert fix[empty].abs().max().item() == 0.0


@gpu_test_main(prefix="gptoss_expert_bias_grad", partial_state=False)
def run(ctx):
    checks: dict[str, bool] = {}
    record_check(checks, "forward_matches_the_eager_add_in_place", test_forward_matches_the_eager_add_in_place)
    record_check(checks, "fp32_bias_promotes_like_the_eager_add", test_fp32_bias_promotes_like_the_eager_add)
    record_check(checks, "bias_grad_matches_reference_fp32", test_bias_grad_matches_reference_fp32)
    record_check(checks, "bias_grad_matches_reference_bf16", test_bias_grad_matches_reference_bf16)
    record_check(checks, "bias_grad_rounds_the_fp32_sum_once", test_bias_grad_rounds_the_fp32_sum_once)
    record_check(checks, "one_compile_serves_every_row_count", test_one_compile_serves_every_row_count)
    record_check(checks, "empty_expert_gets_zero_grad", test_empty_expert_gets_zero_grad)
    return {"checks": checks}


if __name__ == "__main__":
    run()
