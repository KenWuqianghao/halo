"""The grouped LoRA node gives the unfused chain's output and gradients bit for bit (``base + scaling * B(A(dropped))``
through ``halo/kernels/grouped_mm.py``), on the CPU reference of the CUDA-only ``F.grouped_mm``: with a power-of-two
scaling folded off the output-wide tensors, any other scaling, a shared input and frozen adapters."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.grouped_lora import grouped_lora_add, is_power_of_two
from halo.kernels.grouped_mm import grouped_mm
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

# Experts, hidden, intermediate, rank and rows per expert, an empty group among them.
SHAPE = (3, 64, 48, 8, (5, 0, 11))


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _unfused(base, dropped, lora_a, lora_b, offs, scaling):
    return base + scaling * grouped_mm(grouped_mm(dropped, lora_a, offs=offs), lora_b, offs=offs)


def run_projections(add, dtype, scaling, *, projections, dropout, adapters_trainable, shape=SHAPE, device="cpu"):
    """Output and gradients (input, then each adapter) of ``projections`` expert projections that all read one input
    through a frozen base bank plus their adapters, as a GLU's halves do, multiplied together."""
    experts, hidden, intermediate, rank, rows_per_expert = shape
    generator = torch.Generator(device=device).manual_seed(0)

    def leaf(*size, scale=1.0, requires_grad=True):
        values = torch.randn(size, generator=generator, device=device) * scale
        return values.to(dtype).requires_grad_(requires_grad)

    offs = torch.tensor(rows_per_expert, device=device).cumsum(0).to(torch.int32)
    rows = sum(rows_per_expert)
    x = leaf(rows, hidden)
    banks = [leaf(experts, hidden, intermediate, requires_grad=False) for _ in range(projections)]
    adapters = [
        (
            leaf(experts, hidden, rank, scale=0.1, requires_grad=adapters_trainable),
            leaf(experts, rank, intermediate, scale=0.1, requires_grad=adapters_trainable),
        )
        for _ in range(projections)
    ]
    grad_out = leaf(rows, intermediate, requires_grad=False)
    torch.manual_seed(1)
    total = None
    for bank, (lora_a, lora_b) in zip(banks, adapters, strict=True):
        out = add(grouped_mm(x, bank, offs=offs), F.dropout(x, dropout), lora_a, lora_b, offs, scaling)
        total = out if total is None else total * out
    total.backward(grad_out)
    return total.detach(), [x.grad] + [t.grad for pair in adapters for t in pair]


def assert_matches_unfused(dtype, scaling, **kwargs):
    expected, expected_grads = run_projections(_unfused, dtype, scaling, **kwargs)
    got, got_grads = run_projections(grouped_lora_add, dtype, scaling, **kwargs)
    assert torch.equal(got, expected)
    for got_grad, expected_grad in zip(got_grads, expected_grads, strict=True):
        assert (got_grad is None) == (expected_grad is None)
        if got_grad is not None:
            assert got_grad.dtype == expected_grad.dtype and torch.equal(got_grad, expected_grad)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scaling", [2.0, 0.5, 1.0, 1.5, 0.3])
@pytest.mark.parametrize("projections", [1, 2])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_matches_unfused_chain_bitwise(dtype, scaling, projections, dropout):
    assert_matches_unfused(dtype, scaling, projections=projections, dropout=dropout, adapters_trainable=True)


def test_frozen_adapters_still_pass_the_input_gradient():
    assert_matches_unfused(torch.bfloat16, 2.0, projections=1, dropout=0.0, adapters_trainable=False)


def test_is_power_of_two():
    assert is_power_of_two(2.0) and is_power_of_two(0.5) and is_power_of_two(-4.0) and is_power_of_two(1.0)
    assert not is_power_of_two(1.5) and not is_power_of_two(0.3) and not is_power_of_two(3.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
