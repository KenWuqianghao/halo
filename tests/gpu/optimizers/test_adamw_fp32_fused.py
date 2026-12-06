#!/usr/bin/env python
"""AdamWBF16's fused step of fp32 parameters writes the bits of its eager fp32 step on CUDA: single launches, the
optimizer under a clip scale, a gradient divisor and the skip flag, and FSDP2 shards."""

import functools

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import fully_shard

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.dtensor import to_local
from tests.common.device_step_skip import device_skip_mismatches
from tests.common.harness import gpu_test_main, record_check
from tests.cpu.optimizers.adamw_fp32_reference import MOMENTS, fp32_step_mismatches

# (shape, group, gradient offset in a shared buffer): group 0 decays, group 1 does not and runs at its own lr and
# betas. An offset of 1 starts the gradient off the 16-byte boundary, as an FSDP2 reduce-scatter view can.
_SHAPES = (
    ((4099,), 0, 0),
    ((33, 65), 0, 1),
    ((1,), 1, 0),
    ((0,), 1, 0),
    ((1024,), 1, 1),
    ((3, 1031), 0, 0),
    ((70000,), 1, 0),
    ((16, 4096), 0, 0),
)
# Its grad is absent on odd steps.
_INTERMITTENT = 4
_SCALED_STEPS = {2, 5}
_DIVIDED_STEPS = {3, 5}
_DIVIDED = (0, 6)
_FLAGGED_STEPS = {4, 5}
_STEPS = 6
_TIMING_ELEMENTS = 1 << 26
_TIMING_STEPS = 5


def _optimizers(params_by_tier: list[list[nn.Parameter]]) -> list[AdamWBF16]:
    """The fused optimizer over the first parameter list and the eager one over the second."""
    optimizers = []
    for params, use_triton in zip(params_by_tier, (True, False), strict=True):
        members = [[i for i, (_, g, _) in enumerate(_SHAPES) if g == group] for group in (0, 1)]
        groups = [
            {"params": [params[i] for i in members[0]], "param_names": [f"p{i}" for i in members[0]]},
            {
                "params": [params[i] for i in members[1]],
                "param_names": [f"p{i}" for i in members[1]],
                "weight_decay": 0.0,
                "lr": 3e-3,
                "betas": (0.8, 0.99),
            },
        ]
        optimizers.append(AdamWBF16(groups, lr=1e-2, weight_decay=0.1, use_triton=use_triton))
    return optimizers


def _bit_mismatches(fused: AdamWBF16, eager: AdamWBF16, params_f, params_e, label: str) -> list[str]:
    found = []
    for i, (pf, pe) in enumerate(zip(params_f, params_e, strict=True)):
        pairs = {"param": (pf, pe)} | {key: (fused.state[pf][key], eager.state[pe][key]) for key in MOMENTS}
        for role, (got, expected) in pairs.items():
            got, expected = to_local(got.detach()), to_local(expected.detach())
            if not torch.equal(got.view(torch.int32), expected.view(torch.int32)):
                found.append(f"{label} {role}[{i}]")
        if fused.state[pf]["step"] != eager.state[pe]["step"]:
            found.append(f"{label} step[{i}]")
    return found


def test_fused_launch_matches_eager_step():
    mismatches = fp32_step_mismatches("cuda")
    assert not mismatches, mismatches


def test_step_matches_eager_optimizer():
    generator = torch.Generator(device="cuda").manual_seed(0)
    initial = [torch.randn(shape, generator=generator, device="cuda") * 0.02 for shape, _, _ in _SHAPES]
    params_f, params_e = ([nn.Parameter(t.clone()) for t in initial] for _ in range(2))
    fused, eager = _optimizers([params_f, params_e])
    for step in range(1, _STEPS + 1):
        for i, (shape, _, offset) in enumerate(_SHAPES):
            n = torch.Size(shape).numel()
            decades = torch.rand(n, generator=generator, device="cuda") * 24.0 - 22.0
            grad = torch.randn(n, generator=generator, device="cuda") * 10.0**decades
            absent = i == _INTERMITTENT and step % 2
            for p in (params_f[i], params_e[i]):
                buffer = torch.empty(n + offset, device="cuda")
                buffer[offset:] = grad
                p.grad = None if absent else buffer[offset:].view(shape)
        for optimizer, params in ((fused, params_f), (eager, params_e)):
            if step in _SCALED_STEPS:
                optimizer.defer_grad_scale(torch.tensor(0.3, device="cuda"))
            if step in _DIVIDED_STEPS:
                optimizer.defer_grad_divisor([params[i] for i in _DIVIDED], 4)
            if step in _FLAGGED_STEPS:
                optimizer.skip_next_step_if(torch.tensor(False, device="cuda"))
            optimizer.step()
            if step in _FLAGGED_STEPS:
                optimizer.settle_step(skipped=False)
        found = _bit_mismatches(fused, eager, params_f, params_e, f"step {step}")
        assert not found, found
    moved = [not torch.equal(p.detach(), p0) for p, p0 in zip(params_f, initial, strict=True) if p.numel()]
    assert all(moved), f"a param never moved, so its equality proves nothing: {moved}"


def _fp32_builder(use_triton: bool):
    def build():
        generator = torch.Generator().manual_seed(0)
        params = [nn.Parameter(torch.randn(shape, generator=generator).cuda()) for shape in ((40, 24), (8,), (2049,))]
        optimizer_cls = functools.partial(AdamWBF16, use_triton=use_triton)
        return params, optimizer_cls([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2, weight_decay=0.1)

    return build


def test_device_skip_writes_nothing():
    """Finite flagged steps equal the eager unflagged ones; a skipped step leaves weights and moments as they were."""
    mismatches = device_skip_mismatches(_fp32_builder(use_triton=False), _fp32_builder(use_triton=True))
    assert not mismatches, mismatches


class _Shards(nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(7)
        self.wide = nn.Parameter(torch.randn(64, 33, generator=generator))
        self.uneven = nn.Parameter(torch.randn(3, 5, generator=generator))
        self.bias = nn.Parameter(torch.randn(7, generator=generator))

    def forward(self, coefficients: list[torch.Tensor]) -> torch.Tensor:
        """A loss whose gradient for each param is its coefficient."""
        return sum((p * c).sum() for p, c in zip(self.parameters(), coefficients, strict=True))


def test_fsdp2_shards_match():
    models = [_Shards().cuda(), _Shards().cuda()]
    for model in models:
        fully_shard(model)
    fused = AdamWBF16(models[0].named_parameters(), lr=1e-2, weight_decay=0.1)
    eager = AdamWBF16(models[1].named_parameters(), lr=1e-2, weight_decay=0.1, use_triton=False)
    params_f, params_e = list(models[0].parameters()), list(models[1].parameters())
    found = []
    for step in range(1, 5):
        generator = torch.Generator(device="cuda").manual_seed(step)
        coefficients = [torch.randn(p.shape, generator=generator, device="cuda") for p in params_f]
        for model, optimizer in zip(models, (fused, eager), strict=True):
            optimizer.zero_grad()
            model(coefficients).backward()
            optimizer.step()
        found += _bit_mismatches(fused, eager, params_f, params_e, f"rank {dist.get_rank()} step {step}")
    verdict = torch.tensor([0 if found else 1], device="cuda")
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN)
    assert verdict.item() == 1, found or "another rank's shards diverged"


def _gpu_ms_per_step(use_triton: bool) -> float:
    p = nn.Parameter(torch.randn(_TIMING_ELEMENTS, device="cuda"))
    p.grad = torch.randn_like(p)
    optimizer = AdamWBF16([("w", p)], lr=1e-3, weight_decay=0.0, use_triton=use_triton)
    optimizer.step()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(_TIMING_STEPS):
        optimizer.step()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / _TIMING_STEPS


@gpu_test_main(prefix="adamw_fp32_fused", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fused_launch_matches_eager_step", test_fused_launch_matches_eager_step)
    record_check(checks, "step_matches_eager_optimizer", test_step_matches_eager_optimizer)
    record_check(checks, "device_skip_writes_nothing", test_device_skip_writes_nothing)
    record_check(checks, "fsdp2_shards_match", test_fsdp2_shards_match)
    metrics = {
        "gpu_ms_per_step_fused": _gpu_ms_per_step(use_triton=True),
        "gpu_ms_per_step_eager": _gpu_ms_per_step(use_triton=False),
    }
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
