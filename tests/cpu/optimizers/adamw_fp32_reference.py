"""AdamWBF16's fused step of fp32 parameters against its eager fp32 step. Runs on CUDA and, with
``TRITON_INTERPRET=1`` set before Triton is imported, on CPU."""

import torch

from halo.optimizers.adamw_bf16 import _BLOCKS_PER_PROGRAM, AdamWBF16, _fused_update, _launch_fused, _launch_tables
from tests.common.adamw_bf16_reference import BETAS, EPS, LR

MOMENTS = ("exp_avg", "exp_avg_sq")
# Decayed fp32 tensors under, at and over one block, and one of three programs.
_FP32_SIZES = (1, 1023, 1024, 4099, (2 * _BLOCKS_PER_PROGRAM + 3) * 1024 + 5)


def fp32_step_mismatches(device: str, *, rtol: float = 0.0) -> list[str]:
    """Step fp32 tensors three times through the fused launch and through ``AdamWBF16``'s eager fp32 step, naming
    each output that differs: in any bit at ``rtol`` 0, as CUDA must match, or by more than ``rtol`` of its largest
    value, for the interpreter, whose FMA rounds twice. Gradients span 24 decades, so some squares are subnormal."""
    generator = torch.Generator().manual_seed(2)
    names = [f"p{i}" for i in range(len(_FP32_SIZES))]
    eager_params = [torch.nn.Parameter(torch.randn(n, generator=generator).to(device)) for n in _FP32_SIZES]
    fused_params = [torch.nn.Parameter(p.detach().clone()) for p in eager_params]
    eager = AdamWBF16(
        [{"params": eager_params, "param_names": names}],
        lr=LR,
        betas=BETAS,
        eps=EPS,
        weight_decay=0.1,
        use_triton=False,
    )
    (group,) = eager.param_groups
    states = [{"step": 0, "exp_avg": torch.zeros_like(p), "exp_avg_sq": torch.zeros_like(p)} for p in fused_params]
    mismatches = []
    for step in (1, 2, 3):
        for name, eager_p, fused_p, state in zip(names, eager_params, fused_params, states, strict=True):
            decades = torch.rand(eager_p.shape, generator=generator) * 24.0 - 22.0
            grad = (torch.randn(eager_p.shape, generator=generator) * 10.0**decades).to(device)
            eager_p.grad, fused_p.grad = grad.clone(), grad.clone()
            state["step"] = step
            update = _fused_update(fused_p, name, state, group)
            index, hparams, num_programs = _launch_tables([update])
            _launch_fused([update], index.to(device), hparams.to(device), num_programs, None, None, 1)
        eager.step()
        for name, eager_p, fused_p, state in zip(names, eager_params, fused_params, states, strict=True):
            pairs = {"param": (eager_p, fused_p)} | {key: (eager.state[eager_p][key], state[key]) for key in MOMENTS}
            for role, (expected, got) in pairs.items():
                expected, got = expected.detach(), got.detach()
                if rtol:
                    same = bool(((expected - got).abs() <= rtol * expected.abs().max()).all())
                else:
                    same = torch.equal(expected.view(torch.int32), got.view(torch.int32))
                if not same:
                    mismatches.append(f"step {step} {role}[{name}] ({expected.numel()} elements)")
    return mismatches
