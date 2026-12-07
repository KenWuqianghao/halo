#!/usr/bin/env python
"""The grouped LoRA node gives the unfused chain's output and gradients bit for bit on CUDA's grouped GEMM, at
Nemotron 3.5 Lightning's expert widths and rank: both projections, a power-of-two and another scaling, dropout on and
off, an empty expert group and two projections sharing one input."""

import torch

from tests.common.harness import gpu_test_main, record_check
from tests.cpu.kernels.test_grouped_lora import assert_matches_unfused

# 16 experts per rank at ep8, hidden 2688, expert width 1856, r32; uneven receives with one empty expert.
_ROWS_PER_EXPERT = (0, 1, 129, 700, 3001, *([257] * 11))
_UP = (16, 2688, 1856, 32, _ROWS_PER_EXPERT)
_DOWN = (16, 1856, 2688, 32, _ROWS_PER_EXPERT)


def test_widths_match_unfused(dtype: torch.dtype) -> None:
    for shape in (_UP, _DOWN):
        for scaling in (2.0, 1.5):
            for dropout in (0.0, 0.05):
                assert_matches_unfused(
                    dtype,
                    scaling,
                    projections=1,
                    dropout=dropout,
                    adapters_trainable=True,
                    shape=shape,
                    device="cuda",
                )


def test_shared_input_matches_unfused(dtype: torch.dtype) -> None:
    assert_matches_unfused(dtype, 2.0, projections=2, dropout=0.05, adapters_trainable=True, shape=_UP, device="cuda")


@gpu_test_main(exact_world_size=1, prefix="grouped_lora", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    # The expert compute runs its adapters at the activation dtype, bf16.
    record_check(checks, "widths_bf16", lambda: test_widths_match_unfused(torch.bfloat16))
    record_check(checks, "shared_input_bf16", lambda: test_shared_input_matches_unfused(torch.bfloat16))
    return {"checks": checks}


if __name__ == "__main__":
    run()
