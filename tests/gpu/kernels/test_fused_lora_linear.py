#!/usr/bin/env python
"""The one-node LoRA linear gives PEFT's output and gradients bit for bit on CUDA, at a decoder's widths: the GEMMs
and the dropout stream of the device, in bf16 and fp32, under a non-reentrant checkpoint and on a shared input."""

import torch
from torch.utils.checkpoint import checkpoint

from tests.common.harness import gpu_test_main, record_check
from tests.cpu.peft.test_fused_lora_linear import _Block, _SharedInput, assert_matches_peft

RANK, HIDDEN, INTERMEDIATE, ROWS = 64, 2560, 9728, (2, 1024)


def _checkpointed(model, x):
    return checkpoint(model, x, use_reentrant=False)


def test_projection_widths_match_peft(dtype):
    for alpha in (2 * RANK, 3 * RANK // 2):
        for widths in ((HIDDEN, HIDDEN), (HIDDEN, INTERMEDIATE), (INTERMEDIATE, HIDDEN)):
            assert_matches_peft(
                _Block(*widths),
                ["proj"],
                rank=RANK,
                alpha=alpha,
                lora_dropout=0.05,
                dtype=dtype,
                rows=ROWS,
                device="cuda",
                run=_checkpointed,
            )


def test_shared_input_matches_peft(dtype):
    for dropout in (0.0, 0.05):
        assert_matches_peft(
            _SharedInput(HIDDEN),
            ["first", "q", "k", "v"],
            rank=RANK,
            alpha=2 * RANK,
            lora_dropout=dropout,
            dtype=dtype,
            rows=ROWS,
            device="cuda",
        )


@gpu_test_main(exact_world_size=1, prefix="fused_lora_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float32):
        name = str(dtype).removeprefix("torch.")
        record_check(checks, f"projection_widths_{name}", lambda dtype=dtype: test_projection_widths_match_peft(dtype))
        record_check(checks, f"shared_input_{name}", lambda dtype=dtype: test_shared_input_matches_peft(dtype))
    return {"checks": checks}


if __name__ == "__main__":
    run()
