#!/usr/bin/env python
"""Compare the Hopper chunk backward with the FP32 arithmetic of Halo's torch reference."""

import torch
from fla.ops.common.chunk_o import chunk_bwd_dqkwg

from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch, uses_torch_gated_backward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _check(device, packed, v_first, strided=False):
    # Partial chunks on either side of an empty segment expose reads from a neighbouring document.
    batch, length, chunks = (1, 202, 5) if packed else (2, 101, 2)
    heads, value_heads, width = 2, 4, 128
    gen = torch.Generator(device=device).manual_seed(31)

    def sample(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, generator=gen, device=device, dtype=dtype)

    call = {name: sample(batch, length, heads, width) for name in ("q", "k")}
    call.update({name: sample(batch, length, value_heads, width) for name in ("v", "do", "dv", "w")})
    call.update({name: sample(batch, chunks, value_heads, width, width, dtype=torch.float32) for name in ("h", "dh")})
    call.update(g=-sample(batch, length, value_heads, dtype=torch.float32).abs().cumsum(1), scale=0.11)
    call["state_v_first"] = v_first
    if packed:
        call["cu_seqlens"] = torch.tensor([0, 7, 7, 140, 202], dtype=torch.int32, device=device)
    if strided:
        # Metadata views carry padding between entries, while the kernels read flat arrays.
        call["cu_seqlens"] = call["cu_seqlens"].repeat_interleave(2)[::2]
        indices = torch.tensor([[0, 0], [2, 0], [2, 1], [2, 2], [3, 0]], dtype=torch.int32, device=device)
        call["chunk_indices"] = indices.repeat_interleave(2, dim=1)[:, ::2]
    expected = chunk_bwd_dqkwg_torch(**call)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
        got = chunk_bwd_dqkwg(**call)
    assert any("_gated_state_bwd" in event.name for event in profile.events()), "Hopper Triton path did not run"
    for name, actual, reference in zip(("dq", "dk", "dw", "dg"), got, expected, strict=True):
        assert actual.dtype == reference.dtype and actual.shape == reference.shape
        delta = (actual.float() - reference.float()).norm() / reference.float().norm()
        log(f"{name} relative L2 {float(delta):.6g}")
        assert delta < (3e-5 if name == "dg" else 1e-3), f"{name} relative L2 {delta}"
        torch.testing.assert_close(actual, reference, rtol=0.016, atol=0.008)


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="test_gdn_bwd_hopper")
def run(ctx):
    checks = {}
    if uses_torch_gated_backward():
        apply_fla_launch_options()
        for packed, v_first in ((False, False), (True, True)):
            record_check(checks, f"packed_{packed}_v_first_{v_first}", lambda: _check(ctx.device, packed, v_first))
        record_check(checks, "strided_packed_metadata", lambda: _check(ctx.device, True, False, strided=True))
    return {"checks": checks}


if __name__ == "__main__":
    run()
