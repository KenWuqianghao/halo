"""The oracle of the expert-scale kernel's backward: CUDA's ``indexing_backward_kernel_stride_1`` add order written out
in fp32 scalars, routings whose experts hold no slot, fewer than a warp, whole passes and passes with a tail, and values
where another add order changes bits."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from halo.kernels.expert_scale import WARP, sum_by_expert_in_index_order

BIT_VIEWS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}


class Case(NamedTuple):
    name: str
    rows: int
    top_k: int
    num_experts: int
    # The share of slots routed to expert 0, the rest uniform; 0 leaves the routing uniform.
    hot_share: float = 0.0


CASES = (
    Case("gemma4_26b_a4b_shape", 512, 8, 128),
    Case("one_hot_expert", 300, 8, 128, hot_share=0.6),
    Case("sparse", 3, 2, 16),
    Case("whole_passes", 64, 2, 4),
    Case("one_row", 1, 8, 128),
)


def build_routing(case: Case, seed: int = 0) -> torch.Tensor:
    """``[rows, top_k]`` int64 ids, distinct within a row as top-k gives them."""
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(case.rows, case.num_experts, generator=generator)
    if case.hot_share:
        hot = torch.rand(case.rows, generator=generator) < case.hot_share
        scores[hot, 0] = 2.0
    return scores.topk(case.top_k, dim=-1).indices


def build_values(shape: tuple[int, ...], dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    """Signed values near 1 and, in a third of the slots, of 2^24, which absorbs a value near 1 in fp32 and cancels
    against its negative, so an expert's sum depends on the add order; zeros of both signs."""
    generator = torch.Generator().manual_seed(seed)
    large = torch.rand(shape, generator=generator) < 1 / 3
    magnitude = torch.where(large, 2.0**24, torch.exp2(torch.randint(-4, 5, shape, generator=generator).float()))
    values = torch.randn(shape, generator=generator).sign() * magnitude * (1 + torch.rand(shape, generator=generator))
    values = torch.where(large, values.sign() * 2.0**24, values).to(dtype)
    flat = values.view(-1)
    flat[::17] = 0.0
    flat[5::17] = -0.0
    return values


def cuda_index_order_sum(values: torch.Tensor, experts: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Per expert, its slots in slot order: lane ``l`` adds slots ``l, l + WARP, ...`` of the whole passes from +0,
    lane ``l`` takes lane ``l + offset`` for offset 16, 8, 4, 2, 1, lane 0 adds the tail one slot at a time, and the
    sum lands on the zero-filled gradient and rounds once to ``values``' dtype."""
    flat_values = values.reshape(-1).float().numpy()
    flat_experts = experts.reshape(-1).numpy()
    out = np.zeros(num_experts, dtype=np.float32)
    for expert in range(num_experts):
        slots = flat_values[flat_experts == expert]
        passes = len(slots) // WARP
        lanes = np.zeros(WARP, dtype=np.float32)
        for i in range(passes):
            lanes = lanes + slots[i * WARP : (i + 1) * WARP]
        offset = WARP // 2
        while offset:
            lanes = np.concatenate([lanes[:offset] + lanes[offset : 2 * offset], lanes[offset:]])
            offset //= 2
        total = lanes[0]
        for value in slots[passes * WARP :]:
            total = np.float32(total + value)
        out[expert] = np.float32(0.0) + total
    return torch.from_numpy(out).to(values.dtype)


def serial_sum(values: torch.Tensor, experts: torch.Tensor, num_experts: int) -> torch.Tensor:
    """The control: every slot of an expert added one by one in slot order, as the CPU's index_put does."""
    flat_values = values.reshape(-1).float().numpy()
    flat_experts = experts.reshape(-1).numpy()
    out = np.zeros(num_experts, dtype=np.float32)
    for value, expert in zip(flat_values, flat_experts, strict=True):
        out[expert] = np.float32(out[expert] + value)
    return torch.from_numpy(out).to(values.dtype)


def differing(a: torch.Tensor, b: torch.Tensor) -> int:
    view = BIT_VIEWS[a.dtype]
    return int((a.cpu().view(view) != b.cpu().view(view)).sum())


def kernel_mismatches(device: str) -> list[str]:
    """Each case in each kernel dtype: the kernel against the oracle, bit for bit."""
    findings = []
    for case in CASES:
        experts = build_routing(case)
        for dtype in BIT_VIEWS:
            values = build_values(tuple(experts.shape), dtype)
            ours = sum_by_expert_in_index_order(values.to(device), experts.to(device), case.num_experts)
            count = differing(ours, cuda_index_order_sum(values, experts, case.num_experts))
            if count:
                findings.append(f"{case.name} {dtype}: {count} of {case.num_experts} experts differ from the oracle")
    return findings


def control_findings() -> list[str]:
    """The data must tell the oracle's order from a serial one in each dtype, or a kernel adding in another order
    would pass."""
    findings = []
    for dtype in BIT_VIEWS:
        told_apart = 0
        for case in CASES:
            experts = build_routing(case)
            values = build_values(tuple(experts.shape), dtype)
            told_apart += differing(
                cuda_index_order_sum(values, experts, case.num_experts), serial_sum(values, experts, case.num_experts)
            )
        if not told_apart:
            findings.append(f"no {dtype} case tells the CUDA add order from a serial one")
    return findings
