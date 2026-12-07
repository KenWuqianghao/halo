"""A per-expert vector indexed at the routing's top-k ids, whose backward gives the bits of CUDA's accumulating
``index_put`` (``indexing_backward_kernel_stride_1``) without its latency-bound duplicate count: Halo's counting sort
groups the slots by expert, then one program per expert adds them in that kernel's order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.moe_route_sort import sort_routing_by_expert

# The lanes the stock kernel spreads an expert's slots over: C10_WARP_SIZE on CUDA.
WARP = 32
# The scale dtypes the warm-up compiles for: a bf16 run, whose masters may be fp32, and an fp32 one.
KERNEL_DTYPES = (torch.bfloat16, torch.float32)


@triton.jit
def _halve(x, HALF: tl.constexpr):
    # Lane l takes lane l + HALF, as one WARP_SHFL_DOWN step of the stock reduction.
    return tl.sum(tl.reshape(x, (2, HALF)), axis=0)


@triton.jit
def _index_order_sum_kernel(sorted_ptr, ends_ptr, out_ptr, WARP: tl.constexpr):
    # fp32 accumulators start at +0, so no sum is ever -0 and the masked adds of +0 below change no bit.
    expert = tl.program_id(0)
    end = tl.load(ends_ptr + expert).to(tl.int64)
    start = tl.load(ends_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    passes = (end - start) // WARP
    lane = tl.arange(0, WARP)
    acc = tl.zeros((WARP,), dtype=tl.float32)
    for i in range(passes):
        acc += tl.load(sorted_ptr + start + i * WARP + lane).to(tl.float32)
    total = _halve(_halve(_halve(_halve(_halve(acc, 16), 8), 4), 2), 1)
    tail = start + passes * WARP
    for j in tl.static_range(WARP - 1):
        total += tl.load(sorted_ptr + tail + j, mask=tail + j < end, other=0.0).to(tl.float32)
    tl.store(out_ptr + expert + tl.arange(0, 1), total)


def sum_by_expert_in_index_order(values: torch.Tensor, experts: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``out[e]``, the sum of ``values`` over the slots ``experts`` routes to ``e``, in ``values``' dtype with the
    bits ``torch.zeros(num_experts).index_put_((experts,), values, accumulate=True)`` gives on CUDA: per expert, lane
    ``l`` of 32 adds slots ``l, l + 32, ...`` of its full passes in fp32, the lanes fold as a warp shuffle-down, and
    the remaining slots follow one by one. ``experts`` is ``[rows, top_k]`` and ``values`` its shape; an id outside
    ``[0, num_experts)`` trips the sort's device-side assert."""
    _, sorted_values, _, ends, _ = sort_routing_by_expert(experts, values, num_experts, None)
    sums = torch.empty(num_experts, dtype=torch.float32, device=values.device)
    _index_order_sum_kernel[(num_experts,)](sorted_values, ends, sums, WARP=WARP)
    # torch's cast rounds to nearest even, as the stock kernel's static_cast does.
    return sums.to(values.dtype)


class _ScaleAtExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scale: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(experts)
        ctx.num_experts = scale.shape[0]
        return scale[experts]

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (experts,) = ctx.saved_tensors
        return sum_by_expert_in_index_order(grad.contiguous(), experts, ctx.num_experts), None


def scale_at_experts(scale: torch.Tensor, experts: torch.Tensor) -> torch.Tensor:
    """``scale[experts]`` for a 1-D ``scale`` and ``[rows, top_k]`` ids, its gradient bit-identical to the indexing's.
    A plain CUDA tensor or parameter of a warmed dtype takes the kernel; a CPU tensor or a DTensor (a subclass, matched
    by exact type) indexes."""
    plain = type(scale) in (torch.Tensor, torch.nn.Parameter) and type(experts) is torch.Tensor
    runs_kernel = plain and scale.is_cuda and scale.dtype in KERNEL_DTYPES
    if not (runs_kernel and experts.dim() == 2):
        return scale[experts]
    return _ScaleAtExperts.apply(scale, experts)


def warm_expert_scale_kernels(num_experts: int, top_k: int, device: torch.device) -> None:
    """Index and differentiate one synthetic row in each kernel dtype, as a parameter; the kernels specialize on no row
    count, so that covers every batch."""
    experts = torch.arange(top_k, device=device).unsqueeze(0) % num_experts
    for dtype in KERNEL_DTYPES:
        scale = torch.nn.Parameter(torch.ones(num_experts, dtype=dtype, device=device))
        torch.autograd.grad(scale_at_experts(scale, experts).sum(), scale)
