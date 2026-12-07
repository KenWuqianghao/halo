#!/usr/bin/env python
"""``scale_at_experts`` against ``scale[experts]`` on CUDA: forward and gradient bit-identical in bf16 and fp32, in
default and deterministic mode, from a few slots to a hot expert holding thousands; the CPU tier's oracle against
CUDA's accumulating ``index_put``; and a tiny Gemma 4's loss and gradients against upstream's router, with the
kernel's backward run once a router and nothing compiled after the warm-up."""

from unittest import mock

import torch
from transformers.models.gemma4 import modeling_gemma4

from halo.kernels import expert_scale, moe_route_sort
from halo.kernels.expert_scale import scale_at_experts
from halo.models.families.gemma4 import UPSTREAM_ROUTER_FORWARD, apply_gemma4_patches, warm_gemma4_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import TINY_MOE_FAMILIES
from tests.cpu.kernels.expert_scale_reference import (
    BIT_VIEWS,
    CASES,
    Case,
    build_routing,
    build_values,
    cuda_index_order_sum,
    differing,
)

# The kit row's 4,096 tokens a rank and a 16,384-token row with one expert taking 60% of the tokens.
GPU_CASES = (*CASES, Case("gemma4_4096_tokens", 4096, 8, 128), Case("hot_16384_tokens", 16384, 8, 128, 0.6))
_KERNELS = (
    expert_scale._index_order_sum_kernel,
    moe_route_sort._histogram_kernel,
    moe_route_sort._scan_kernel,
    moe_route_sort._place_kernel,
)


def test_the_oracle_matches_cudas_index_put():
    for case in CASES:
        experts = build_routing(case)
        for dtype in BIT_VIEWS:
            values = build_values(tuple(experts.shape), dtype)
            cuda = torch.zeros(case.num_experts, dtype=dtype, device="cuda")
            cuda.index_put_((experts.cuda(),), values.cuda(), accumulate=True)
            count = differing(cuda, cuda_index_order_sum(values, experts, case.num_experts))
            assert count == 0, f"{case.name} {dtype}: {count} experts differ"


def test_the_kernel_matches_indexing_bitwise(deterministic: bool):
    previous = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(deterministic)
    try:
        for case in GPU_CASES:
            experts = build_routing(case).cuda()
            for dtype in BIT_VIEWS:
                grad = build_values(tuple(experts.shape), dtype).cuda()
                scale = torch.rand(case.num_experts, device="cuda").to(dtype)
                results = []
                for index in (scale_at_experts, lambda s, e: s[e]):
                    leaf = torch.nn.Parameter(scale.clone())
                    out = index(leaf, experts)
                    results.append((out, torch.autograd.grad(out, leaf, grad)[0]))
                (ours, ours_grad), (theirs, theirs_grad) = results
                assert theirs_grad.abs().sum() > 0, f"{case.name} {dtype}: empty reference"
                assert differing(ours, theirs) == 0, f"{case.name} {dtype}: forward differs"
                count = differing(ours_grad, theirs_grad)
                assert count == 0, f"{case.name} {dtype}: {count} of {case.num_experts} gradients differ"
    finally:
        torch.use_deterministic_algorithms(previous)


def _binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(kernel.device_caches[device][0]) for kernel in _KERNELS)


def _loss_and_gradients(model, input_ids):
    model.zero_grad(set_to_none=True)
    loss = model(input_ids=input_ids, labels=input_ids).loss
    loss.backward()
    return [loss.detach(), *(p.grad.clone() for p in model.parameters() if p.grad is not None)]


def test_a_tiny_gemma4_keeps_upstreams_bits_and_compiles_nothing_after_the_warm_up():
    apply_gemma4_patches()
    torch.manual_seed(0)
    model = TINY_MOE_FAMILIES["gemma4_text"].build({}).to(device="cuda", dtype=torch.bfloat16)
    for router in (m for m in model.modules() if isinstance(m, modeling_gemma4.Gemma4TextRouter)):
        with torch.no_grad():
            router.per_expert_scale.uniform_(0.5, 1.5)
    input_ids = torch.randint(1, model.config.vocab_size, (2, 300), device="cuda")
    for kernel in _KERNELS:
        kernel.device_caches.clear()
    warm_gemma4_kernels(model)
    warm = _binaries()
    assert warm > 0, "the warm-up compiled nothing"
    kernel_sum = expert_scale.sum_by_expert_in_index_order
    with mock.patch.object(expert_scale, "sum_by_expert_in_index_order", wraps=kernel_sum) as backward:
        ours = _loss_and_gradients(model, input_ids)
    routers = sum(isinstance(m, modeling_gemma4.Gemma4TextRouter) for m in model.modules())
    assert backward.call_count == routers > 0, f"{backward.call_count} kernel backwards for {routers} routers"
    assert _binaries() == warm, f"{_binaries() - warm} binaries compiled after the warm-up"
    with mock.patch.object(modeling_gemma4.Gemma4TextRouter, "forward", UPSTREAM_ROUTER_FORWARD):
        theirs = _loss_and_gradients(model, input_ids)
        again = _loss_and_gradients(model, input_ids)
    assert len(ours) == len(theirs) > 1 and torch.isfinite(theirs[0])
    assert all(differing(a, b) == 0 for a, b in zip(theirs, again, strict=True)), "the reference does not repeat"
    for index, (a, b) in enumerate(zip(ours, theirs, strict=True)):
        assert differing(a, b) == 0, f"tensor {index} differs"


@gpu_test_main(exact_world_size=1, prefix="expert_scale", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "oracle_matches_cuda_index_put", test_the_oracle_matches_cudas_index_put)
    for deterministic in (False, True):
        record_check(
            checks,
            f"kernel_matches_indexing_bitwise[deterministic={deterministic}]",
            lambda: test_the_kernel_matches_indexing_bitwise(deterministic),
        )
    record_check(
        checks,
        "tiny_gemma4_bits_and_no_compile",
        test_a_tiny_gemma4_keeps_upstreams_bits_and_compiles_nothing_after_the_warm_up,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
