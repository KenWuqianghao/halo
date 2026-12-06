#!/usr/bin/env python
"""``sum_of_squares`` matches an fp64 reference over mixed dtypes, sizes, alignments and launch counts, and the number
of tensors a launch reads compiles no new binary."""

import torch

from halo.kernels import sum_of_squares as kernel_module
from halo.kernels.sum_of_squares import sum_of_squares
from tests.common.harness import gpu_test_main, record_check

# fp32 accumulation over at most a few million elements per program partial, then fp32 partials summed.
REL_TOL = 1e-5


def _reference(tensors) -> float:
    return sum(float(t.double().square().sum()) for t in tensors)


def _assert_close(tensors) -> None:
    got = sum_of_squares(tensors)
    assert got.dtype == torch.float32 and got.dim() == 0, (got.dtype, got.shape)
    want = _reference(tensors)
    assert abs(got.item() - want) <= REL_TOL * want, (got.item(), want)


def test_mixed_dtypes_and_sizes():
    generator = torch.Generator(device="cuda").manual_seed(0)
    tensors = []
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        for numel in (1, 15, 16, 4095, 4097, 32768, 32769, 1 << 20, (1 << 21) + 3):
            tensors.append(torch.randn(numel, generator=generator, device="cuda", dtype=dtype))
    tensors.append(torch.empty(0, device="cuda", dtype=torch.bfloat16))
    _assert_close(tensors)


def test_misaligned_views():
    """Views that start one element into a buffer take a launch without the alignment hints."""
    generator = torch.Generator(device="cuda").manual_seed(1)
    flat = torch.randn(3 * 4096 + 7, generator=generator, device="cuda", dtype=torch.bfloat16)
    _assert_close([flat[1:4097], flat[4097:8200], flat[3:5]])


def test_more_tensors_than_one_table():
    generator = torch.Generator(device="cuda").manual_seed(2)
    tensors = [torch.randn(17 + i, generator=generator, device="cuda", dtype=torch.bfloat16) for i in range(600)]
    _assert_close(tensors)


def test_non_contiguous_and_cpu_tensors():
    generator = torch.Generator(device="cuda").manual_seed(3)
    strided = torch.randn(64, 33, generator=generator, device="cuda", dtype=torch.bfloat16).t()
    dense = torch.randn(1000, generator=generator, device="cuda", dtype=torch.bfloat16)
    _assert_close([strided, dense])
    _assert_close([torch.randn(100), torch.randn(7)])


def test_one_compile_serves_every_tensor_count():
    kernel = kernel_module._sum_of_squares_kernel
    generator = torch.Generator(device="cuda").manual_seed(4)

    def run(count: int) -> None:
        sum_of_squares([torch.randn(4096, generator=generator, device="cuda", dtype=torch.bfloat16)] * count)

    kernel.device_caches.clear()
    run(2)
    warm = len(kernel.device_caches[torch.cuda.current_device()][0])
    for count in (1, 3, 16, 255, 256):
        run(count)
    assert len(kernel.device_caches[torch.cuda.current_device()][0]) == warm, "a tensor count compiled a new binary"


@gpu_test_main(exact_world_size=1, prefix="sum_of_squares", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "mixed_dtypes_and_sizes", test_mixed_dtypes_and_sizes)
    record_check(checks, "misaligned_views", test_misaligned_views)
    record_check(checks, "more_tensors_than_one_table", test_more_tensors_than_one_table)
    record_check(checks, "non_contiguous_and_cpu_tensors", test_non_contiguous_and_cpu_tensors)
    record_check(checks, "one_compile_serves_every_tensor_count", test_one_compile_serves_every_tensor_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
