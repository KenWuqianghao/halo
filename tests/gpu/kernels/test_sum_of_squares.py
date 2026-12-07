#!/usr/bin/env python
"""``sum_of_squares`` matches an fp64 reference over mixed dtypes, sizes, alignments and launch counts, the number
of tensors a launch reads compiles no new binary, and after the load-time warm-up no launch compiles one."""

import logging

import torch

from halo.kernels import sum_of_squares as kernel_module
from halo.kernels.sum_of_squares import sum_of_squares, warm_sum_of_squares_kernels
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


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def test_warm_up_covers_every_launch():
    """Each warmed dtype compiles its four variants, and no later launch compiles another: not at either divisibility
    or alignment, and not where earlier launches of the step leave the launch's table and partials at an odd offset.
    A dtype left out of the warm-up warns at its first launch."""
    kernel = kernel_module._sum_of_squares_kernel
    device = torch.device("cuda", torch.cuda.current_device())
    dtypes = (torch.bfloat16, torch.float16, torch.float32)
    kernel.device_caches.clear()
    kernel_module._compiled_variants.clear()
    warm_sum_of_squares_kernels(device, dtypes)
    binaries = len(kernel.device_caches[device.index][0])
    assert binaries == 4 * len(dtypes), f"the warm-up compiled {binaries} binaries for {len(dtypes)} dtypes"
    warmed = set(kernel_module._compiled_variants)

    generator = torch.Generator(device="cuda").manual_seed(5)
    # 1, 3 and 5 tensors a launch put the later launches' tables at odd int64 offsets and their partials at offsets
    # off a multiple of four; 300 splits a launch across two tables.
    for count in (1, 2, 3, 5, 300):
        tensors = []
        for dtype in dtypes:
            buffer = torch.randn(count * 4200, generator=generator, device="cuda", dtype=dtype)
            for start in (0, 1):
                for numel in (4096, 4100):
                    tensors += [buffer[start + i * 4200 :][:numel] for i in range(count)]
        _assert_close(tensors)
        assert len(kernel.device_caches[device.index][0]) == binaries, f"{count} tensors a launch compiled a binary"
        assert kernel_module._compiled_variants == warmed, kernel_module._compiled_variants - warmed

    records = _Records()
    kernel_module.logger.addHandler(records)
    try:
        sum_of_squares([torch.ones(16, device="cuda", dtype=torch.float64)])
        sum_of_squares([torch.ones(16, device="cuda", dtype=torch.float64)])
    finally:
        kernel_module.logger.removeHandler(records)
    assert len(records.messages) == 1 and "load-time warm-up did not cover" in records.messages[0], records.messages


@gpu_test_main(exact_world_size=1, prefix="sum_of_squares", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "mixed_dtypes_and_sizes", test_mixed_dtypes_and_sizes)
    record_check(checks, "misaligned_views", test_misaligned_views)
    record_check(checks, "more_tensors_than_one_table", test_more_tensors_than_one_table)
    record_check(checks, "non_contiguous_and_cpu_tensors", test_non_contiguous_and_cpu_tensors)
    record_check(checks, "one_compile_serves_every_tensor_count", test_one_compile_serves_every_tensor_count)
    record_check(checks, "warm_up_covers_every_launch", test_warm_up_covers_every_launch)
    return {"checks": checks}


if __name__ == "__main__":
    run()
