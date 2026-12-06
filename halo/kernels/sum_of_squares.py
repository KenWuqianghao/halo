"""The sum of squares over many tensors in one Triton launch per dtype and alignment: the L2 norm a gradient clip
reads, at memory bandwidth where ``torch._foreach_norm`` reads a large tensor at about a third of it."""

from collections import defaultdict
from collections.abc import Sequence

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.kernels.tensor_table import DIVISIBILITY, ROW_FIRST_PROGRAM, ROW_NUMEL, program_blocks

# The row after tensor_table's two: each tensor's element offset from the launch's first tensor.
_ROW_OFFSET = tl.constexpr(2)
_INDEX_ROWS = _ROW_OFFSET.value + 1
# Every launch searches a table of this size, so how many tensors a launch reads selects no new variant.
_TABLE_SIZE = 256
_BLOCK_SIZE = 4096
_BLOCKS_PER_PROGRAM = 8
_NUM_WARPS = 8


@triton.jit(do_not_specialize=["num_tensors"])
def _sum_of_squares_kernel(
    base,
    index_table,
    partials,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One fp32 partial sum of squares per program, over its blocks of one tensor."""
    tensor, n_elements, first_block, end_block = program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    offset = tl.load(index_table + _ROW_OFFSET * num_tensors + tensor)
    if ALIGNED:
        offset = tl.multiple_of(offset, DIVISIBILITY // base.dtype.element_ty.itemsize)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(base + offset + offsets, mask=offsets < n_elements, other=0.0).to(tl.float32)
        acc += values * values
    tl.store(partials + tl.program_id(0), tl.sum(acc, axis=0))


def _launch_key(tensor: Tensor) -> tuple:
    """A launch shares one dtype and one pair of divisibility flags, the element count's and the start's."""
    divisor = DIVISIBILITY.value
    return tensor.dtype, tensor.numel() % divisor == 0, tensor.data_ptr() % divisor == 0


def _index_table(tensors: Sequence[Tensor]) -> tuple[list[list[int]], int]:
    """The int64 rows of one launch and its program count. Each tensor's offset counts elements from the first's start,
    which the launch takes as its base pointer."""
    base, size = tensors[0].data_ptr(), tensors[0].element_size()
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    num_programs = 0
    for tensor in tensors:
        rows[ROW_FIRST_PROGRAM].append(num_programs)
        rows[ROW_NUMEL].append(tensor.numel())
        rows[_ROW_OFFSET].append((tensor.data_ptr() - base) // size)
        num_programs += triton.cdiv(tensor.numel(), per_program)
    return rows, num_programs


def sum_of_squares(tensors: Sequence[Tensor]) -> Tensor:
    """``sum(t.square().sum() for t in tensors)``, 0-dim fp32, every element squared and summed in fp32. Non-empty
    contiguous CUDA tensors take the fused launches, any other tensor ``torch._foreach_norm``. Empty ``tensors`` is
    refused, as the result has no device."""
    if not tensors:
        raise ValueError("sum_of_squares needs at least one tensor to place its result")
    device = tensors[0].device
    launches: dict[tuple, list[Tensor]] = defaultdict(list)
    others: list[Tensor] = []
    for tensor in tensors:
        if not tensor.numel():
            continue
        if tensor.is_cuda and tensor.is_contiguous() and tensor.device == device:
            launches[_launch_key(tensor)].append(tensor)
        else:
            others.append(tensor)
    groups = [group[i : i + _TABLE_SIZE] for group in launches.values() for i in range(0, len(group), _TABLE_SIZE)]
    tables = [_index_table(group) for group in groups]
    total = torch.zeros((), dtype=torch.float32, device=device)
    if groups:
        # One table for every launch; pinned, so the copy does not synchronize the stream.
        flat = torch.tensor([value for rows, _ in tables for row in rows for value in row], dtype=torch.int64)
        flat = flat.pin_memory().to(device, non_blocking=True)
        partials = torch.empty(sum(count for _, count in tables), dtype=torch.float32, device=device)
        table_start = program_start = 0
        for group, (_, num_programs) in zip(groups, tables, strict=True):
            _, numel_divisible, aligned = _launch_key(group[0])
            _sum_of_squares_kernel[(num_programs,)](
                group[0],
                flat[table_start:],
                partials[program_start:],
                len(group),
                NUMEL_DIVISIBLE=numel_divisible,
                ALIGNED=aligned,
                TABLE_SIZE=_TABLE_SIZE,
                BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
                BLOCK_SIZE=_BLOCK_SIZE,
                num_warps=_NUM_WARPS,
            )
            table_start += _INDEX_ROWS * len(group)
            program_start += num_programs
        total = partials.sum()
    if others:
        norms = torch._foreach_norm(others, dtype=torch.float32)
        total = total + torch.stack([norm.to(device) for norm in norms]).square().sum()
    return total
