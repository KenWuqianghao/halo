"""The index table a multi-tensor Triton launch searches: each program binary-searches the first-program row for the
tensor it works on, so one launch covers tensors of any sizes."""

import triton
import triton.language as tl

# The rows every table starts with: each tensor's first program and its element count.
ROW_FIRST_PROGRAM = tl.constexpr(0)
ROW_NUMEL = tl.constexpr(1)
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
DIVISIBILITY = tl.constexpr(16)


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program works on, its element count and the range ``[first, end)`` of its blocks. The slot
    is binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
