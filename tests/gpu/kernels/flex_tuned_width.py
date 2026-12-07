"""Whether a CUDA device compiles FlexAttention's tuned kernel at head_dim 256."""

import torch


def compiles_tuned_width(device: int = 0) -> bool:
    """Whether the CUDA ``device`` compiles a FlexAttention kernel at head_dim 256: its shared memory per block holds
    the tuned forward's tiles (147,456 bytes), which an sm_120 device's 101,376 do not."""
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin >= 147456
