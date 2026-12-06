"""Batches of packed rows for the ``sdpa_flex_sliding`` warm-up tests."""

import torch


def train_rows(model: torch.nn.Module, lengths: list[int], rows: int, *, train: bool = True) -> None:
    """A forward over ``rows`` rows of ``lengths`` packed documents, and its backward when ``train``."""
    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(sum(lengths))
    vocab = model.config.get_text_config().vocab_size
    ids = torch.randint(3, vocab, (rows, sum(lengths)), generator=generator).to(device)
    position_ids = torch.cat([torch.arange(n) for n in lengths]).expand(rows, -1).to(device)
    with torch.set_grad_enabled(train):
        out = model(input_ids=ids, position_ids=position_ids, use_cache=False)
    if train:
        hidden = out.logits if hasattr(out, "logits") else out.last_hidden_state
        hidden.float().pow(2).mean().backward()
