#!/usr/bin/env python
"""A composite in a text run on NCCL: with its media marked unfed (``apply_text_run_media``), the bf16 FSDP2 wrap never
gathers the tower and drops the grad-presence agreement, and trains bit for bit as the wrap that keeps the tower in the
embedding's group: same losses, same weights after AdamW steps."""

import copy
import hashlib
from unittest.mock import patch

import torch
import torch.distributed as dist

from halo.distributed import fsdp
from halo.distributed.fsdp import apply_fsdp2_for_dp
from halo.models.introspection.module_tree import embedding_module, media_module_names
from tests.common.composite_rows import composite_model_and_rows
from tests.common.harness import gpu_test_main
from tests.common.rank_log import log

SEED = 42
STEPS = 3
FAMILY = "muse_glimmer"


def _train(model, rows: dict[str, torch.Tensor], towers: tuple[str, ...]) -> dict:
    held = {id(param) for name, param in model.named_parameters() if name.startswith(towers)}
    tower_groups = [
        group
        for group in fsdp.fsdp2_param_groups(model)
        if any(id(fsdp_param.sharded_param) in held for fsdp_param in group.fsdp_params)
    ]
    gathered = False

    def read_tower_groups(*_) -> None:
        nonlocal gathered
        gathered |= any(group.is_unsharded for group in tower_groups)

    embedding_module(model, "input").register_forward_hook(read_tower_groups)
    agreements = 0
    real_all_reduce = dist.all_reduce

    def counting_all_reduce(tensor, *args, **kwargs):
        nonlocal agreements
        agreements += tensor.dtype == torch.uint8
        return real_all_reduce(tensor, *args, **kwargs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True)
    losses = []
    with patch.object(dist, "all_reduce", counting_all_reduce):
        for _ in range(STEPS):
            loss = model(**rows).loss
            loss.backward()
            fsdp.complete_fsdp2_post_backward(fsdp.fsdp2_param_groups(model))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
    fsdp.reshard_fsdp2_modules(model)
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        full = param.detach().full_tensor() if hasattr(param, "full_tensor") else param.detach()
        digest.update(name.encode())
        digest.update(full.float().cpu().numpy().tobytes())
    return {"losses": losses, "gathered": gathered, "agreements": agreements, "digest": digest.hexdigest()}


def run(ctx):
    torch.manual_seed(SEED)
    model, image_row, text_row = composite_model_and_rows(FAMILY)
    model.set_attn_implementation("eager")
    model = model.to(ctx.device, torch.bfloat16)
    rows = {key: value.roll(ctx.rank, dims=-1).to(ctx.device) for key, value in text_row.items()}
    towers = tuple(f"{tower}." for tower in media_module_names(model))
    marked = copy.deepcopy(model)
    fsdp.apply_text_run_media(marked)

    runs = {}
    for kind, run_model in (("kept", model), ("marked", marked)):
        apply_fsdp2_for_dp(run_model, ctx.world_size, compute_dtype=torch.bfloat16, fp32_reduce=False)
        runs[kind] = _train(run_model, rows, towers)
    refused = ""
    try:
        marked(**{key: value.to(ctx.device) for key, value in image_row.items()})
    except RuntimeError as error:
        refused = str(error)

    kept, text_run = runs["kept"], runs["marked"]
    checks = {
        "has_towers": bool(towers),
        "losses_bitwise": kept["losses"] == text_run["losses"],
        "weights_bitwise": kept["digest"] == text_run["digest"],
        "kept_wrap_gathers_the_tower": kept["gathered"],
        "text_run_never_gathers_the_tower": not text_run["gathered"],
        "kept_wrap_agrees": kept["agreements"] > 0,
        "text_run_drops_the_agreement": text_run["agreements"] == 0,
        "tower_forward_refused": "feeds media to no rank" in refused,
    }
    log(f"FSDP2 TEXT-RUN MEDIA ({FAMILY}, world_size={ctx.world_size}): kept {kept} | marked {text_run}")
    return {"checks": checks}


main = gpu_test_main(min_world_size=2, prefix="fsdp2_text_run_media", partial_state=False)(run)

if __name__ == "__main__":
    main()
