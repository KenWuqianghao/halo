#!/usr/bin/env python
"""A composite in a text run, on real gloo: with its media marked unfed (``apply_text_run_media``), the FSDP2 wrap
shards each tower and projector as a group of its own that never gathers and drops the grad-presence agreement, and
trains bit for bit as the wrap that keeps them in the embedding's group. A forward through a marked tower raises."""

import copy
import datetime
import hashlib
import json
import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy

from halo.distributed import fsdp
from halo.distributed.fsdp import IdentityParamSet
from halo.entrypoints.data_setup import apply_vision_options
from halo.models.introspection.module_tree import embedding_module, media_module_names
from tests.common.composite_rows import COMPOSITE_FAMILIES, composite_model_and_rows
from tests.common.gloo import run_gloo_ranks

PG_TIMEOUT = datetime.timedelta(seconds=60)
STEPS = 2
LR = 0.1
# A tower under model.model, a tower at the root beside language_model (Llama 4), towers and projectors a processor
# family names its own way, and the release this lane measures.
FAMILIES = ("qwen3_vl", "qwen3_5", "gemma4", "llama4", "minimax_m3_vl", "muse_glimmer")


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor


def _tower_groups(model, towers: tuple[str, ...]) -> list:
    held = {id(param) for name, param in model.named_parameters() if name.startswith(towers)}
    return [
        group
        for group in fsdp.fsdp2_param_groups(model)
        if any(id(fsdp_param.sharded_param) in held for fsdp_param in group.fsdp_params)
    ]


def _train(model, rows: dict[str, torch.Tensor], towers: tuple[str, ...]) -> dict:
    """``STEPS`` SGD steps on this rank's text row: the losses, whether a tower's group gathered, how many agreements
    ran, and a digest of every parameter after the last step."""
    agreements = 0
    real_all_reduce = dist.all_reduce

    def counting_all_reduce(tensor, *args, **kwargs):
        nonlocal agreements
        agreements += tensor.dtype == torch.uint8
        return real_all_reduce(tensor, *args, **kwargs)

    # Read while sharded: a forward registers the unsharded parameters under the same names.
    tower_groups = _tower_groups(model, towers)
    gathered = False

    def read_tower_groups(*_) -> None:
        # The embedding's group is gathered here under ZeRO-3 too, which reshards it after its forward.
        nonlocal gathered
        gathered |= any(group.is_unsharded for group in tower_groups)

    embedding_module(model, "input").register_forward_hook(read_tower_groups)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    losses = []
    with patch.object(dist, "all_reduce", counting_all_reduce):
        for _ in range(STEPS):
            loss = model(**rows).loss
            loss.backward()
            fsdp.complete_fsdp2_post_backward(fsdp.fsdp2_param_groups(model))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item().hex())
    fsdp.reshard_fsdp2_modules(model)
    digest = hashlib.sha256()
    for name, param in model.named_parameters():
        digest.update(name.encode())
        digest.update(_full(param.detach()).contiguous().numpy().tobytes())
    return {"losses": losses, "gathered": gathered, "agreements": agreements, "digest": digest.hexdigest()}


def _worker(rank: int, out_dir: str, reshard: bool) -> None:
    mesh = init_device_mesh("cpu", (dist.get_world_size(),), mesh_dim_names=("dp_shard",))
    results = {}
    for family in FAMILIES:
        torch.manual_seed(0)
        model, image_row, text_row = composite_model_and_rows(family)
        # Each rank its own row, as data parallelism hands out.
        rows = {key: value.roll(rank, dims=-1) for key, value in text_row.items()}
        towers = tuple(f"{tower}." for tower in media_module_names(model))
        marked = copy.deepcopy(model)
        marked_count = fsdp.apply_text_run_media(marked)
        runs = {}
        for kind, run_model in (("kept", model), ("marked", marked)):
            fsdp.apply_fsdp2_per_layer(run_model, mesh, MixedPrecisionPolicy(), reshard, IdentityParamSet())
            runs[kind] = _train(run_model, rows, towers)
        refused = ""
        # Every rank sends the image, so the refusal, ahead of any collective, strands no peer.
        try:
            marked(**image_row)
        except RuntimeError as error:
            refused = str(error)
        results[family] = {"towers": len(towers), "marked_count": marked_count, "refused": refused, **runs}
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as handle:
        json.dump(results, handle)


@pytest.mark.parametrize("reshard", [False, True], ids=["zero2", "zero3"])
def test_a_text_runs_media_never_gather_and_the_step_stays_bitwise(tmp_path, reshard):
    run_gloo_ranks(_worker, 2, str(tmp_path), reshard, pg_timeout=PG_TIMEOUT)
    for rank in range(2):
        results = json.loads((tmp_path / f"rank{rank}.json").read_text())
        for family, result in results.items():
            kept, marked = result["kept"], result["marked"]
            assert result["towers"] and result["marked_count"] == result["towers"], (family, result)
            assert marked["losses"] == kept["losses"] and marked["digest"] == kept["digest"], (family, result)
            # The kept wrap gathers the tower with the embedding and agrees every step; the marked one does neither.
            assert kept["gathered"] and not marked["gathered"], (family, result)
            assert kept["agreements"] > 0 and marked["agreements"] == 0, (family, result)
            assert "feeds media to no rank" in result["refused"], (family, result)


def test_a_text_run_marks_its_media_and_an_image_run_does_not():
    options = type("Options", (), {"freeze_vision_tower": False, "min_pixels": None, "max_pixels": None})
    model_args = type("ModelArgs", (), {"use_peft": False, "lora_target_modules": None})
    for is_vlm in (False, True):
        torch.manual_seed(0)
        model = composite_model_and_rows("qwen3_vl")[0]
        apply_vision_options(options, model, model_args, None, is_vlm=is_vlm)
        marks = [
            getattr(model.get_submodule(name), fsdp.UNFED_MEDIA_ATTR, False) for name in media_module_names(model)
        ]
        assert marks and all(mark is not is_vlm for mark in marks), (is_vlm, marks)


def test_every_composite_in_the_roster_is_covered_by_a_tower_name():
    """The mark reaches only what ``media_module_names`` names; a composite with no such name would keep its tower in
    the embedding's group and its agreement."""
    for name in sorted(COMPOSITE_FAMILIES):
        torch.manual_seed(0)
        assert media_module_names(composite_model_and_rows(name)[0]), name


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
