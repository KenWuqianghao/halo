"""Train and measure GoEmotions tagging in the public Halo image."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

PROJECT = Path("competition/goemotions")
CHECKOUT = Path("/workspace")
MOUNT = Path("/mnt/contract-evidence")
RESULTS = MOUNT / "goemotions"
DATA = Path("/tmp/goemotions")

app = modal.App("halo-sz-qwen-goemotions")
volume = modal.Volume.from_name("halo-sz-qwen-contract-evidence", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(MOUNT / "hf"),
            "HALO_DATA_ROOT": str(MOUNT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
if modal.is_local():
    repository = Path(__file__).resolve().parents[2]
    modules = ("halo", "scripts/training/sft.py", "jinja-templates", str(PROJECT))
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *modules], cwd=repository, text=True)
    paths = set(tracked.split("\0"))
    prepared = Path(os.environ["GOEMOTIONS_DATA"])
    if not all((prepared / name).is_file() for name in ("audit.json", "train.jsonl", "dev.jsonl", "test.jsonl")):
        raise FileNotFoundError("GOEMOTIONS_DATA must point to the prepared dataset and split audit.")
    image = image.add_local_dir(repository, str(CHECKOUT), ignore=lambda path: path.as_posix() not in paths)
    image = image.add_local_dir(prepared, str(DATA), ignore=lambda path: path.suffix not in {".json", ".jsonl"})


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_data() -> dict:
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    digests = {name: _digest(DATA / name) for name in ("dev.jsonl", "train.jsonl", "test.jsonl")}
    if digests != audit["sha256"]:
        raise ValueError("The mounted data must match the frozen split digests.")
    return audit


def _verify_resources() -> None:
    if shutil.disk_usage(MOUNT).free < 8 * 2**30:
        raise RuntimeError("Need 8 GiB of free scratch for checkpoints and the persistent model cache.")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    name, free = gpu.split(",")
    if "H100" not in name or int(free) < 24 * 1024:
        raise RuntimeError(f"Need one H100 with at least 24 GiB free. Found {gpu}.")
    print(f"GPU available: {gpu}", flush=True)  # noqa: T201


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=CHECKOUT, check=True)


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _evaluate(
    root: Path,
    split: str,
    seeds: tuple[int, ...],
    weights: Path,
    audit: dict,
    revision: str,
) -> dict:
    metrics = {}
    for seed in seeds:
        for side, adapter in (("base", None), ("adapter", weights)):
            name = f"{side}-{seed}"
            output = root / f"{name}.json"
            command = [
                "-m",
                "competition.goemotions.evaluate",
                "--data",
                str(DATA / f"{split}.jsonl"),
                "--split",
                split,
                "--output",
                str(output),
                "--batch-size",
                "64",
                "--seed",
                str(seed),
            ]
            if adapter is not None:
                command.extend(("--adapter", str(adapter)))
            if split == "test" and seed == seeds[0]:
                command.append("--arc")
            _run(*command)
            metrics[name] = json.loads(output.read_text(encoding="utf-8"))["metrics"]
        volume.commit()
    receipt = {
        "run_id": root.name,
        "hardware": "H100",
        "revision": revision,
        "split": split,
        "data": audit,
        "metrics": metrics,
        "adapter": str(weights),
        "adapter_sha256": _digest(weights / "adapter_model.safetensors"),
    }
    _write(root / "result.json", receipt)
    volume.commit()
    return receipt


def _run_root(run_id: str) -> Path:
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
    return RESULTS / run_id


@app.function(image=image, gpu="H100", cpu=4, memory=24576, volumes={str(MOUNT): volume}, timeout=1800)
def development(run_id: str, revision: str) -> dict:
    """Train one adapter and run the paired GoEmotions development screen."""
    _verify_resources()
    audit = _verify_data()
    root = _run_root(run_id)
    root.mkdir(parents=True)
    checkpoints = root / "checkpoints"
    _run(
        "scripts/training/sft.py",
        str(PROJECT / "train.yaml"),
        f"--output_dir={checkpoints}",
        "--seed=42",
    )
    (weights,) = checkpoints.glob("checkpoint-*")
    volume.commit()
    return _evaluate(root, "dev", (42,), weights, audit, revision)


@app.function(image=image, gpu="H100", cpu=4, memory=24576, volumes={str(MOUNT): volume}, timeout=3600)
def held_out(run_id: str, train_from: str, revision: str) -> dict:
    """Measure the frozen development adapter and its base on the official test split."""
    _verify_resources()
    audit = _verify_data()
    trained = _run_root(train_from)
    dev = json.loads((trained / "result.json").read_text(encoding="utf-8"))
    weights = Path(dev["adapter"])
    if (
        dev["data"] != audit
        or weights.parent != trained / "checkpoints"
        or _digest(weights / "adapter_model.safetensors") != dev["adapter_sha256"]
    ):
        raise ValueError("The test data or frozen weights differ from the development receipt.")
    root = _run_root(run_id)
    root.mkdir(parents=True)
    return _evaluate(root, "test", (42, 43, 44), weights, audit, revision)


@app.local_entrypoint()
def main(run_id: str, output: str, train_from: str = "") -> None:
    """Record the completed development or held-out run."""
    target = Path(output)
    if target.exists():
        raise FileExistsError(target)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", str(PROJECT)], cwd=repository, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    result = held_out.remote(run_id, train_from, revision) if train_from else development.remote(run_id, revision)
    _write(target, result)
