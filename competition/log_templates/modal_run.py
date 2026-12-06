"""Train and compare Inkling 2 Mini log-template recovery on Modal."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

PROJECT = Path("competition/log_templates")
CHECKOUT = Path("/workspace")
FROZEN = CHECKOUT / PROJECT / "frozen.sha256"
STORAGE = Path("/mnt/inkling-units")
SCRATCH = Path("/tmp/inkling-log-templates")

app = modal.App("halo-sz-inkling-log-templates")
volume = modal.Volume.from_name("halo-sz-inkling-units", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(STORAGE / "hf"),
            "HALO_DATA_ROOT": str(STORAGE),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    build_paths = ("halo", "scripts/training/sft.py", "jinja-templates", str(PROJECT))
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *build_paths], cwd=repo, text=True)
    paths = set(tracked.split("\0"))
    data_dir = Path(os.environ["INKLING_LOG_DATA"])
    for split in ("train", "dev", "test"):
        if not (data_dir / f"{split}.jsonl").is_file():
            raise FileNotFoundError(data_dir / f"{split}.jsonl")
    image = image.add_local_dir(repo, str(CHECKOUT), ignore=lambda relative: relative.as_posix() not in paths)
    image = image.add_local_dir(data_dir, str(SCRATCH), ignore=lambda path: path.suffix != ".jsonl")


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=CHECKOUT, check=True)


def _verify_resources() -> None:
    if shutil.disk_usage(STORAGE).free < 50 * 2**30:
        raise RuntimeError("Need 50 GiB free for the Inkling snapshot and run outputs.")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    name, free = gpu.split(",")
    if "H200" not in name or int(free) < 90 * 1024:
        raise RuntimeError(f"Need an H200 with 90 GiB of free memory. Found {gpu}.")
    print(f"GPU available: {gpu}", flush=True)  # noqa: T201


def _evaluate(data: Path, split: str, output: Path, seed: int, adapter: Path | None, arc: bool) -> dict:
    command = [
        "-m",
        "competition.log_templates.evaluate",
        "--data",
        str(data),
        "--split",
        split,
        "--output",
        str(output),
        "--seed",
        str(seed),
    ]
    if adapter is not None:
        command.extend(("--adapter", str(adapter)))
    if arc:
        command.append("--arc")
    _run(*command)
    return json.loads(output.read_text(encoding="utf-8"))["metrics"]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _compare(run_id: str, split: str, seeds: tuple[int, ...], train_from: str = "", adapter_sha256: str = "") -> dict:
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
    _verify_resources()
    pins = {name: digest for digest, name in map(str.split, FROZEN.read_text(encoding="utf-8").splitlines())}
    hashes = {name: _digest(SCRATCH / f"{name}.jsonl") for name in ("train", "dev", "test")}
    if hashes != pins:
        raise ValueError("The staged dataset does not match frozen.sha256.")
    root = STORAGE / "log-templates" / run_id
    root.mkdir(parents=True)
    data = SCRATCH / f"{split}.jsonl"
    if train_from:
        if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", train_from) is None:
            raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
        origin = root.parent / train_from
        pilot = json.loads((origin / "result.json").read_text(encoding="utf-8"))
        if hashes["train"] != pilot["data_sha256"]["train"]:
            raise ValueError("The training data must match the pilot.")
        checkpoints = origin / "checkpoints"
    else:
        checkpoints = root / "checkpoints"
        _run(
            "scripts/training/sft.py",
            str(PROJECT / "train.yaml"),
            f"--output_dir={checkpoints}",
            "--seed=42",
        )
        volume.commit()
    (adapter,) = checkpoints.glob("checkpoint-*")
    digest = _digest(adapter / "adapter_model.safetensors")
    if train_from:
        expected = adapter_sha256 or pilot.get("adapter_sha256")
        if not expected or digest != expected or str(adapter) != pilot["adapter"]:
            raise ValueError("The checkpoint does not match the adapter evaluated in the pilot.")

    metrics = {}
    for seed in seeds:
        for side, weights in (("base", None), ("adapter", adapter)):
            label = f"{side}-{seed}"
            metrics[label] = _evaluate(
                data,
                split,
                root / f"{label}.json",
                seed,
                weights,
                arc=split == "test" and seed == seeds[0],
            )
        volume.commit()
    result = {
        "run_id": run_id,
        "hardware": "H200",
        "data_sha256": hashes,
        "metrics": metrics,
        "adapter": str(adapter),
        "adapter_sha256": digest,
    }
    with (root / "result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    volume.commit()
    return result


@app.function(image=image, gpu="H200", cpu=4, memory=65536, volumes={str(STORAGE): volume}, timeout=1200)
def pilot(run_id: str) -> dict:
    """Train once and evaluate the base and adapter on development repositories."""
    return _compare(run_id, "dev", (42,))


@app.function(image=image, gpu="H200", cpu=4, memory=65536, volumes={str(STORAGE): volume}, timeout=2700)
def paired(run_id: str, train_from: str, adapter_sha256: str) -> dict:
    """Evaluate the frozen pilot adapter on unseen repositories for three greedy seeds."""
    return _compare(run_id, "test", (42, 43, 44), train_from, adapter_sha256)


@app.local_entrypoint()
def main(output: str, run_id: str, train_from: str = "", adapter_sha256: str = "") -> None:
    """Write fresh run metadata to a local file."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    result = paired.remote(run_id, train_from, adapter_sha256) if train_from else pilot.remote(run_id)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
