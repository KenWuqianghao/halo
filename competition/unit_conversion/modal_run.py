"""Run the pinned Inkling unit-conversion probe and paired experiment on Modal."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

_PROJECT = Path("competition/unit_conversion")
_MODULE = "competition.unit_conversion"
_CHECKOUT = Path("/workspace")
_STORAGE = Path("/mnt/inkling-units")
_SCRATCH = Path("/tmp/inkling-units")
_COUNTS = {"train": 960, "dev": 60, "test": 192}
_SEEDS = (42, 43, 44)

app = modal.App("halo-sz-inkling-units")
volume = modal.Volume.from_name("halo-sz-inkling-units", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(_STORAGE / "hf"),
            "HALO_DATA_ROOT": str(_STORAGE),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "halo", "scripts/training/sft.py", "jinja-templates", str(_PROJECT)],
        cwd=repo,
        text=True,
    )
    paths = set(tracked.split("\0"))
    image = image.add_local_dir(repo, str(_CHECKOUT), ignore=lambda relative: relative.as_posix() not in paths)


def _verify_resources() -> None:
    if shutil.disk_usage(_STORAGE).free < 50 * 2**30:
        raise RuntimeError("Need 50 GiB free for the Inkling snapshot and run outputs.")
    row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    name, free = row.strip().split(",")
    if "H200" not in name or int(free) < 90 * 1024:
        raise RuntimeError(f"Need a healthy H200 with 90 GiB of free memory. Found {row.strip()}.")
    print(f"GPU available: {row.strip()}", flush=True)  # noqa: T201


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=_CHECKOUT, check=True)


def _build_split(split: str) -> Path:
    output = _SCRATCH / f"{split}.jsonl"
    _run("-m", f"{_MODULE}.cases", "--split", split, "--count", str(_COUNTS[split]), "--output", str(output))
    return output


def _evaluate(data: Path, split: str, output: Path, seed: int, adapter: Path | None = None, arc: bool = False) -> dict:
    command = [
        "-m",
        f"{_MODULE}.evaluate",
        "--data",
        str(data),
        "--split",
        split,
        "--output",
        str(output),
        "--seed",
        str(seed),
    ]
    if adapter:
        command.extend(("--adapter", str(adapter)))
    if arc:
        command.append("--arc")
    _run(*command)
    return json.loads(output.read_text(encoding="utf-8"))


@app.function(image=image, gpu="H200", cpu=4, memory=65536, volumes={str(_STORAGE): volume}, timeout=1200)
def baseline() -> dict:
    """Score the frozen development set without creating an adapter."""
    _verify_resources()
    data = _build_split("dev")
    result = _evaluate(data, "dev", _SCRATCH / "base-dev.json", 42)
    volume.commit()
    return result


@app.function(image=image, gpu="H200", cpu=4, memory=65536, volumes={str(_STORAGE): volume}, timeout=3600)
def paired(run_id: str) -> dict:
    """Train one attention adapter and run all paired held-out comparisons."""
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
    _verify_resources()
    root = _STORAGE / run_id
    root.mkdir()
    paths = {split: _build_split(split) for split in _COUNTS}
    hashes = {split: hashlib.sha256(path.read_bytes()).hexdigest() for split, path in paths.items()}
    checkpoints = root / "checkpoints"
    _run(
        "scripts/training/sft.py",
        str(_PROJECT / "train.yaml"),
        f"--output_dir={checkpoints}",
        "--seed=42",
    )
    (adapter,) = checkpoints.glob("checkpoint-*")
    volume.commit()
    measurements = {}
    for seed in _SEEDS:
        for side, weights in (("base", None), ("adapter", adapter)):
            key = f"{side}-{seed}"
            scores = _evaluate(
                paths["test"],
                "test",
                root / f"{key}.json",
                seed,
                weights,
                arc=seed == _SEEDS[0],
            )
            measurements[key] = scores["metrics"]
        volume.commit()
    result = {"run_id": run_id, "hardware": "H200", "data_sha256": hashes, "metrics": measurements}
    with (root / "result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(output: str, run_id: str = "") -> None:
    """Write results from the selected run to a fresh local path."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = paired.remote(run_id) if run_id else baseline.remote()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
