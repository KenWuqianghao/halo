"""Run the frozen Gemma development baseline on one Modal H100."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

_WORKSPACE = Path("/workspace")
_MODULE = "competition.calendar_recurrence"
_PROJECT = Path("competition/calendar_recurrence")
_VOLUME = Path("/mnt/gemma-calendar")
_SPLIT_COUNTS = {"train": 768, "dev": 48, "test": 192}
_SEEDS = (42, 43, 44)
_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-sz-gemma-calendar")
image = modal.Image.from_registry(_IMAGE).entrypoint([]).env({"PYTHONDONTWRITEBYTECODE": "1"})
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "halo", "scripts/training/sft.py", "jinja-templates", str(_PROJECT)],
        cwd=repo,
        text=True,
    )
    paths = set(tracked.split("\0"))
    image = image.add_local_dir(repo, str(_WORKSPACE), ignore=lambda relative: relative.as_posix() not in paths)


def _verify_resources(scratch: Path) -> None:
    if shutil.disk_usage(scratch).free < 20 * 2**30:
        raise RuntimeError("The Gemma download needs 20 GiB of free local storage.")
    free_memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
    )
    if int(free_memory.strip()) < 16 * 1024:
        raise RuntimeError("The Gemma job needs at least 16 GiB of free GPU memory.")
    print(f"H100 free memory: {free_memory.strip()} MiB", flush=True)  # noqa: T201


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=_WORKSPACE, check=True)


def _build_data(split: str, output: Path) -> None:
    _run("-m", f"{_MODULE}.cases", "--split", split, "--count", str(_SPLIT_COUNTS[split]), "--output", str(output))


@app.function(image=image, gpu="H100", cpu=2, memory=24576, timeout=600)
def baseline() -> dict:
    """Evaluate the pinned base model on all 48 development cases."""
    with tempfile.TemporaryDirectory(prefix="gemma-calendar-") as scratch:
        _verify_resources(Path(scratch))
        data = Path(scratch) / "dev.jsonl"
        output = Path(scratch) / "base-dev.json"
        _build_data("dev", data)
        _run("-m", f"{_MODULE}.evaluate", "--data", str(data), "--split", "dev", "--output", str(output))
        return json.loads(output.read_text(encoding="utf-8"))


volume = modal.Volume.from_name("halo-sz-gemma-calendar", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", cpu=2, memory=24576, volumes={str(_VOLUME): volume}, timeout=2400)
def experiment(run_id: str) -> dict:
    """Train one adapter and score it against base Gemma three times on one H100."""
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
    scratch = Path("/tmp/gemma-calendar")
    scratch.mkdir(exist_ok=True)
    _verify_resources(scratch)
    root = _VOLUME / run_id
    root.mkdir()
    checkpoints = root / "checkpoints"

    hashes = {}
    for split in _SPLIT_COUNTS:
        data = scratch / f"{split}.jsonl"
        _build_data(split, data)
        hashes[split] = hashlib.sha256(data.read_bytes()).hexdigest()

    _run(
        "scripts/training/sft.py",
        str(_PROJECT / "train.yaml"),
        f"--output_dir={checkpoints}",
        "--seed=42",
    )
    (adapter,) = checkpoints.glob("checkpoint-*")
    volume.commit()

    metrics = {}
    for seed in _SEEDS:
        shared = [
            "-m",
            f"{_MODULE}.evaluate",
            "--data",
            str(scratch / "test.jsonl"),
            "--split",
            "test",
            "--seed",
            str(seed),
            "--batch-size",
            "8",
        ]
        if seed == _SEEDS[0]:
            shared.append("--arc")
        for side in ("base", "adapter"):
            output = root / f"{side}-{seed}.json"
            command = [*shared, "--output", str(output)]
            if side == "adapter":
                command.extend(("--adapter", str(adapter)))
            _run(*command)
            metrics[f"{side}-{seed}"] = json.loads(output.read_text(encoding="utf-8"))["metrics"]
        volume.commit()
    result = {"run_id": run_id, "hardware": "H100", "data_sha256": hashes, "metrics": metrics}
    with (root / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(output: str, run_id: str = "") -> None:
    """Write the GPU results outside the checkout."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = experiment.remote(run_id) if run_id else baseline.remote()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
