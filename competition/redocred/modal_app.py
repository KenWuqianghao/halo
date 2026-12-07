"""Run the Re-DocRED experiment in the public Halo Hopper image."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

CHECKOUT = Path("/checkout")
STORAGE = Path("/mnt/halo")
ROOT = STORAGE / "redocred"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODULE = "competition.redocred"
GPU = {"gpu": "H100!", "cpu": 8, "memory": 98304}

app = modal.App("halo-sz-redocred")
volume = modal.Volume.from_name("halo-sz-npm-semver", version=2)
mounts = {str(STORAGE): volume}


def _mount_checkout(base: modal.Image) -> modal.Image:
    repo = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo, text=True)
    pending = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", "competition/redocred/"],
        cwd=repo,
        text=True,
    )
    paths = {
        Path(name)
        for name in (tracked + pending).split("\0")
        if name and (repo / name).is_file() and not (repo / name).is_symlink()
    }
    digest = hashlib.sha256()
    for relative in sorted(paths):
        with (repo / relative).open("rb") as source:
            digest.update(relative.as_posix().encode() + b"\0" + hashlib.file_digest(source, "sha256").digest())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return base.env({"REDOCRED_CHECKOUT": revision, "REDOCRED_SOURCE_SHA256": digest.hexdigest()}).add_local_dir(
        repo, str(CHECKOUT), ignore=lambda relative: Path(relative) not in paths
    )


image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(STORAGE / "hf"),
            "HF_DATASETS_CACHE": str(STORAGE / "hf" / "datasets"),
            "HALO_DATA_ROOT": str(STORAGE),
            "PYTHONPATH": str(CHECKOUT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    image = _mount_checkout(image)


def _directory(area: str, name: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", name):
        raise ValueError("Run names must contain 1 to 48 lowercase letters, digits or hyphens.")
    return ROOT / area / name


def _dataset(version: str, split: str) -> Path:
    dataset = _directory("data", version) / f"{split}.jsonl"
    if not dataset.is_file():
        raise FileNotFoundError(dataset)
    return dataset


def _gpu_preflight() -> None:
    row = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    ).strip()
    name, free = row.split(",")
    available = shutil.disk_usage(STORAGE).free
    sys.stdout.write(f"{name}: {free.strip()} MiB free. Scratch: {available / 2**30:.1f} GiB free.\n")
    if "H100" not in name or int(free) < 70 * 1024 or available < 40 * 2**30:
        raise RuntimeError("Need one H100 with 70 GiB free and 40 GiB of available scratch.")


def _run(command: list[str], log: Path, *, data: Path | None = None) -> None:
    settings = {
        "command": command,
        "checkout": os.environ["REDOCRED_CHECKOUT"],
        "source_sha256": os.environ["REDOCRED_SOURCE_SHA256"],
        "image": IMAGE,
    }
    if data is not None:
        with data.open("rb") as source:
            settings["data_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    with log.with_suffix(".inputs.json").open("x", encoding="utf-8") as target:
        json.dump(settings, target, indent=2)
        target.write("\n")
    env = {**os.environ, "TMPDIR": str(log.parent), "HF_HUB_OFFLINE": "1"}
    try:
        with (
            log.open("x", encoding="utf-8", buffering=1) as output,
            subprocess.Popen(
                command,
                cwd=CHECKOUT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            ) as process,
        ):
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                output.write(line)
            if code := process.wait():
                raise subprocess.CalledProcessError(code, command)
    finally:
        volume.commit()


def _training_command(version: str, job: Path) -> list[str]:
    return [
        sys.executable,
        "-m",
        f"{MODULE}.train",
        "--data",
        str(_dataset(version, "train")),
        "--output",
        str(job),
    ]


def _adapter(training_run: str, step: int) -> Path:
    path = _directory("train", training_run) / "checkpoint" / f"checkpoint-{step}"
    if not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(path)
    return path


@app.function(image=image, cpu=8, memory=16384, timeout=1500, volumes=mounts)
def input_check(version: str, job: str) -> None:
    path = _directory("checks", job)
    path.mkdir(parents=True, exist_ok=False)
    command = _training_command(version, path)
    _run([*command, "--check-only"], path / "inputs.log", data=_dataset(version, "train"))


@app.function(image=image, timeout=9000, volumes=mounts, **GPU)
def train(version: str, job: str, steps: int = 0) -> None:
    _gpu_preflight()
    path = _directory("train", job)
    path.mkdir(parents=True, exist_ok=False)
    command = _training_command(version, path)
    _run([*command, "--steps", str(steps)], path / "train.log", data=_dataset(version, "train"))
    if not list((path / "checkpoint").glob("checkpoint-*/adapter_model.safetensors")):
        raise RuntimeError("Halo did not save a PEFT adapter.")


def _evaluate(version: str, job: str, split: str, training_run: str, steps: str) -> None:
    _gpu_preflight()
    path = _directory("eval", job)
    if steps and not training_run:
        raise ValueError("Pass a training run for the selected checkpoints.")
    checkpoints = [int(step) for step in steps.split(",")] if steps else []
    if len(set(checkpoints)) != len(checkpoints) or any(step < 1 for step in checkpoints):
        raise ValueError("Pass distinct, positive checkpoint steps.")
    if split == "test" and len(checkpoints) != 1:
        raise ValueError("Score the base and exactly one development-selected checkpoint on test.")
    path.mkdir(parents=True, exist_ok=False)
    dataset = _dataset(version, split)
    command = [
        sys.executable,
        "-m",
        f"{MODULE}.evaluate",
        "--input",
        str(dataset),
        "--output",
        str(path / "reports"),
        "--batch-size",
        "4",
        "--max-new-tokens",
        "1536",
        "--temperature",
        "0.2" if split == "test" else "0",
        "--seeds",
        "42,43,44" if split == "test" else "42",
    ]
    for step in checkpoints:
        command.extend(["--adapter", str(_adapter(training_run, step))])
    _run(command, path / "evaluate.log", data=dataset)


@app.function(image=image, timeout=3000, volumes=mounts, **GPU)
def development(version: str, job: str, training_run: str = "", steps: str = "") -> None:
    _evaluate(version, job, "dev_screen", training_run, steps)


@app.function(image=image, timeout=11200, volumes=mounts, **GPU)
def test_comparison(version: str, job: str, training_run: str, step: int) -> None:
    _evaluate(version, job, "test", training_run, str(step))


@app.function(image=image, timeout=1500, volumes=mounts, **GPU)
def arc_guard(job: str, training_run: str, step: int) -> None:
    _gpu_preflight()
    path = _directory("eval", job)
    path.mkdir(parents=True, exist_ok=False)
    source = ROOT / "source" / "arc-challenge-test-210d026.parquet"
    command = [
        sys.executable,
        "-m",
        f"{MODULE}.arc_guard",
        "--source",
        str(source),
        "--adapter",
        str(_adapter(training_run, step)),
        "--output",
        str(path / "arc.json"),
    ]
    _run(command, path / "arc.log", data=source)


@app.function(image=image, cpu=8, memory=16384, timeout=1500, volumes=mounts)
def check(job: str) -> None:
    path = _directory("checks", job)
    path.mkdir(parents=True, exist_ok=False)
    _run(["ruff", "check", "."], path / "ruff.log")
    _run(["ruff", "format", "--check", "."], path / "format.log")
    _run(["bash", "scripts/docs/check_links.sh"], path / "links.log")
    _run([sys.executable, "-m", "pytest", "-q", "competition/redocred"], path / "tests.log")
