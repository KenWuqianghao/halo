"""Run the MASSIVE intent experiment with the pinned Halo Hopper image."""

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
MOUNT = Path("/mnt/halo")
ROOT = MOUNT / "massive-intent"
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODULE = "competition.massive_intent"
GPU = {"gpu": "H100!", "cpu": 8, "memory": 65536}

app = modal.App("halo-sz-massive-intent")
# The existing cache already contains the pinned Ministral checkpoint.
volume = modal.Volume.from_name("halo-sz-finqa", version=2)
volumes = {str(MOUNT): volume}


def _mount_checkout(base: modal.Image) -> modal.Image:
    repo = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo, text=True)
    pending = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", "competition/massive_intent/"],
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
    return base.env({"MASSIVE_CHECKOUT": revision, "MASSIVE_SOURCE_SHA256": digest.hexdigest()}).add_local_dir(
        repo, str(CHECKOUT), ignore=lambda relative: Path(relative) not in paths
    )


image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(MOUNT / "hf"),
            "HF_DATASETS_CACHE": str(MOUNT / "hf" / "datasets"),
            "HALO_DATA_ROOT": str(MOUNT),
            "PYTHONPATH": str(CHECKOUT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    image = _mount_checkout(image)


def _name(value: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", value):
        raise ValueError("Run names must contain 1–48 lowercase letters, digits or hyphens")
    return value


def _preflight() -> None:
    disk = shutil.disk_usage(MOUNT).free
    name, memory = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
        )
        .strip()
        .split(",")
    )
    ram = int(re.search(r"^MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text(), re.MULTILINE)[1]) * 1024
    cgroup = Path("/sys/fs/cgroup")
    if (cgroup / "memory.max").is_file():
        limit = (cgroup / "memory.max").read_text().strip()
        if limit != "max":
            ram = min(ram, int(limit) - int((cgroup / "memory.current").read_text()))
    sys.stdout.write(f"{name}, {memory.strip()} MiB free, {ram / 2**30:.1f} GiB RAM, {disk / 2**30:.1f} GiB scratch\n")
    if "H100" not in name or int(memory) < 65 * 1024 or ram < 28 * 2**30 or disk < 18 * 2**30:
        raise RuntimeError("Need a healthy H100, 65 GiB of device memory, 28 GiB of RAM and 18 GiB of scratch")


def _run(command: list[str], log: Path, *, data: Path | None = None) -> None:
    details = {
        "command": command,
        "checkout": os.environ["MASSIVE_CHECKOUT"],
        "source_sha256": os.environ["MASSIVE_SOURCE_SHA256"],
        "image": IMAGE_TAG,
    }
    if data is not None:
        with data.open("rb") as source:
            details["data_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    log.with_suffix(".inputs.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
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
                sys.stdout.flush()
                output.write(line)
            if code := process.wait():
                raise subprocess.CalledProcessError(code, command)
    finally:
        volume.commit()


@app.function(image=image, cpu=4, memory=8192, timeout=1200, volumes=volumes)
def check(job: str, full_conventions: bool = False) -> None:
    root = ROOT / "checks" / _name(job)
    root.mkdir(parents=True, exist_ok=False)
    for command, log in (
        (["ruff", "check", "."], "ruff.log"),
        (["ruff", "format", "--check", "."], "format.log"),
        (["bash", "scripts/docs/check_links.sh"], "links.log"),
        (["pytest", "-q", "competition/massive_intent"], "tests.log"),
    ):
        _run(command, root / log)
    if full_conventions:
        _run(["pytest", "-q", "-m", "cpu", "tests/cpu/conventions"], root / "conventions.log")


@app.function(image=image, timeout=3600, volumes=volumes, **GPU)
def train(version: str, job: str, steps: int = 0) -> None:
    _preflight()
    root = ROOT / "train" / _name(job)
    root.mkdir(parents=True, exist_ok=False)
    dataset = ROOT / "data" / _name(version) / "train.jsonl"
    command = [
        sys.executable,
        "-m",
        f"{MODULE}.train",
        "--data",
        str(dataset),
        "--output",
        str(root),
        "--steps",
        str(steps),
    ]
    _run(command, root / "train.log", data=dataset)
    if not list((root / "checkpoint").glob("checkpoint-*/adapter_model.safetensors")):
        raise RuntimeError("Halo finished without saving a PEFT adapter")


@app.function(image=image, timeout=3000, volumes=volumes, **GPU)
def evaluate(
    version: str,
    job: str,
    split: str = "dev_screen",
    training_run: str = "",
    checkpoint_steps: str = "",
    batch_size: int = 16,
    max_new_tokens: int = 128,
) -> None:
    if split not in {"dev_screen", "dev", "test"} or bool(training_run) != bool(checkpoint_steps):
        raise ValueError("Use dev_screen, dev or test and pass the training run with its checkpoint steps")
    steps = [int(step) for step in checkpoint_steps.split(",")] if checkpoint_steps else []
    if len(steps) != len(set(steps)) or any(step < 1 for step in steps) or len(steps) > (1 if split == "test" else 2):
        raise ValueError("Use distinct positive checkpoint steps and at most one on test")
    if split == "test" and not steps:
        raise ValueError("Select an adapter on dev before test")
    _preflight()
    root = ROOT / "eval" / _name(job)
    root.mkdir(parents=True, exist_ok=False)
    dataset = ROOT / "data" / _name(version) / f"{split}.jsonl"
    command = [
        sys.executable,
        "-m",
        f"{MODULE}.evaluate",
        "--input",
        str(dataset),
        "--output",
        str(root / ("reports" if steps else "base.json")),
        "--batch-size",
        str(batch_size),
        "--max-new-tokens",
        str(max_new_tokens),
        "--temperature",
        "0.2" if split == "test" else "0",
    ]
    if steps:
        command.extend(["--suite", "--seeds", "42,43,44" if split == "test" else "42"])
        checkpoint = ROOT / "train" / _name(training_run) / "checkpoint"
        for step in steps:
            adapter = checkpoint / f"checkpoint-{step}"
            if not (adapter / "adapter_model.safetensors").is_file():
                raise FileNotFoundError(adapter)
            command.extend(["--adapter", str(adapter)])
    _run(command, root / "evaluate.log", data=dataset)
