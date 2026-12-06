"""Run the streamflow data, training and evaluation stages on Modal."""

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
SCRATCH = Path("/mnt/halo")
IMAGE_TAG = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VOLUME_NAME = "halo-sz-streamflow"
PROJECT = "competition.streamflow"
SPLITS = ("train", "dev", "test")
CPU_TIMEOUT = 1800
GPU_TIMEOUT = 3 * 3600

app = modal.App("halo-sz-streamflow")
volume = modal.Volume.from_name(VOLUME_NAME, version=2)


def _mount_checkout(base_image):
    repo = Path(__file__).resolve().parents[2]
    # Include project sources before their first commit without mounting unrelated local files.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo, text=True)
    project = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", "competition/streamflow/"],
        cwd=repo,
        text=True,
    )
    paths = {Path(name) for name in (tracked + project).split("\0") if name}
    digest = hashlib.sha256()
    for path in sorted(paths):
        source = repo / path
        if source.is_file():
            if not source.resolve().is_relative_to(repo):
                raise ValueError(f"Checkout source resolves outside the repository: {path}")
            with source.open("rb") as contents:
                digest.update(path.as_posix().encode() + b"\0" + hashlib.file_digest(contents, "sha256").digest())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return base_image.env(
        {"STREAMFLOW_CHECKOUT_REVISION": revision, "STREAMFLOW_SOURCE_SHA256": digest.hexdigest()}
    ).add_local_dir(repo, str(CHECKOUT), ignore=lambda relative: Path(relative) not in paths)


image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(SCRATCH / "hf"),
            "HF_DATASETS_CACHE": str(SCRATCH / "hf" / "datasets"),
            "HALO_DATA_ROOT": str(SCRATCH),
            "PYTHONPATH": str(CHECKOUT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
)
if modal.is_local():
    image = _mount_checkout(image)


def _run(command: list[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with (
        log.open("x", buffering=1) as output,
        subprocess.Popen(
            command, cwd=CHECKOUT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace"
        ) as process,
    ):
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            output.write(line)
        if (code := process.wait()) != 0:
            raise subprocess.CalledProcessError(code, command)


def _preflight(*, gpu: bool) -> None:
    free_disk = shutil.disk_usage(SCRATCH).free
    sys.stdout.write(f"Scratch free: {free_disk / 2**30:.1f} GiB\n")
    if free_disk < 20 * 2**30:
        raise RuntimeError("Need 20 GiB free for the data and job outputs")
    if gpu:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
        ).strip()
        name, free = gpu_info.split(",")
        sys.stdout.write(f"{name}: {free.strip()} MiB free\n")
        if "B200" not in name or int(free) < 145 * 1024:
            raise RuntimeError("Need one healthy B200 with at least 145 GiB of free GPU memory")
        limits = Path("/sys/fs/cgroup")
        meminfo = Path("/proc/meminfo").read_text()
        free_ram = int(re.search(r"^MemAvailable:\s+(\d+) kB", meminfo, re.MULTILINE)[1]) * 1024
        if (limits / "memory.max").is_file():
            capacity = (limits / "memory.max").read_text().strip()
            if capacity != "max":
                free_ram = min(free_ram, int(capacity) - int((limits / "memory.current").read_text()))
        sys.stdout.write(f"RAM available: {free_ram / 2**30:.1f} GiB\n")
        if free_ram < 40 * 2**30:
            raise RuntimeError("Need 40 GiB of free RAM for model loading")


def _tag(tag: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{0,39}", tag) or tag.endswith("."):
        raise ValueError("Use a run name of 1–40 lowercase letters, digits, dots or hyphens")
    return tag


def _record_inputs(root: Path, dataset: Path, command: list[str]) -> None:
    with dataset.open("rb") as data:
        dataset_digest = hashlib.file_digest(data, "sha256").hexdigest()
    sources = {
        "checkout_revision": os.environ["STREAMFLOW_CHECKOUT_REVISION"],
        "checkout_source_sha256": os.environ["STREAMFLOW_SOURCE_SHA256"],
        "image": IMAGE_TAG,
        "data_sha256": dataset_digest,
        "command": command,
    }
    (root / "inputs.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")


@app.function(image=image, cpu=4, memory=8192, timeout=CPU_TIMEOUT, volumes={str(SCRATCH): volume})
def prepare_split(split: str, version: str, limit: int) -> dict[str, str | int]:
    _preflight(gpu=False)
    if split not in SPLITS:
        raise ValueError(f"Unknown dataset split: {split}")
    root = SCRATCH / "streamflow" / "data" / _tag(version)
    output = root / f"{split}.parquet"
    if output.exists():
        raise FileExistsError(output)
    command = ["python", "-m", f"{PROJECT}.dataset", "--split", split, "--output", str(output)]
    if limit:
        command.extend(["--limit", str(limit)])
    log = root / f"{split}.log"
    try:
        _run(command, log)
    finally:
        volume.commit()
    with output.open("rb") as contents:
        digest = hashlib.file_digest(contents, "sha256").hexdigest()
    return {"split": split, "path": str(output), "sha256": digest, "bytes": output.stat().st_size}


@app.function(image=image, cpu=4, memory=8192, timeout=CPU_TIMEOUT, volumes={str(SCRATCH): volume})
def prepare_controls(version: str) -> None:
    _preflight(gpu=False)
    root = SCRATCH / "streamflow" / "data" / _tag(version)
    target = root / "test_threshold_pairs.parquet"
    if target.exists():
        raise FileExistsError(target)
    command = ["python", "-m", f"{PROJECT}.controls", "--data", str(root / "test.parquet"), "--output", str(target)]
    try:
        _run(command, root / "test_threshold_pairs.log")
    finally:
        volume.commit()


@app.function(image=image, cpu=4, memory=8192, timeout=CPU_TIMEOUT, volumes={str(SCRATCH): volume})
def check_project(job: str, target: str = "all") -> None:
    if target not in ("dataset", "evaluate", "all"):
        raise ValueError(f"Unknown check target: {target}")
    root = SCRATCH / "streamflow" / "checks" / _tag(job)
    root.mkdir(parents=True, exist_ok=False)
    test_paths = ["competition/streamflow"] if target == "all" else [f"competition/streamflow/test_{target}.py"]
    try:
        _run(["pytest", "-q", *test_paths], root / "pytest.log")
        if target == "all":
            _run(["ruff", "check", "competition/streamflow"], root / "ruff.log")
            _run(["ruff", "format", "--check", "competition/streamflow"], root / "format.log")
    finally:
        volume.commit()


@app.function(
    image=image,
    gpu="B200",
    cpu=8,
    memory=65536,
    timeout=GPU_TIMEOUT,
    volumes={str(SCRATCH): volume},
)
def train_model(version: str, job: str, steps: int = 0) -> str:
    _preflight(gpu=True)
    root = SCRATCH / "streamflow" / "runs" / _tag(job)
    source = SCRATCH / "streamflow" / "data" / _tag(version) / "train.parquet"
    if not source.is_file():
        raise FileNotFoundError(source)
    root.mkdir(parents=True, exist_ok=False)
    os.environ["TMPDIR"] = str(root)
    command = ["python", "-m", f"{PROJECT}.train", "--data", str(source), "--output", str(root)]
    if steps:
        command.extend(["--steps", str(steps)])
    _record_inputs(root, source, command)
    try:
        _run(command, root / "train.log")
        checkpoints = sorted(
            (root / "checkpoint").glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1])
        )
        if not checkpoints or not (checkpoints[-1] / "adapter_model.safetensors").is_file():
            raise RuntimeError("Halo finished without saving a PEFT adapter")
        return str(checkpoints[-1])
    finally:
        volume.commit()


@app.function(
    image=image,
    gpu="B200",
    cpu=8,
    memory=65536,
    timeout=GPU_TIMEOUT,
    volumes={str(SCRATCH): volume},
)
def evaluate_model(
    version: str,
    job: str,
    split: str,
    seeds: str,
    adapter: str = "",
    limit: int = 0,
    temperature: float = 0.0,
    max_new_tokens: int = 512,
    reasoning_effort: str = "high",
    offset: int = 0,
) -> str:
    _preflight(gpu=True)
    if split not in ("dev", "test", "test_threshold_pairs"):
        raise ValueError("Use dev, test or test_threshold_pairs for evaluation")
    root = SCRATCH / "streamflow" / "eval" / _tag(job)
    source = SCRATCH / "streamflow" / "data" / _tag(version) / f"{split}.parquet"
    if not source.is_file():
        raise FileNotFoundError(source)
    root.mkdir(parents=True, exist_ok=False)
    os.environ["TMPDIR"] = str(root)
    output = root / "scores.json"
    command = [
        "python",
        "-m",
        f"{PROJECT}.evaluate",
        "--data",
        str(source),
        "--split",
        "dev" if split == "dev" else "test",
        "--output",
        str(output),
        "--temperature",
        str(temperature),
        "--max-new-tokens",
        str(max_new_tokens),
        "--reasoning-effort",
        reasoning_effort,
        "--offset",
        str(offset),
        "--seeds",
        *seeds.split(","),
    ]
    if adapter:
        command.extend(["--adapter", adapter])
    if limit:
        command.extend(["--limit", str(limit)])
    _record_inputs(root, source, command)
    try:
        _run(command, root / "evaluate.log")
        return str(output)
    finally:
        volume.commit()


@app.local_entrypoint()
def data(version: str, limit: int = 0) -> None:
    rows = list(prepare_split.starmap((split, version, limit) for split in SPLITS))
    sys.stdout.write(json.dumps(rows, indent=2) + "\n")


@app.local_entrypoint()
def score_shards(
    version: str,
    job: str,
    adapter: str,
    rows: int,
    seeds: str,
    reasoning_effort: str,
    chunk_size: int = 60,
    max_new_tokens: int = 1536,
    temperature: float = 0.2,
    controls: bool = False,
) -> None:
    if rows <= 0 or chunk_size <= 0:
        raise ValueError("rows and chunk_size must be positive")
    tests = [
        (
            version,
            f"{job}-{offset}",
            "test",
            seeds,
            adapter,
            min(chunk_size, rows - offset),
            temperature,
            max_new_tokens,
            reasoning_effort,
            offset,
        )
        for offset in range(0, rows, chunk_size)
    ]
    if controls:
        tests.append(
            (
                version,
                f"{job}-control",
                "test_threshold_pairs",
                seeds,
                adapter,
                0,
                temperature,
                max_new_tokens,
                reasoning_effort,
                0,
            )
        )
    for path in evaluate_model.starmap(tests, order_outputs=False):
        sys.stdout.write(path + "\n")
