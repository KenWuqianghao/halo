"""Prepare and evaluate the CORD receipt extraction experiment on Modal."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

PROJECT = Path("competition/receipt_extraction")
CHECKOUT = Path("/workspace")
STORAGE = Path("/mnt/halo-cord")
DATA_ROOT = STORAGE / "data"

app = modal.App("halo-sz-gemma-cord")
volume = modal.Volume.from_name("halo-sz-gemma-cord", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": str(STORAGE / "hf"),
            "HALO_DATA_ROOT": str(STORAGE),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    )
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    selected = ("halo", "scripts/training/sft.py", "jinja-templates", str(PROJECT))
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *selected], cwd=repo, text=True)
    paths = set(tracked.split("\0"))
    image = image.add_local_dir(repo, str(CHECKOUT), ignore=lambda relative: relative.as_posix() not in paths)


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=CHECKOUT, check=True)


@app.function(image=image, cpu=4, memory=24576, volumes={str(STORAGE): volume}, timeout=1500)
def stage_data() -> dict:
    """Freeze the data and cache the pinned public model before reserving a GPU."""
    if shutil.disk_usage(STORAGE).free < 25 * 2**30:
        raise RuntimeError("Need at least 25 GiB of free storage for the data and model caches.")
    if not DATA_ROOT.exists():
        _run("-m", "competition.receipt_extraction.prepare", "--output", str(DATA_ROOT))
        volume.commit()
    _run(
        "-c",
        "import yaml\n"
        "from huggingface_hub import snapshot_download\n"
        "with open('competition/receipt_extraction/train.yaml') as stream:\n"
        "    recipe = yaml.safe_load(stream)\n"
        "snapshot_download(recipe['model_name_or_path'], revision=recipe['model_revision'], "
        "allow_patterns=['*.json', '*.jinja', '*.model', '*.safetensors'], token=False)",
    )
    volume.commit()
    return json.loads((DATA_ROOT / "data.json").read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_data(include_train: bool) -> dict:
    receipt = json.loads((DATA_ROOT / "data.json").read_text(encoding="utf-8"))
    for name, expected in receipt["sha256"].items():
        if name == "train.parquet" and not include_train:
            continue
        if _digest(DATA_ROOT / name) != expected:
            raise ValueError(f"The prepared data digest for {name} changed.")
    return receipt


def _verify_gpu() -> None:
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    name, free = gpu.split(",")
    if "H100" not in name or int(free) < 35 * 1024:
        raise RuntimeError(f"Need an H100 with 35 GiB of free memory. Found {gpu}.")
    if shutil.disk_usage(STORAGE).free < 20 * 2**30:
        raise RuntimeError("Need at least 20 GiB of free storage for the model and outputs.")
    print(f"GPU available: {gpu}", flush=True)  # noqa: T201


def _output_root(run_id: str) -> Path:
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
    return STORAGE / "runs" / run_id


def _compare(root: Path, checkpoints: Path, split: str, seeds: tuple[int, ...], data: dict) -> dict:
    (weights,) = checkpoints.glob("checkpoint-*")
    digest = _digest(weights / "adapter_model.safetensors")
    scores = {}
    for seed in seeds:
        for arm, adapter in (("base", None), ("adapter", weights)):
            name = f"{arm}-{seed}"
            output = root / f"{name}.json"
            command = [
                "-m",
                "competition.receipt_extraction.evaluate",
                "--data",
                str(DATA_ROOT / f"{split}.jsonl"),
                "--split",
                split,
                "--output",
                str(output),
                "--seed",
                str(seed),
            ]
            if adapter is not None:
                command.extend(("--adapter", str(adapter)))
            if split == "test" and seed == seeds[0]:
                command.append("--arc")
            _run(*command)
            scores[name] = json.loads(output.read_text(encoding="utf-8"))["metrics"]
        volume.commit()
    result = {
        "run_id": root.name,
        "hardware": "H100",
        "split": split,
        "data": data,
        "adapter": str(weights),
        "adapter_sha256": digest,
        "metrics": scores,
    }
    with (root / "result.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
    volume.commit()
    return result


@app.function(image=image, cpu=4, memory=24576, volumes={str(STORAGE): volume}, timeout=420)
def audit_data() -> dict:
    """Check frozen file hashes, labels, and the actual image collator on CPU."""
    data = _verify_data(include_train=True)
    _run("-m", "pytest", "-q", "-p", "no:cacheprovider", str(PROJECT / "test_labels.py"))
    _run("-m", "competition.receipt_extraction.audit", "--parquet", str(DATA_ROOT / "train.parquet"))
    return data


@app.function(image=image, gpu="H100", cpu=4, memory=32768, volumes={str(STORAGE): volume}, timeout=2400)
def pilot(run_id: str) -> dict:
    """Train an attention LoRA adapter and compare it against the base on validation."""
    _verify_gpu()
    data = _verify_data(include_train=True)
    root = _output_root(run_id)
    root.mkdir(parents=True)
    checkpoints = root / "checkpoints"
    _run(
        "scripts/training/sft.py",
        str(PROJECT / "train.yaml"),
        f"--output_dir={checkpoints}",
        "--seed=42",
    )
    volume.commit()
    return _compare(root, checkpoints, "validation", (42,), data)


@app.function(image=image, gpu="H100", cpu=4, memory=32768, volumes={str(STORAGE): volume}, timeout=2400)
def paired(run_id: str, train_from: str) -> dict:
    """Score one frozen base and adapter pair for each held-out seed."""
    _verify_gpu()
    data = _verify_data(include_train=False)
    pilot_root = _output_root(train_from)
    reference = json.loads((pilot_root / "result.json").read_text(encoding="utf-8"))
    weights = Path(reference["adapter"])
    if (
        reference["data"] != data
        or weights.parent != pilot_root / "checkpoints"
        or _digest(weights / "adapter_model.safetensors") != reference["adapter_sha256"]
    ):
        raise ValueError("The CORD data or selected adapter differs from the pilot.")
    root = _output_root(run_id)
    root.mkdir(parents=True)
    return _compare(root, weights.parent, "test", (42, 43, 44), data)


@app.local_entrypoint()
def main(output: str, phase: str = "prepare", run_id: str = "", train_from: str = "") -> None:
    """Write one run receipt to a fresh local path."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    if phase == "prepare":
        result = stage_data.remote()
    elif phase == "audit":
        result = audit_data.remote()
    elif phase == "pilot":
        result = pilot.remote(run_id)
    elif phase == "test":
        result = paired.remote(run_id, train_from)
    else:
        raise ValueError("Choose prepare, audit, pilot, or test.")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
