"""Train a Nemotron OCR adapter and compare it on Modal."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

from competition.newspaper_ocr.score import advances

_PROJECT = "competition/newspaper_ocr"
_MODULE = "competition.newspaper_ocr"
_SOURCE_PATHS = ("halo", "scripts/training/sft.py", "jinja-templates", _PROJECT)
_WORKSPACE = Path("/workspace")
_DATA = Path("/tmp/newspaper-ocr")
_MOUNT = Path("/mnt/newspaper-ocr")
_SEEDS = (42, 43, 44)

app = modal.App("halo-sz-nemotron-newspaper")
volume = modal.Volume.from_name("halo-sz-nemotron-newspaper", create_if_missing=True, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": str(_WORKSPACE),
            "HF_HOME": str(_MOUNT / "hf"),
            "HALO_DATA_ROOT": str(_MOUNT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *_SOURCE_PATHS], cwd=repo, text=True)
    paths = set(tracked.split("\0"))
    image = image.add_local_dir(repo, str(_WORKSPACE), ignore=lambda relative: relative.as_posix() not in paths)


def _resources() -> str:
    if shutil.disk_usage(_MOUNT).free < 20 * 2**30:
        raise RuntimeError("The model cache and checkpoints require 20 GiB of free storage.")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    name, free = gpu.strip().split(",")
    if "H100" not in name or int(free) < 60 * 1024:
        raise RuntimeError(f"Expected an H100 with 60 GiB free. Saw {gpu.strip()}.")
    return name


def _write_result(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as target:
        json.dump(value, target, indent=2)
        target.write("\n")


def _prepare(include_test: bool = False) -> dict:
    # PyArrow is supplied by the Halo image when the data preparation runs.
    from competition.newspaper_ocr.prepare import (  # noqa: PLC0415
        DATA_ID,
        DATA_REVISION,
        SOURCE_SHA256,
        prepare,
        sha256,
    )

    source = _MOUNT / "source"
    source.mkdir(exist_ok=True)
    for split, digest in SOURCE_SHA256.items():
        path = source / f"{split}.parquet"
        if path.exists() and sha256(path) == digest:
            continue
        url = f"https://huggingface.co/datasets/{DATA_ID}/resolve/{DATA_REVISION}/data/{split}-00000-of-00001.parquet"
        temporary = path.with_suffix(".partial")
        subprocess.run(["curl", "-fsSL", "--max-time", "60", "--retry", "1", url, "-o", str(temporary)], check=True)
        if sha256(temporary) != digest:
            raise RuntimeError(f"Source {split} differs from the pinned release.")
        temporary.replace(path)
    return prepare(source, _DATA, include_test)


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=_WORKSPACE, check=True)


def _evaluate(root: Path, split: str, seed: int, adapter: Path | None = None, arc: bool = False) -> dict:
    side = "base" if adapter is None else "adapter"
    output = root / f"{split}-{side}-{seed}.json"
    args = [
        "-m",
        f"{_MODULE}.evaluate",
        "--data",
        str(_DATA / f"{split}.jsonl"),
        "--output",
        str(output),
        "--seed",
        str(seed),
    ]
    if adapter is not None:
        args.extend(("--adapter", str(adapter)))
    if arc:
        args.append("--arc")
    _run(*args)
    saved = json.loads(output.read_text(encoding="utf-8"))
    return {"metrics": saved["metrics"], "raw_ocr": saved["raw_ocr"]}


def _adapter(root: Path) -> Path:
    (path,) = (root / "checkpoints").glob("checkpoint-*")
    return path


@app.function(image=image, gpu="H100", cpu=4, memory=32768, volumes={str(_MOUNT): volume}, timeout=2400)
def development(run_id: str, revision: str) -> dict:
    gpu = _resources()
    root = _MOUNT / run_id
    root.mkdir()
    audit = _prepare()
    base = _evaluate(root, "dev", 42)
    volume.commit()
    _run("scripts/training/sft.py", f"{_PROJECT}/train.yaml", f"--output_dir={root / 'checkpoints'}", "--seed=42")
    volume.commit()
    adapter = _evaluate(root, "dev", 42, _adapter(root))
    if adapter["raw_ocr"] != base["raw_ocr"]:
        raise RuntimeError("The two development arms used different raw OCR lines.")
    result = {
        "hardware": gpu,
        "revision": revision,
        "audit": audit,
        "scores": {"base": base["metrics"], "adapter": adapter["metrics"], "raw_ocr": base["raw_ocr"]},
    }
    result["advances"] = advances(**result["scores"])
    _write_result(root / "development.json", result)
    volume.commit()
    return result


@app.function(image=image, gpu="H100", cpu=4, memory=32768, volumes={str(_MOUNT): volume}, timeout=4500)
def paired_test(run_id: str, revision: str) -> dict:
    root = _MOUNT / run_id
    dev = json.loads((root / "development.json").read_text(encoding="utf-8"))
    if dev["revision"] != revision or not advances(**dev["scores"]):
        raise RuntimeError("The pinned development experiment must clear its character-error gate.")
    if any(root.glob("test-*.json")) or (root / "test.json").exists():
        raise FileExistsError("The run directory already contains test measurements.")
    gpu = _resources()
    audit = _prepare(include_test=True)
    if any(audit["split_sha256"][name] != digest for name, digest in dev["audit"]["split_sha256"].items()):
        raise RuntimeError("The development or training data changed after the gate.")
    checkpoint = _adapter(root)
    scores = {}
    for seed in _SEEDS:
        for side, adapter in (("base", None), ("adapter", checkpoint)):
            scores[f"{side}-{seed}"] = _evaluate(root, "test", seed, adapter, arc=seed == _SEEDS[0])
        volume.commit()
    result = {"hardware": gpu, "revision": revision, "audit": audit, "scores": scores}
    _write_result(root / "test.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_id: str, output: str, phase: str = "dev") -> None:
    if phase not in ("dev", "test"):
        raise ValueError("Choose dev or test.")
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use up to 40 lowercase letters, digits or hyphens for the run ID.")
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *_SOURCE_PATHS], check=True, cwd=repo)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    target = development if phase == "dev" else paired_test
    _write_result(path, target.remote(run_id, revision))
