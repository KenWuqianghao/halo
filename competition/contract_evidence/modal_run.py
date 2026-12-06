"""Run the ContractNLI development gate or paired test comparison on Modal."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import modal

from competition.contract_evidence.prepare import ARCHIVE_SHA256, ARCHIVE_URL, prepare, sha256
from competition.contract_evidence.score import advances

_PROJECT = "competition/contract_evidence"
_MODULE = "competition.contract_evidence"
_SOURCE_PATHS = ("halo", "scripts/training/sft.py", "jinja-templates", _PROJECT)
_WORKSPACE = Path("/workspace")
_DATA = Path("/tmp/contract-evidence")
_MOUNT = Path("/mnt/contracts")
_SEEDS = (42, 43, 44)

app = modal.App("halo-sz-qwen-contract-evidence")
volume = modal.Volume.from_name("halo-sz-qwen-contract-evidence", create_if_missing=True, version=2)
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


def _check_resources() -> str:
    if shutil.disk_usage(_MOUNT).free < 22 * 2**30:
        raise RuntimeError("Need 22 GiB of free scratch for the model and artifacts.")
    response = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    )
    name, free_mib = response.strip().split(",")
    if "H100" not in name or int(free_mib) < 70 * 1024:
        raise RuntimeError(f"Expected a healthy H100 with 70 GiB free. Saw {response.strip()}.")
    return name


def _write_json(path: Path, result: dict) -> None:
    with path.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2)
        target.write("\n")


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=_WORKSPACE, check=True)


def _prepare(include_test: bool = False) -> dict:
    archive = _MOUNT / "contract-nli.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "90", "--retry", "1", ARCHIVE_URL, "-o", str(temporary)], check=True
        )
        if sha256(temporary) != ARCHIVE_SHA256:
            raise RuntimeError("The downloaded ContractNLI archive differs from the frozen source.")
        temporary.replace(archive)
    return prepare(archive, _DATA, include_test)


def _evaluate(root: Path, split: str, seed: int, *, adapter: Path | None = None, arc: bool = False) -> dict:
    side = "base" if adapter is None else "adapter"
    output = root / f"{split}-{side}-{seed}.json"
    args = ["-m", f"{_MODULE}.evaluate", "--data", str(_DATA / f"{split}.jsonl"), "--output", str(output)]
    args.extend(("--seed", str(seed)))
    if adapter is not None:
        args.extend(("--adapter", str(adapter)))
    if arc:
        args.append("--arc")
    if not output.exists():
        _run(*args)
    result = json.loads(output.read_text(encoding="utf-8"))
    adapter_path = None if adapter is None else str(adapter)
    if result["seed"] != seed or result["adapter"] != adapter_path:
        raise RuntimeError(f"Cached evaluation does not match the requested seed or adapter: {output}.")
    return result["metrics"]


def _adapter(root: Path) -> Path:
    (adapter,) = (root / "checkpoints").glob("checkpoint-*")
    return adapter


@app.function(image=image, gpu="H100", cpu=4, memory=32768, volumes={str(_MOUNT): volume}, timeout=1800)
def development(run_id: str, revision: str) -> dict:
    gpu = _check_resources()
    root = _MOUNT / run_id
    root.mkdir()
    audit = _prepare()
    base = _evaluate(root, "dev", 42)
    volume.commit()
    _run("scripts/training/sft.py", f"{_PROJECT}/train.yaml", f"--output_dir={root / 'checkpoints'}", "--seed=42")
    volume.commit()
    adapter = _evaluate(root, "dev", 42, adapter=_adapter(root))
    result = {
        "revision": revision,
        "hardware": gpu,
        "audit": audit,
        "metrics": {"base": base, "adapter": adapter},
        "advances": advances(base, adapter),
    }
    _write_json(root / "development.json", result)
    volume.commit()
    return result


@app.function(image=image, gpu="H100", cpu=4, memory=32768, volumes={str(_MOUNT): volume}, timeout=6000)
def test_comparison(run_id: str, revision: str) -> dict:
    root = _MOUNT / run_id
    development_result = json.loads((root / "development.json").read_text(encoding="utf-8"))
    if development_result["revision"] != revision or not advances(**development_result["metrics"]):
        raise RuntimeError("The test comparison requires this revision to pass both development metrics.")
    if (root / "test.json").exists():
        raise FileExistsError("This training run already has a test result.")
    gpu = _check_resources()
    audit = _prepare(include_test=True)
    prior_hashes = development_result["audit"]["split_sha256"]
    if any(audit["split_sha256"][split] != digest for split, digest in prior_hashes.items()):
        raise RuntimeError("The training or development split changed after the development run.")
    measurements = {}
    adapter = _adapter(root)
    for seed in _SEEDS:
        for side, weights in (("base", None), ("adapter", adapter)):
            measurements[f"{side}-{seed}"] = _evaluate(root, "test", seed, adapter=weights, arc=seed == _SEEDS[0])
        volume.commit()
    result = {"revision": revision, "hardware": gpu, "audit": audit, "metrics": measurements}
    _write_json(root / "test.json", result)
    volume.commit()
    return result


@app.local_entrypoint()
def main(output: str, run_id: str, phase: str = "dev") -> None:
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) is None:
        raise ValueError("Use a run ID of up to 40 lowercase letters, digits or hyphens.")
    if phase not in ("dev", "test"):
        raise ValueError("Use phase dev or test.")
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *_SOURCE_PATHS], cwd=repo, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    task = development if phase == "dev" else test_comparison
    _write_json(path, task.remote(run_id, revision))
