"""Train on CoGenT condition A and stage held-out data only after the development gate."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

import modal

from competition.muse_cogent_counting.protocol import can_gain, passed_development, verify_pair, verify_text_control

PROJECT = Path("competition/muse_cogent_counting")
CHECKOUT = Path("/workspace")
DATA = Path("/tmp/muse-cogent-data")
STORAGE = Path("/mnt/halo")
RUNS = STORAGE / "muse-cogent-counting" / "runs"
MODEL = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
TEST_SEEDS = (42, 43, 44)
BATCH_SIZE = 4
STAGES = {"pilot": ("dev",), "heldout": ("holdout-a", "holdout-b")}

app = modal.App("halo-sz-muse-cogent-counting")
volume = modal.Volume.from_name("halo-sz-streamflow", version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .env(
        {
            "HALO_DATA_ROOT": str(STORAGE),
            "HF_HOME": str(STORAGE / "hf"),
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(CHECKOUT),
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _data_files(stage: str) -> set[str]:
    if stage not in STAGES:
        raise ValueError("COGENT_STAGE must be pilot or heldout.")
    files = {"audit.json", *(f"{split}.jsonl" for split in STAGES[stage])}
    if stage == "pilot":
        files.add("train.parquet")
    return files


def _image_names(root: Path, splits: tuple[str, ...]) -> set[str]:
    names = set()
    for split in splits:
        for line in (root / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            name = PurePosixPath(row["image"])
            if name.parts[0] != "images" or ".." in name.parts or name.suffix != ".png":
                raise ValueError(f"Invalid staged image path {name}.")
            if not (root / name).is_file():
                raise FileNotFoundError(root / name)
            names.add(name.as_posix())
    return names


if modal.is_local():
    repository = Path(__file__).resolve().parents[2]
    inputs = ("halo", "scripts/training/sft.py", "jinja-templates", "pyproject.toml", str(PROJECT))
    tracked = subprocess.check_output(["git", "ls-files", "-z", "--", *inputs], cwd=repository, text=True)
    source_paths = set(tracked.split("\0"))
    prepared = Path(os.environ["COGENT_DATA"]).resolve()
    prepared_stage = os.environ.get("COGENT_STAGE", "pilot")
    data_files = _data_files(prepared_stage) | _image_names(prepared, STAGES[prepared_stage])
    if not all((prepared / name).is_file() for name in data_files):
        raise FileNotFoundError(f"COGENT_DATA must include the frozen {prepared_stage} files.")
    image = image.add_local_dir(repository, str(CHECKOUT), ignore=lambda path: path.as_posix() not in source_paths)
    image = image.add_local_dir(prepared, str(DATA), ignore=lambda path: path.as_posix() not in data_files)


def _verify_data(stage: str) -> dict:
    path = DATA / "audit.json"
    audit = _read(path)
    for name in _data_files(stage) - {"audit.json"}:
        if _digest(DATA / name) != audit["sha256"][name]:
            raise ValueError(f"The frozen CoGenT hash differs for {name}.")
    return {"audit_sha256": _digest(path), "sha256": audit["sha256"]}


def _verify_resources() -> None:
    if shutil.disk_usage(STORAGE).free < 80 * 2**30:
        raise RuntimeError("Need 80 GiB of Volume scratch to cache the uncompressed public model and outputs.")
    gpu_lines = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()
    )
    if len(gpu_lines) != 1:
        raise RuntimeError(f"Expected one B200, found {gpu_lines}.")
    gpu, free = gpu_lines[0].split(",")
    if "B200" not in gpu or int(free) < 100 * 1024:
        raise RuntimeError(f"Expected one idle B200, found {gpu_lines[0]}.")
    print(f"GPU available: {gpu_lines[0]}", flush=True)  # noqa: T201


def _run_root(run_id: str) -> Path:
    if not re.fullmatch(r"cogent-[a-z0-9-]{1,70}", run_id):
        raise ValueError("Run IDs must start with cogent- and contain lowercase letters, digits and hyphens.")
    return RUNS / run_id


def _run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=CHECKOUT, check=True)


def _score(
    root: Path,
    split: str,
    seed: int,
    audit: dict,
    *,
    weights: Path | None = None,
    text_only: bool = False,
    arc: bool = False,
) -> dict:
    arm = "base" if weights is None else "adapter"
    control = "-text" if text_only else ""
    output = root / f"{split}-{arm}-{seed}{control}.json"
    command = [
        "-m",
        "competition.muse_cogent_counting.evaluate",
        "--data",
        str(DATA / f"{split}.jsonl"),
        "--split",
        split,
        "--output",
        str(output),
        "--batch-size",
        str(BATCH_SIZE),
        "--seed",
        str(seed),
    ]
    if weights is not None:
        command.extend(("--adapter", str(weights)))
    if text_only:
        command.append("--text-only")
    if arc:
        command.append("--arc")
    _run(*command)
    report = _read(output)
    expected = {
        "data_sha256": audit["sha256"][f"{split}.jsonl"],
        "split": split,
        "batch_size": BATCH_SIZE,
        "seed": seed,
        "text_only": text_only,
        "model": MODEL,
        "revision": MODEL_REVISION,
    }
    if any(report["protocol"][key] != value for key, value in expected.items()):
        raise ValueError(f"The receipt does not match the frozen {split} scoring protocol.")
    if weights is not None:
        adapter = report["adapter"]
        if adapter["config_sha256"] != _digest(weights / ADAPTER_FILES[0]) or adapter["weights_sha256"] != _digest(
            weights / ADAPTER_FILES[1]
        ):
            raise ValueError("The evaluator used an unexpected adapter.")
    counts = report["metrics"]
    print(f"{output.name}: {counts['correct']}/{counts['total']}", flush=True)  # noqa: T201
    volume.commit()
    return report


def _frozen_weights(weights: Path) -> dict:
    return {filename: _digest(weights / filename) for filename in ADAPTER_FILES}


def _pilot(root: Path, revision: str, audit: dict) -> dict:
    base = _score(root, "dev", 42, audit)
    receipt = {
        "run_id": root.name,
        "revision": revision,
        "hardware": "B200",
        "audit": audit,
        "metrics": {"dev-base-42": base["metrics"]},
        "dev_gate_passed": False,
    }
    if not can_gain(base):
        return receipt
    checkpoints = root / "checkpoints"
    _run("scripts/training/sft.py", str(PROJECT / "train.yaml"), f"--output_dir={checkpoints}")
    (weights,) = checkpoints.glob("checkpoint-*")
    adapter_hashes = _frozen_weights(weights)
    volume.commit()
    candidate = _score(root, "dev", 42, audit, weights=weights)
    control = _score(root, "dev", 42, audit, weights=weights, text_only=True)
    if _frozen_weights(weights) != adapter_hashes:
        raise ValueError("The adapter changed during the development comparison.")
    receipt["adapter"] = weights.name
    receipt["adapter_sha256"] = adapter_hashes
    receipt["metrics"].update({"dev-adapter-42": candidate["metrics"], "dev-adapter-42-text": control["metrics"]})
    receipt["dev_gate_passed"] = passed_development(base, candidate, control)
    return receipt


@app.function(image=image, gpu="B200", cpu=6, memory=65536, volumes={str(STORAGE): volume}, timeout=2700)
def pilot(run_id: str, revision: str) -> dict:
    """Score the frozen development split and train only if a gain is possible."""
    _verify_resources()
    audit = _verify_data("pilot")
    root = _run_root(run_id)
    root.mkdir(parents=True)
    try:
        receipt = _pilot(root, revision, audit)
        _write(root / "result.json", receipt)
        return receipt
    finally:
        volume.commit()


def _heldout(root: Path, revision: str, trained: Path, audit: dict) -> dict:
    previous = _read(trained / "result.json")
    if previous["revision"] != revision or previous["audit"] != audit or not previous["dev_gate_passed"]:
        raise ValueError("Held-out scoring requires a passed gate on the original code and data.")
    base = _read(trained / "dev-base-42.json")
    candidate = _read(trained / "dev-adapter-42.json")
    control = _read(trained / "dev-adapter-42-text.json")
    if not passed_development(base, candidate, control):
        raise ValueError("The archived development reports do not pass the gate.")
    weights = trained / "checkpoints" / previous["adapter"]
    if weights.parent != trained / "checkpoints" or _frozen_weights(weights) != previous["adapter_sha256"]:
        raise ValueError("The adapter differs from its development checkpoint.")
    metrics = {}
    for split in STAGES["heldout"]:
        for seed in TEST_SEEDS:
            arc = split == "holdout-a" and seed == TEST_SEEDS[0]
            left = _score(root, split, seed, audit, arc=arc)
            right = _score(root, split, seed, audit, weights=weights, arc=arc)
            verify_pair(left, right, candidate["adapter"])
            metrics.update({f"{split}-base-{seed}": left["metrics"], f"{split}-adapter-{seed}": right["metrics"]})
        for arm, arm_weights in (("base", None), ("adapter", weights)):
            control = _score(root, split, 42, audit, weights=arm_weights, text_only=True)
            image_report = _read(root / f"{split}-{arm}-42.json")
            verify_text_control(image_report, control)
            metrics[f"{split}-{arm}-42-text"] = control["metrics"]
    if _frozen_weights(weights) != previous["adapter_sha256"]:
        raise ValueError("The adapter changed during held-out evaluation.")
    return {
        "run_id": root.name,
        "revision": revision,
        "hardware": "B200",
        "audit": audit,
        "adapter": weights.name,
        "adapter_sha256": previous["adapter_sha256"],
        "metrics": metrics,
    }


@app.function(image=image, gpu="B200", cpu=6, memory=65536, volumes={str(STORAGE): volume}, timeout=3300)
def heldout(run_id: str, revision: str, train_from: str) -> dict:
    """Run each paired seed on both frozen held-out conditions."""
    _verify_resources()
    audit = _verify_data("heldout")
    trained = _run_root(train_from)
    root = _run_root(run_id)
    root.mkdir(parents=True)
    try:
        receipt = _heldout(root, revision, trained, audit)
        _write(root / "result.json", receipt)
        return receipt
    finally:
        volume.commit()


@app.local_entrypoint()
def main(run_id: str, output: str, train_from: str = "") -> None:
    target = Path(output)
    if target.exists() or prepared_stage != ("heldout" if train_from else "pilot"):
        raise ValueError("Set COGENT_STAGE for the requested job and choose a fresh local receipt.")
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *inputs], cwd=repository, check=True)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    receipt = heldout.remote(run_id, revision, train_from) if train_from else pilot.remote(run_id, revision)
    _write(target, receipt)
