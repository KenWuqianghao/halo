"""Prepare and evaluate the CORD receipt extraction experiment on Modal."""

import json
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
        "from huggingface_hub import snapshot_download;"
        "snapshot_download('google/gemma-4-E2B-it',revision='4adf15748de9e1a0097b6274cee9c15836c41c37',"
        "allow_patterns=['*.json','*.jinja','*.model','*.safetensors'],token=False)",
    )
    volume.commit()
    return json.loads((DATA_ROOT / "data.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(output: str) -> None:
    """Record the pinned data audited in the preparation job."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    result = stage_data.remote()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
