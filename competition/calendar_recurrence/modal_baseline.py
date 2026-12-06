"""Run the frozen Gemma development baseline on one Modal H100."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

_WORKSPACE = Path("/workspace")
_MODULE = "competition.calendar_recurrence"
_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-sz-gemma-calendar")
image = modal.Image.from_registry(_IMAGE).entrypoint([]).env({"PYTHONDONTWRITEBYTECODE": "1"})
if modal.is_local():
    repo = Path(__file__).resolve().parents[2]
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", "halo", "competition/calendar_recurrence"], cwd=repo, text=True
    )
    paths = set(tracked.split("\0"))
    image = image.add_local_dir(repo, str(_WORKSPACE), ignore=lambda relative: relative.as_posix() not in paths)


@app.function(image=image, gpu="H100", cpu=2, memory=24576, timeout=600)
def baseline() -> dict:
    """Evaluate the pinned base model on all 48 development cases."""
    with tempfile.TemporaryDirectory(prefix="gemma-calendar-") as scratch:
        if shutil.disk_usage(scratch).free < 20 * 2**30:
            raise RuntimeError("The Gemma download needs 20 GiB of free local storage.")
        free_memory = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
        )
        if int(free_memory.strip()) < 16 * 1024:
            raise RuntimeError("The Gemma baseline needs at least 16 GiB of free GPU memory.")
        data = Path(scratch) / "dev.jsonl"
        output = Path(scratch) / "base-dev.json"
        subprocess.run(
            [sys.executable, "-m", f"{_MODULE}.cases", "--split", "dev", "--count", "48", "--output", str(data)],
            cwd=_WORKSPACE,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                f"{_MODULE}.evaluate",
                "--data",
                str(data),
                "--split",
                "dev",
                "--output",
                str(output),
            ],
            cwd=_WORKSPACE,
            check=True,
        )
        return json.loads(output.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(output: str) -> None:
    """Write the GPU results outside the checkout."""
    path = Path(output)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = baseline.remote()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
