"""Compare fixed GTSRB rows before and after Halo SFT."""

import argparse
import json
import shutil
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path

import yaml

_PROJECT = Path(__file__).resolve().parent
_MODEL = "mistralai/Ministral-3-3B-Instruct-2512-BF16"
_REVISION = "ef287ce8b4b5f858eaf679e9d6402265beb8624f"
_SOURCE_FILES = ("cases.py", "evaluate.py", "experiment.py", "train.yaml")
_SEEDS = (42, 43, 44)
_BATCH_SIZE = 4


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _adapter_hashes(path: Path) -> dict:
    return {
        "config_sha256": _sha256(path / "adapter_config.json"),
        "weights_sha256": _sha256(path / "adapter_model.safetensors"),
    }


def development_passes(*, base: int, adapter: int, image_free: int, total: int) -> bool:
    """Require gains of eight points over the base and twenty over the image-free adapter."""
    return total > 0 and (adapter - base) * 100 >= 8 * total and (adapter - image_free) * 100 >= 20 * total


def verify_pairs(base: dict, adapter: dict, adapter_hashes: dict) -> None:
    """Require matching evaluation protocols and the expected adapter bytes."""
    if base["protocol"] != adapter["protocol"]:
        raise ValueError("The paired models used different evaluation protocols.")
    if base["adapter"] is not None or adapter["adapter"] != adapter_hashes:
        raise ValueError("A paired model used an unexpected adapter.")


def _verify_hardware(output_parent: Path) -> str:
    if shutil.disk_usage(output_parent).free < 40 * 2**30:
        raise RuntimeError("GTSRB needs at least 40 GiB free in the scratch filesystem.")
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    available_ram = next(int(line.split()[1]) for line in meminfo if line.startswith("MemAvailable:"))
    if available_ram < 24 * 2**20:
        raise RuntimeError("GTSRB needs at least 24 GiB of available RAM.")
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    if len(gpus) != 1 or "H200" not in gpus[0] or int(gpus[0].split(",")[1]) < 40 * 1024:
        raise RuntimeError(f"Expected one free H200, received {gpus!r}.")
    return gpus[0]


def _verify_inputs(data: Path, phase: str) -> dict:
    audit = data / "audit.json"
    digests = _read_json(audit)["sha256"]
    files = ("train.jsonl", "dev.jsonl") if phase == "pilot" else ("test.jsonl",)
    allowed_jsonl = {path.name for path in data.glob("*.jsonl")}
    if allowed_jsonl != set(files):
        raise ValueError(f"The GTSRB {phase} phase requires exactly these JSONL files: {files!r}.")
    observed = {name: _sha256(data / name) for name in files}
    if any(digests.get(name) != digest for name, digest in observed.items()):
        raise ValueError(f"The GTSRB {phase} inputs differ from their frozen digests.")
    return {"audit_sha256": _sha256(audit), "sha256": observed}


def _run(log: Path, *arguments: str) -> None:
    command = [sys.executable, *arguments]
    print(f"Running {log.stem}", flush=True)  # noqa: T201
    with log.open("x", encoding="utf-8") as output:
        output.write(json.dumps({"command": command}) + "\n")
        output.flush()
        run = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=False)
    if run.returncode:
        with log.open("rb") as output:
            output.seek(max(0, log.stat().st_size - 12000))
            sys.stderr.write(output.read().decode(errors="replace"))
        run.check_returncode()


def _evaluate(
    data: Path, output: Path, split: str, seed: int, *, adapter: Path | None = None, image_free: bool = False
) -> dict:
    arm = "base" if adapter is None else "adapter"
    name = f"{arm}-{seed}" + ("-image-free" if image_free else "")
    source = data / f"{split}.jsonl"
    path = output / f"{name}.json"
    arguments = [
        "-m",
        "competition.ministral_road_signs.evaluate",
        "--input",
        str(source),
        "--output",
        str(path),
        "--split",
        split,
        "--seed",
        str(seed),
        "--batch-size",
        str(_BATCH_SIZE),
    ]
    if adapter is not None:
        arguments.extend(["--adapter", str(adapter)])
    if image_free:
        arguments.append("--image-free")
    if split == "test" and seed == _SEEDS[0] and not image_free:
        arguments.append("--arc")
    _run(output / f"{name}.log", *arguments)
    result = _read_json(path)
    expected = {
        "data_sha256": _sha256(source),
        "split": split,
        "seed": seed,
        "batch_size": _BATCH_SIZE,
        "image_free": image_free,
        "model": _MODEL,
        "revision": _REVISION,
    }
    if any(result["protocol"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"The {name} protocol differs from its launch arguments.")
    summary = {"metrics": result["metrics"], "protocol": result["protocol"], "adapter": result["adapter"]}
    if "arc" in result:
        summary["arc"] = (
            result["arc"]["metrics"]
            if "metrics" in result["arc"]
            else {key: value for key, value in result["arc"].items() if key != "predictions"}
        )
    return summary


def _train(data: Path, output: Path) -> Path:
    recipe = yaml.safe_load((_PROJECT / "train.yaml").read_text(encoding="utf-8"))
    train_data = data / "train.jsonl"
    recipe["dataset"] = [str(train_data)]
    recipe["output_dir"] = str(output / "checkpoints")
    config = output / "effective-train.yaml"
    config.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    _run(output / "train.log", "-m", "scripts.training.sft", str(config))
    checkpoints = list((output / "checkpoints").glob("checkpoint-*"))
    if len(checkpoints) != 1:
        raise RuntimeError(f"Expected one final LoRA checkpoint, received {checkpoints!r}.")
    return checkpoints[0]


def _pilot(data: Path, output: Path) -> dict:
    seed = _SEEDS[0]
    base = _evaluate(data, output, "dev", seed)
    checkpoint = _train(data, output)
    hashes = _adapter_hashes(checkpoint)
    adapted = _evaluate(data, output, "dev", seed, adapter=checkpoint)
    image_free = _evaluate(data, output, "dev", seed, adapter=checkpoint, image_free=True)
    verify_pairs(base, adapted, hashes)
    vision_protocol = adapted["protocol"]
    image_free_protocol = image_free["protocol"]
    ablated = {"image_free", "prompt_sha256"}
    if image_free["adapter"] != hashes or {
        key: value for key, value in image_free_protocol.items() if key not in ablated
    } != {key: value for key, value in vision_protocol.items() if key not in ablated}:
        raise ValueError("The image-free evaluation must use the same adapter and scoring settings.")
    if len({arm["metrics"]["total"] for arm in (base, adapted, image_free)}) != 1:
        raise ValueError("The development arms scored different case counts.")
    passed = development_passes(
        base=base["metrics"]["correct"],
        adapter=adapted["metrics"]["correct"],
        image_free=image_free["metrics"]["correct"],
        total=base["metrics"]["total"],
    )
    return {
        "base": base,
        "adapted": adapted,
        "image_free": image_free,
        "development_gate_passed": passed,
        "adapter_path": str(checkpoint.relative_to(output)),
        "adapter_sha256": hashes,
    }


def _test(data: Path, output: Path, pilot: Path, source_hashes: dict) -> dict:
    summary_path = pilot / "result.json"
    summary = _read_json(summary_path)
    if summary["phase"] != "pilot" or not summary["development_gate_passed"]:
        raise ValueError("Held-out scoring requires a passing development pilot.")
    if summary["source_sha256"] != source_hashes:
        raise ValueError("Held-out scoring requires the same code as the development pilot.")
    checkpoint = (pilot / summary["adapter_path"]).resolve()
    if not checkpoint.is_relative_to(pilot.resolve()) or _adapter_hashes(checkpoint) != summary["adapter_sha256"]:
        raise ValueError("The selected adapter differs from the passing pilot checkpoint.")
    pairs = {}
    for seed in _SEEDS:
        base = _evaluate(data, output, "test", seed)
        adapted = _evaluate(data, output, "test", seed, adapter=checkpoint)
        verify_pairs(base, adapted, summary["adapter_sha256"])
        pairs[str(seed)] = {"base": base, "adapted": adapted}
    return {"pairs": pairs, "pilot_sha256": _sha256(summary_path), "adapter_sha256": summary["adapter_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "test"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    options = parser.parse_args()
    if (options.phase == "test") != (options.pilot is not None):
        parser.error("Supply --pilot only for held-out scoring.")
    hardware = _verify_hardware(options.output.parent)
    data = options.data.resolve()
    output = options.output.resolve()
    frozen = _verify_inputs(data, options.phase)
    output.mkdir()
    source_hashes = {name: _sha256(_PROJECT / name) for name in _SOURCE_FILES}
    measured = (
        _pilot(data, output) if options.pilot is None else _test(data, output, options.pilot.resolve(), source_hashes)
    )
    report = {
        "phase": options.phase,
        "hardware": hardware,
        "source_sha256": source_hashes,
        "data": frozen,
        **measured,
    }
    with (output / "result.json").open("x", encoding="utf-8") as result:
        json.dump(report, result, indent=2, allow_nan=False)
        result.write("\n")
    print(json.dumps(report, allow_nan=False), flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
