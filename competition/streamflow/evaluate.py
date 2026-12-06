"""Evaluate chart answers and their evidence with Muse Glimmer and an optional LoRA adapter."""

import argparse
import json
import logging
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import date
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

import torch
from datasets import Image, load_dataset
from peft import PeftModel
from transformers import AutoProcessor

from halo.data.vlm_render import render_vlm_text, run_vlm_processor
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import auto_load_model

logger = logging.getLogger(__name__)

MODEL_ID = "meta-models/Muse-Glimmer-30B"
MODEL_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
CHAT_TEMPLATE = (
    Path(__file__).resolve().parents[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
)
ANSWER_FIELDS = {
    "above_threshold": {"above": bool},
    "longest_interval": {"start_date": str, "end_date": str, "duration_days": int},
    "peak_date": {"peak_date": str},
}
RESULT_FIELDS = {"status", "answer", "evidence_dates"}
ASSISTANT_HEADER = "<|start|>assistant"
USER_CHANNEL = "to=user<|message|>"
JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class Score:
    joint_correct: bool
    answer_correct: bool
    evidence_correct: bool
    error: str | None
    target_abstains: bool
    hallucinated: bool
    parsed: Any = None


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _finite_json_float(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError(f"JSON number exceeds the finite float range: {text}")
    return value


def _parse_json(text: str) -> Any:
    return json.loads(
        text, object_pairs_hook=_unique_keys, parse_constant=_reject_json_constant, parse_float=_finite_json_float
    )


def _answer_payload(text: str) -> str:
    text = text.strip()
    if text.startswith((ASSISTANT_HEADER, "to=")):
        # The template ends at <|start|>assistant, so the first generated segment can start at its recipient.
        segments = text.removeprefix(ASSISTANT_HEADER).split(ASSISTANT_HEADER)
        replies = [
            segment.strip()[len(USER_CHANNEL) :] for segment in segments if segment.strip().startswith(USER_CHANNEL)
        ]
        if len(replies) != 1:
            raise ValueError("Expected one final answer to the user")
        text = replies[0].strip()
    text = text.removesuffix("<|eot|>").removesuffix("<|end_of_text|>").strip()
    if fence := JSON_FENCE.fullmatch(text):
        return fence.group(1)
    return text


def _is_iso_date(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return date.fromisoformat(value).isoformat() == value
    except ValueError:
        return False


def _has_valid_schema(task: str, result: Any) -> bool:
    if not isinstance(result, dict) or result.keys() != RESULT_FIELDS:
        return False
    status, answer, evidence = (result[key] for key in ("status", "answer", "evidence_dates"))
    if status == "abstain":
        return answer is None and evidence == []
    if status != "answered" or not isinstance(evidence, list) or not all(map(_is_iso_date, evidence)):
        return False
    fields = ANSWER_FIELDS[task]
    if not isinstance(answer, dict) or answer.keys() != fields.keys():
        return False
    return all(
        _is_iso_date(answer[key]) if expected_type is str else type(answer[key]) is expected_type
        for key, expected_type in fields.items()
    )


def score_response(task: str, target: dict, model_text: str) -> Score:
    """Score one JSON answer. An asserted answer to an abstention target counts as hallucination."""
    if task not in ANSWER_FIELDS or not _has_valid_schema(task, target):
        raise ValueError(f"Invalid target for task {task!r}: {target!r}")
    abstains = target["status"] == "abstain"
    try:
        prediction = _parse_json(_answer_payload(model_text))
    except ValueError:
        return Score(False, False, False, "parse_error", abstains, False)

    hallucinated = abstains and isinstance(prediction, dict) and prediction.get("status") == "answered"
    if not _has_valid_schema(task, prediction):
        return Score(False, False, False, "schema_error", abstains, hallucinated, prediction)
    if prediction["status"] != target["status"]:
        return Score(False, False, False, "wrong_status", abstains, hallucinated, prediction)

    answer_correct = prediction["answer"] == target["answer"]
    evidence_correct = prediction["evidence_dates"] == target["evidence_dates"]
    error = {
        (False, False): "wrong_answer_and_evidence",
        (False, True): "wrong_answer",
        (True, False): "wrong_evidence",
        (True, True): None,
    }[answer_correct, evidence_correct]
    return Score(
        answer_correct and evidence_correct, answer_correct, evidence_correct, error, abstains, False, prediction
    )


def _summarize_scores(scores: list[Score]) -> dict:
    abstentions = [score for score in scores if score.target_abstains]
    return {
        "trials": len(scores),
        "joint_accuracy": mean(score.joint_correct for score in scores),
        "answer_accuracy": mean(score.answer_correct for score in scores),
        "evidence_accuracy": mean(score.evidence_correct for score in scores),
        "abstain_trials": len(abstentions),
        "hallucination_rate_on_abstain": mean(score.hallucinated for score in abstentions) if abstentions else None,
        "failure_rate_on_abstain": mean(not score.joint_correct for score in abstentions) if abstentions else None,
        "errors": dict(Counter(score.error for score in scores if score.error is not None)),
    }


def summarize_results(results: Iterable[tuple[str, Score]]) -> dict:
    """Summarize joint accuracy and error categories overall and per task."""
    by_task = defaultdict(list)
    overall = []
    for task, score in results:
        overall.append(score)
        by_task[task].append(score)
    return {
        "overall": _summarize_scores(overall),
        "by_task": {task: _summarize_scores(scores) for task, scores in sorted(by_task.items())},
    }


def _paired_delta(cases: list[dict]) -> dict:
    # Resample cases, keeping all of each case's seeds and both model responses paired.
    differences = [
        mean(int(trial["adapter"]["joint_correct"]) - int(trial["base"]["joint_correct"]) for trial in case["trials"])
        for case in cases
    ]
    rng = random.Random(0)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(2000))
    return {"joint_accuracy_delta": mean(differences), "paired_case_bootstrap_ci95": [draws[50], draws[1949]]}


def build_prompt(messages: list[dict]) -> list[dict]:
    """Emit the first user turn with its image placeholder, as ordered by the training image column."""
    user = messages[0] if messages else {}
    content = user.get("content")
    if user.get("role") != "user" or not isinstance(content, str) or not content.strip():
        raise ValueError("Expected the first message to be a user turn with nonempty text")
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": content}]}]


def _case_seed(case_id: str, seed: int) -> int:
    return int.from_bytes(sha256(f"{seed}:{case_id}".encode()).digest()[:8], "big")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Local Parquet path or Hugging Face dataset ID")
    parser.add_argument("--output", required=True, type=Path, help="Output JSON path")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--adapter", help="PEFT adapter directory or Hugging Face model ID")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N cases for a smoke run")
    parser.add_argument("--split", default="test", help="Split to use for a Hugging Face dataset")
    parser.add_argument("--data-revision", help="Hugging Face dataset revision")
    parser.add_argument("--adapter-revision", help="Hugging Face adapter revision")
    parser.add_argument("--max-new-tokens", default=512, type=int)
    parser.add_argument("--reasoning-effort", choices=("low", "medium", "high"), default="high")
    parser.add_argument("--temperature", type=float, default=0.0, help="Use 0 for greedy decoding")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_new_tokens < 1 or not isfinite(args.temperature) or args.temperature < 0:
        parser.error("--max-new-tokens must be positive and --temperature finite and nonnegative")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    if args.adapter_revision and not args.adapter:
        parser.error("--adapter-revision requires --adapter")
    return args


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if Path(args.data).suffix == ".parquet":
        split = "train"  # The Parquet loader names its single split train, including files of held-out cases.
        dataset = load_dataset("parquet", data_files=args.data, split=split)
    else:
        split = args.split
        dataset = load_dataset(args.data, split=split, revision=args.data_revision)
    required_columns = {"id", "image", "messages", "task", "target_json"}
    if missing := required_columns.difference(dataset.column_names):
        raise ValueError(f"Evaluation data is missing columns: {sorted(missing)}")
    if args.limit is not None:
        dataset = dataset.select(range(min(args.limit, len(dataset))))
    ids = list(dataset["id"])
    if not ids or len(set(ids)) != len(ids) or any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise ValueError("Evaluation data must have nonempty, unique case IDs")
    dataset = dataset.cast_column("image", Image())

    if not torch.cuda.is_available():
        raise RuntimeError("Muse Glimmer evaluation needs a CUDA device with room for its BF16 weights")
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    processor.chat_template = CHAT_TEMPLATE.read_text(encoding="utf-8")
    configure_float32_matmul_precision()
    device = torch.device("cuda:0")
    model = auto_load_model(
        MODEL_ID, revision=MODEL_REVISION, device_map={"": device}, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    finalize_loaded_model(model)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, revision=args.adapter_revision)
    model.eval()

    do_sample = args.temperature > 0
    decoding = {
        "do_sample": do_sample,
        "temperature": args.temperature if do_sample else 1.0,
        "top_p": 1.0,
        "top_k": 0 if do_sample else 50,
    }
    model_names = ("base", "adapter") if args.adapter else ("base",)
    scores = {name: [] for name in model_names}
    cases = []
    with torch.inference_mode():
        for index, row in enumerate(dataset, start=1):
            case_id, task = row["id"], row["task"]
            target = _parse_json(row["target_json"])
            if task not in ANSWER_FIELDS or not _has_valid_schema(task, target):
                raise ValueError(f"Invalid target for evaluation case {case_id!r}: {target!r}")
            prompt = render_vlm_text(
                processor,
                build_prompt(row["messages"]),
                add_generation_prompt=True,
                reasoning_effort=args.reasoning_effort,
            )
            inputs = run_vlm_processor(processor, [prompt], [[row["image"]]]).to(device, dtype=torch.bfloat16)
            prompt_width = inputs["input_ids"].size(1)
            trials = [{"seed": seed, "generation_seed": _case_seed(case_id, seed)} for seed in args.seeds]
            for name in model_names:
                adapter_state = model.disable_adapter() if args.adapter and name == "base" else nullcontext()
                with adapter_state:
                    for trial in trials:
                        torch.manual_seed(trial["generation_seed"])
                        started = perf_counter()
                        output = model.generate(
                            **inputs, max_new_tokens=args.max_new_tokens, return_dict_in_generate=False, **decoding
                        )
                        model_text = processor.tokenizer.decode(
                            output[0, prompt_width:], skip_special_tokens=False, clean_up_tokenization_spaces=False
                        )
                        result = score_response(task, target, model_text)
                        trial[name] = {
                            "model_text": model_text,
                            "generated_tokens": output.size(1) - prompt_width,
                            "seconds": perf_counter() - started,
                            **asdict(result),
                        }
                        scores[name].append((task, result))
            cases.append({"id": case_id, "task": task, "target": target, "trials": trials})
            logger.info("Scored case %s (%d/%d)", case_id, index, len(dataset))

    report = {
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION},
        "adapter": {"id": args.adapter, "revision": args.adapter_revision} if args.adapter else None,
        "data": {"source": args.data, "split": split, "revision": args.data_revision, "limit": args.limit},
        "decoding": {
            "seeds": args.seeds,
            "reasoning_effort": args.reasoning_effort,
            "max_new_tokens": args.max_new_tokens,
            "attention": "sdpa",
            **decoding,
        },
        "metrics": {name: summarize_results(scores[name]) for name in model_names},
        "paired": _paired_delta(cases) if args.adapter else None,
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.info("Wrote evaluation report to %s", args.output)


if __name__ == "__main__":
    main()
