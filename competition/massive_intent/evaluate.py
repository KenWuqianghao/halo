"""Score MASSIVE intent and slot extraction from Ministral 3 8B or its LoRA adapters."""

import argparse
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from huggingface_hub import HfApi
from peft import LoraConfig, PeftConfig, PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

from competition.massive_intent.data import INTENTS, SCENARIOS, SLOTS, SYSTEM_PROMPT
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
MODEL_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class Case:
    id: str
    scenario: str
    messages: list[dict[str, str]]
    answer: dict


def _unique_object(pairs: list[tuple]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("JSON object contains a duplicate key")
    return value


def _reject_constant(value: str) -> None:
    raise ValueError(f"{value!r} is not a JSON constant")


def _is_literal(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_answer(value) -> bool:
    return (
        isinstance(value, dict)
        and value.keys() == {"intent", "slots"}
        and _is_literal(value["intent"])
        and isinstance(value["slots"], list)
        and all(
            isinstance(slot, dict)
            and slot.keys() == {"name", "value"}
            and _is_literal(slot["name"])
            and _is_literal(slot["value"])
            for slot in value["slots"]
        )
    )


def parse_prediction(response: str) -> dict | None:
    """Read one raw JSON answer without repairing it or normalizing its literals."""
    try:
        value = json.loads(response, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    return value if _is_answer(value) else None


def _slot_counts(answer: dict) -> Counter[tuple[str, str]]:
    return Counter((slot["name"], slot["value"]) for slot in answer["slots"])


def score_answer(response: str, answer: dict, *, utterance: str, truncated: bool = False) -> dict:
    """Compare exact intent and unordered slot occurrences. Incomplete JSON earns no predictions."""
    raw = None if truncated else parse_prediction(response)
    prediction = raw
    if prediction is None and not truncated and (wrapper := JSON_FENCE.fullmatch(response.strip())):
        prediction = parse_prediction(wrapper[1])
    expected = _slot_counts(answer)
    predicted = _slot_counts(prediction) if prediction is not None else Counter()
    catalog_valid = (
        prediction is not None and prediction["intent"] in INTENTS and all(name in SLOTS for name, _ in predicted)
    )
    literal_counts = Counter(slot["value"] for slot in prediction["slots"]) if prediction is not None else Counter()
    # str.count counts disjoint occurrences of each literal, even when slot names differ.
    grounded_valid = catalog_valid and all(
        utterance.count(literal) >= count for literal, count in literal_counts.items()
    )
    intent_correct = prediction is not None and prediction["intent"] == answer["intent"]
    slots_correct = prediction is not None and predicted == expected
    return {
        "answer": answer,
        "prediction": prediction,
        "response": response,
        "valid": prediction is not None,
        "raw_json_valid": raw is not None,
        "catalog_valid": catalog_valid,
        "grounded_valid": grounded_valid,
        "truncated": truncated,
        "intent_correct": intent_correct,
        "slots_correct": slots_correct,
        "joint_correct": intent_correct and slots_correct,
        "slot_true_positive": sum((expected & predicted).values()),
        "slot_expected": sum(expected.values()),
        "slot_predicted": sum(predicted.values()),
    }


def _prf(true_positive: int, predicted: int, expected: int) -> tuple[float, float, float]:
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / expected if expected else 0.0
    f1 = 2 * true_positive / (predicted + expected) if predicted + expected else 0.0
    return precision, recall, f1


def _intent_metrics(cases: list[dict]) -> dict[str, dict]:
    gold = Counter(case["answer"]["intent"] for case in cases)
    predicted = Counter(case["prediction"]["intent"] for case in cases if case["valid"])
    matched = Counter(case["answer"]["intent"] for case in cases if case["intent_correct"])
    metrics = {}
    for intent in sorted(INTENTS):
        precision, recall, f1 = _prf(matched[intent], predicted[intent], gold[intent])
        metrics[intent] = {
            "count": gold[intent],
            "predicted": predicted[intent],
            "precision": precision,
            "recall": recall if gold[intent] else None,
            "f1": f1 if gold[intent] else None,
        }
    return metrics


def summarize(cases: list[dict]) -> dict:
    """Score all cases. Intent macro F1 averages gold intents and undefined P/R/F1 is zero."""
    count = len(cases)
    valid = sum(case["valid"] for case in cases)
    catalog_valid = sum(case["catalog_valid"] for case in cases)
    grounded_valid = sum(case["grounded_valid"] for case in cases)
    truncated = sum(case["truncated"] for case in cases)
    joint_correct = sum(case["joint_correct"] for case in cases)
    intent_correct = sum(case["intent_correct"] for case in cases)
    slots_matched = sum(case["slot_true_positive"] for case in cases)
    slots_predicted = sum(case["slot_predicted"] for case in cases)
    slots_expected = sum(case["slot_expected"] for case in cases)
    slot_precision, slot_recall, slot_f1 = _prf(slots_matched, slots_predicted, slots_expected)
    intent_f1 = [row["f1"] for row in _intent_metrics(cases).values() if row["f1"] is not None]
    return {
        "count": count,
        "valid": valid,
        "valid_rate": valid / count,
        "raw_json_valid": sum(case["raw_json_valid"] for case in cases),
        "raw_json_joint_correct": sum(case["raw_json_valid"] and case["joint_correct"] for case in cases),
        "catalog_valid": catalog_valid,
        "catalog_valid_rate": catalog_valid / count,
        "grounded_valid": grounded_valid,
        "grounded_valid_rate": grounded_valid / count,
        "truncated": truncated,
        "truncated_rate": truncated / count,
        "malformed": count - valid - truncated,
        "joint_correct": joint_correct,
        "joint_exact_match": joint_correct / count,
        "intent_correct": intent_correct,
        "intent_accuracy": intent_correct / count,
        "intent_macro_f1": sum(intent_f1) / len(intent_f1),
        "slot_true_positive": slots_matched,
        "slot_predicted": slots_predicted,
        "slot_expected": slots_expected,
        "slot_micro_precision": slot_precision,
        "slot_micro_recall": slot_recall,
        "slot_micro_f1": slot_f1,
    }


def _breakdowns(cases: list[dict]) -> dict:
    by_intent, by_scenario = defaultdict(list), defaultdict(list)
    for case in cases:
        by_intent[case["answer"]["intent"]].append(case)
        by_scenario[case["scenario"]].append(case)
    return {
        "by_intent": {
            intent: (summarize(by_intent[intent]) | metrics) if intent in by_intent else metrics
            for intent, metrics in _intent_metrics(cases).items()
        },
        "by_scenario": {
            scenario: summarize(by_scenario[scenario]) if scenario in by_scenario else {"count": 0}
            for scenario in sorted(SCENARIOS)
        },
    }


def load_cases(path: Path) -> list[Case]:
    """Read unique two-turn evaluation rows with the fixed prompt and separate gold labels."""
    cases = []
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} is not an evaluation object")
            case_id, scenario = record.get("id"), record.get("scenario")
            if not _is_literal(case_id) or case_id in ids:
                raise ValueError(f"Line {line_number} has a missing or duplicate case ID: {case_id!r}")
            messages = record.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 2
                or messages[0] != {"role": "system", "content": SYSTEM_PROMPT}
                or not isinstance(messages[1], dict)
                or messages[1].keys() != {"role", "content"}
                or messages[1]["role"] != "user"
                or not _is_literal(messages[1]["content"])
            ):
                raise ValueError(f"Case {case_id!r} must contain the fixed system prompt and one user message")
            answer = record.get("answer")
            if (
                not _is_answer(answer)
                or answer["intent"] not in INTENTS
                or answer["intent"] != record.get("intent")
                or not _is_literal(scenario)
                or scenario not in SCENARIOS
                or any(slot["name"] not in SLOTS for slot in answer["slots"])
            ):
                raise ValueError(f"Case {case_id!r} has a malformed answer or label metadata")
            ids.add(case_id)
            cases.append(Case(case_id, scenario, messages, answer))
    if not cases:
        raise ValueError(f"No evaluation records in {path}")
    return cases


def split_completion(token_ids: list[int], eos_ids: set[int]) -> tuple[list[int], bool]:
    """Remove the native stop and batch padding. A row without a stop is incomplete."""
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            return token_ids[:index], False
    return token_ids, True


def _digest(value) -> str:
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _adapter_identity(source: str, revision: str | None) -> dict:
    path = Path(source)
    if path.is_dir():
        if revision is not None:
            raise ValueError("--adapter-revision is only for a Hub adapter")
        return {
            "id": source,
            "weights_sha256": _sha256(path / "adapter_model.safetensors"),
            "config_sha256": _sha256(path / "adapter_config.json"),
        }
    commit = HfApi().model_info(source, revision=revision).sha
    if not commit:
        raise ValueError(f"No Hub revision resolved for adapter {source!r}")
    return {"id": source, "revision": commit}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Evaluation JSONL path")
    parser.add_argument("--output", type=Path, required=True, help="Report JSON path, or directory with --suite")
    parser.add_argument("--suite", action="store_true", help="Score the base and up to two adapters on the same input")
    parser.add_argument("--adapter", action="append", default=[], help="Local LoRA directory or Hub model ID")
    parser.add_argument("--adapter-revision", help="Optional Hub revision when specifying one adapter")
    parser.add_argument("--batch-size", type=int, default=8)
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="Seed for single-model evaluation (default: 42)")
    seeds.add_argument("--seeds", help="Comma-separated suite seeds (default: 42,43,44)")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows for a smoke run")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0, help="Use 0 for greedy decoding")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.max_new_tokens) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--batch-size, --max-new-tokens and --limit must be positive")
    if len(args.adapter) > (2 if args.suite else 1):
        parser.error("Specify up to two adapters in suite mode or one in single-model mode")
    if (args.suite and args.seed is not None) or (not args.suite and args.seeds is not None):
        parser.error("Use --seeds for suite evaluation and --seed for single-model evaluation")
    try:
        args.seeds = (
            tuple(map(int, (args.seeds or "42,43,44").split(",")))
            if args.suite
            else (42 if args.seed is None else args.seed,)
        )
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Seeds must be distinct nonnegative 32-bit integers")
    if not isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    if args.adapter_revision and len(args.adapter) != 1:
        parser.error("--adapter-revision requires exactly one --adapter")
    return args


def _evaluate(
    model, tokenizer, cases: list[Case], prompts: list[list[int]], args: argparse.Namespace, seed: int
) -> tuple[list[dict], float]:
    order = sorted(range(len(cases)), key=lambda index: len(prompts[index]))
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    if not eos_ids:
        raise ValueError("The model needs a native EOS to detect incomplete completions")
    do_sample = args.temperature > 0
    settings = {"temperature": args.temperature, "top_k": 0, "top_p": 1.0} if do_sample else {}
    seconds = 0.0
    results = {}
    with torch.inference_mode():
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            encoded = tokenizer.pad(
                {"input_ids": [prompts[index] for index in indices]}, padding=True, return_tensors="pt"
            ).to(model.device)
            batch = start // args.batch_size
            torch.manual_seed(int.from_bytes(sha256(f"{seed}:{batch}".encode()).digest()[:8], "big"))
            torch.cuda.synchronize(model.device)
            started = perf_counter()
            output = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                return_dict_in_generate=False,
                pad_token_id=tokenizer.pad_token_id,
                **settings,
            )
            torch.cuda.synchronize(model.device)
            elapsed = perf_counter() - started
            seconds += elapsed
            continuations = output[:, encoded["input_ids"].size(1) :].tolist()
            for index, continuation in zip(indices, continuations, strict=True):
                case = cases[index]
                tokens, truncated = split_completion(continuation, eos_ids)
                response = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                results[index] = {
                    "id": case.id,
                    "intent": case.answer["intent"],
                    "scenario": case.scenario,
                    "messages": case.messages,
                    "input_tokens": len(prompts[index]),
                    "output_tokens": len(tokens),
                    "output_tokens_sha256": _digest(tokens),
                    "batch_latency_seconds": elapsed,
                    **score_answer(response, case.answer, utterance=case.messages[1]["content"], truncated=truncated),
                }
            logger.info("Scored %d/%d cases (seed %d)", len(results), len(cases), seed)
    return [results[index] for index in range(len(cases))], seconds


def _load_model_and_tokenizer():
    if not torch.cuda.is_available():
        raise RuntimeError("MASSIVE inference requires a CUDA device that can load Ministral 3 8B in BF16")
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False, padding_side="left"
    )
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        device_map={"": "cuda:0"},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )
    finalize_loaded_model(model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = model.generation_config.pad_token_id
    if tokenizer.pad_token_id is None:
        raise ValueError("The pinned tokenizer/model configuration must declare a padding token")
    return model, tokenizer


def _load_adapter(model, name: str, adapter: dict):
    revision = adapter.get("revision")
    config = PeftConfig.from_pretrained(adapter["id"], revision=revision)
    if (
        not isinstance(config, LoraConfig)
        or config.base_model_name_or_path != MODEL_ID
        or config.revision not in (None, MODEL_REVISION)
    ):
        raise ValueError(f"Adapter {adapter['id']!r} must be LoRA for the pinned Ministral base")
    kwargs = {"adapter_name": name, "revision": revision, "strict_adapter_check": "error"}
    if isinstance(model, PeftModel):
        model.load_adapter(adapter["id"], **kwargs)
        model.set_adapter(name, inference_mode=True)
        return model
    return PeftModel.from_pretrained(model, adapter["id"], config=config, **kwargs)


def _write_report(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    logger.info("Wrote MASSIVE report to %s", path)


def main() -> None:
    args = _parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cases = load_cases(args.input)[: args.limit]
    data = {"path": str(args.input), "sha256": _sha256(args.input), "limit": args.limit}
    adapters = [
        (f"adapter-{index}", _adapter_identity(source, args.adapter_revision))
        for index, source in enumerate(args.adapter, start=1)
    ]
    variants = [("base", None), *adapters] if args.suite or not adapters else adapters
    files = {
        name: {seed: args.output / f"{name}-seed-{seed}.json" if args.suite else args.output for seed in args.seeds}
        for name, _ in variants
    }
    paired_report = args.output / "paired.json" if args.suite else None
    paths = [path for reports in files.values() for path in reports.values()]
    if paired_report is not None:
        paths.append(paired_report)
    if existing := next((path for path in paths if path.exists()), None):
        raise FileExistsError(f"Use a fresh report location; {existing} already exists")

    started = perf_counter()
    model, tokenizer = _load_model_and_tokenizer()
    model_load_seconds = perf_counter() - started
    prompts = [
        tokenizer.apply_chat_template(case.messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        for case in cases
    ]
    data["prompt_tokens_sha256"] = _digest(prompts)
    model_metadata = {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "gpu": torch.cuda.get_device_name(model.device),
    }
    for name, adapter in variants:
        started = perf_counter()
        if adapter is not None:
            model = _load_adapter(model, name, adapter)
        model.eval()
        adapter_load_seconds = perf_counter() - started if adapter is not None else None
        for seed in args.seeds:
            results, generation_seconds = _evaluate(model, tokenizer, cases, prompts, args, seed)
            report = {
                "model": model_metadata,
                "adapter": adapter,
                "data": data,
                "decoding": {
                    "seed": seed,
                    "temperature": args.temperature,
                    "top_k": 0 if args.temperature > 0 else None,
                    "top_p": 1.0 if args.temperature > 0 else None,
                    "batch_size": args.batch_size,
                    "max_new_tokens": args.max_new_tokens,
                },
                "metrics": {
                    **summarize(results),
                    "model_load_seconds": model_load_seconds,
                    "adapter_load_seconds": adapter_load_seconds,
                    "generation_seconds": generation_seconds,
                    "median_output_tokens": median(case["output_tokens"] for case in results),
                },
                **_breakdowns(results),
                "cases": results,
            }
            _write_report(files[name][seed], report)

    if paired_report is not None:
        _write_report(
            paired_report,
            {
                "data": data,
                "case_ids": [case.id for case in cases],
                "seeds": args.seeds,
                "reports": {name: {seed: path.name for seed, path in rows.items()} for name, rows in files.items()},
            },
        )


if __name__ == "__main__":
    main()
