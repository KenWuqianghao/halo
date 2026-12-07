"""Compare exact Re-DocRED triples from GPT-OSS 20B and its LoRA adapters."""

import argparse
import json
import logging
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from hashlib import file_digest, sha256
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import LoraConfig, PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

from competition.redocred.train import PROMPT_DATE, REASONING_EFFORT, load_training_recipe
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)

MODEL_ID = "openai/gpt-oss-20b"
MODEL_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
FINAL = "<|channel|>final<|message|>"
RETURN = "<|return|>"
NONFINAL = re.compile(
    r"(?:<\|channel\|>(?:analysis|commentary)<\|message\|>(?:(?!<\|).)*<\|end\|><\|start\|>assistant)*",
    re.DOTALL,
)
JSON_FENCE = re.compile(r"```json[ \t]*\r?\n(.*?)\r?\n```", re.DOTALL | re.IGNORECASE)

type Triple = tuple[int, str, int]


@dataclass(frozen=True)
class Case:
    id: str
    messages: list[dict[str, str]]
    entity_count: int
    relation_ids: frozenset[str]
    gold: tuple[Triple, ...]
    cross_sentence_gold: tuple[Triple, ...]


def parse_harmony_final(response: str, *, truncated: bool = False) -> str | None:
    """Read one native assistant final message ending with <|return|>."""
    prefix, marker, tail = response.partition(FINAL)
    text = tail.partition("<|")[0]
    if not truncated and marker and NONFINAL.fullmatch(prefix) and tail == text + RETURN:
        return text
    return None


def _check_triples(value, entity_count: int, relation_ids: Collection[str]) -> list[Triple] | None:
    if not isinstance(value, list):
        return None
    triples = []
    for entry in value:
        if not isinstance(entry, list) or len(entry) != 3:
            return None
        source, relation, destination = entry
        if (
            type(source) is not int
            or type(destination) is not int
            or not 0 <= source < entity_count
            or not 0 <= destination < entity_count
            or not isinstance(relation, str)
            or relation not in relation_ids
        ):
            return None
        triples.append((source, relation, destination))
    return triples if len(set(triples)) == len(triples) else None


def parse_triples(text: str, *, entity_count: int, relation_ids: Collection[str]) -> list[Triple] | None:
    """Accept one JSON array, optionally in one JSON fence, with unique in-scope triples."""
    text = text.strip()
    if fence := JSON_FENCE.fullmatch(text):
        text = fence[1]
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return _check_triples(value, entity_count, relation_ids)


def score_completion(response: str, case: Case, *, truncated: bool = False, unknown_token: bool = False) -> dict:
    """Score exact directed triples. An invalid row contributes no predicted triples."""
    final = parse_harmony_final(response, truncated=truncated)
    prediction = (
        parse_triples(final, entity_count=case.entity_count, relation_ids=case.relation_ids)
        if final is not None and not unknown_token
        else None
    )
    gold = set(case.gold)
    predicted = set(prediction or ())
    return {
        "id": case.id,
        "gold": case.gold,
        "cross_sentence_gold": case.cross_sentence_gold,
        "prediction": prediction,
        "raw_final_text": final,
        "response": response,
        "valid": prediction is not None,
        "truncated": truncated,
        "unknown_token": unknown_token,
        "exact": prediction is not None and predicted == gold,
        "matched": len(predicted & gold),
    }


def _triple_metrics(matched: int, predicted: int, gold: int) -> dict:
    return {
        "matched": matched,
        "predicted": predicted,
        "gold": gold,
        "precision": matched / predicted if predicted else 0.0,
        "recall": matched / gold if gold else 0.0,
        "f1": 2 * matched / (predicted + gold) if predicted + gold else 0.0,
    }


def summarize(results: list[dict], relation_ids: Collection[str]) -> dict:
    """Compute document-level validity and micro metrics over all document-triple pairs."""
    valid = sum(result["valid"] for result in results)
    truncated = sum(result["truncated"] for result in results)
    gold, predicted, matched = Counter(), Counter(), Counter()
    cross_matched = cross_gold = 0
    for result in results:
        target = set(result["gold"])
        prediction = set(result["prediction"] or ())
        gold.update(relation for _, relation, _ in target)
        predicted.update(relation for _, relation, _ in prediction)
        matched.update(relation for _, relation, _ in target & prediction)
        cross_gold += len(result["cross_sentence_gold"])
        cross_matched += len(prediction.intersection(result["cross_sentence_gold"]))
    total = _triple_metrics(sum(matched.values()), sum(predicted.values()), sum(gold.values()))
    count = len(results)
    exact = sum(result["exact"] for result in results)
    return {
        "count": count,
        "valid": valid,
        "valid_rate": valid / count,
        "truncated": truncated,
        "truncated_rate": truncated / count,
        "malformed": count - valid - truncated,
        "exact_documents": exact,
        "document_exact_match": exact / count,
        "matched": total["matched"],
        "predicted": total["predicted"],
        "gold": total["gold"],
        "micro_precision": total["precision"],
        "micro_recall": total["recall"],
        "micro_f1": total["f1"],
        "by_relation": {
            relation: _triple_metrics(matched[relation], predicted[relation], gold[relation])
            for relation in sorted(relation_ids)
        },
        "cross_sentence": {
            "matched": cross_matched,
            "gold": cross_gold,
            "recall": cross_matched / cross_gold if cross_gold else None,
        },
    }


def load_cases(path: Path) -> list[Case]:
    """Read unique documents with shared instructions and validated gold outside the prompt."""
    cases = []
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} is not an evaluation object")
            case_id = row.get("id")
            if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
                raise ValueError(f"Line {line_number} has a missing or duplicate case ID: {case_id!r}")
            messages = row.get("messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 2
                or any(
                    not isinstance(message, dict)
                    or message.keys() != {"role", "content"}
                    or message["role"] != role
                    or not isinstance(message["content"], str)
                    or not message["content"].strip()
                    or "<|" in message["content"]
                    for message, role in zip(messages, ("system", "user"), strict=True)
                )
            ):
                raise ValueError(f"Case {case_id!r} must contain exactly a system message and a user message")
            entity_count = row.get("entity_count")
            if type(entity_count) is not int or entity_count < 0:
                raise ValueError(f"Case {case_id!r} has a malformed entity count")
            relations = row.get("relation_ids")
            if (
                not isinstance(relations, list)
                or not relations
                or any(
                    not isinstance(relation, str) or not re.fullmatch(r"P[1-9][0-9]*", relation)
                    for relation in relations
                )
                or len(set(relations)) != len(relations)
            ):
                raise ValueError(f"Case {case_id!r} has a malformed relation catalog")
            catalog = frozenset(relations)
            if cases and (catalog != cases[0].relation_ids or messages[0] != cases[0].messages[0]):
                raise ValueError(f"Case {case_id!r} must use the same system instructions and relation catalog")
            gold = _check_triples(row.get("gold"), entity_count, catalog)
            cross_sentence = _check_triples(row.get("cross_sentence_gold"), entity_count, catalog)
            if gold is None or cross_sentence is None:
                raise ValueError(f"Case {case_id!r} has malformed gold triples")
            if not set(cross_sentence).issubset(gold):
                raise ValueError(f"Case {case_id!r} has cross-sentence triples outside its gold subset")
            cases.append(Case(case_id, messages, entity_count, catalog, tuple(gold), tuple(cross_sentence)))
            ids.add(case_id)
    if not cases:
        raise ValueError(f"No evaluation cases in {path}")
    return cases


def split_completion(token_ids: list[int], eos_ids: set[int]) -> tuple[list[int], bool]:
    """Keep the first native stop and drop batch padding, marking rows without a stop as truncated."""
    for index, token in enumerate(token_ids):
        if token in eos_ids:
            return token_ids[: index + 1], False
    return token_ids, True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Evaluation JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="Directory for one report per model and seed")
    parser.add_argument(
        "--adapter", action="append", default=[], help="LoRA directory or Hub ID to compare with the base"
    )
    parser.add_argument("--seeds", default="42", help="Comma-separated seeds, in comparison order")
    parser.add_argument("--temperature", type=float, default=0.0, help="Use 0 for greedy decoding")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    args = parser.parse_args(argv)
    if len(args.adapter) > 2:
        parser.error("Specify at most two adapters")
    if min(args.batch_size, args.max_new_tokens) < 1:
        parser.error("--batch-size and --max-new-tokens must be positive")
    if not isfinite(args.temperature) or args.temperature < 0:
        parser.error("--temperature must be finite and nonnegative")
    try:
        args.seeds = tuple(int(seed) for seed in args.seeds.split(","))
    except ValueError:
        parser.error("--seeds must be comma-separated integers")
    if len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must be distinct nonnegative 32-bit integers")
    return args


def _digest(value) -> str:
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def adapter_identity(source: str) -> dict:
    """Hash the files PEFT will load, resolving a public Hub adapter to one commit."""
    names = ("adapter_config.json", "adapter_model.safetensors")
    path = Path(source)
    if path.is_dir():
        revision = None
        files = [path / name for name in names]
    else:
        revision = HfApi().model_info(source).sha
        if not revision:
            raise ValueError(f"Could not resolve a Hub commit for adapter {source!r}")
        files = [Path(hf_hub_download(source, name, revision=revision)) for name in names]
    return {
        "id": source,
        "revision": revision,
        "config_sha256": _sha256(files[0]),
        "weights_sha256": _sha256(files[1]),
    }


def _base_weight_identity() -> dict:
    logger.info("Hashing the cached GPT-OSS weight shards")
    index = Path(
        hf_hub_download(MODEL_ID, "model.safetensors.index.json", revision=MODEL_REVISION, local_files_only=True)
    )
    names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
    return {
        "weights_index_sha256": _sha256(index),
        "weight_shards_sha256": {name: _sha256(index.parent / name) for name in names},
    }


def load_model_and_tokenizer():
    """Load the pinned GPT-OSS BF16 model with live sinks and the shared frozen Harmony template."""
    if not torch.cuda.is_available():
        raise RuntimeError("GPT-OSS inference requires a CUDA device with room for the BF16 base")
    recipe, template = load_training_recipe()
    if (recipe["model_name_or_path"], recipe["model_revision"]) != (MODEL_ID, MODEL_REVISION):
        raise ValueError("The training recipe must name the pinned GPT-OSS checkpoint")
    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, padding_side="left", trust_remote_code=False
    )
    tokenizer.chat_template = template
    model = from_pretrained_verified(
        AutoModelForCausalLM,
        MODEL_ID,
        excuse_task_head=False,
        revision=MODEL_REVISION,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager",
        quantization_config=Mxfp4Config(dequantize=True),
        output_router_logits=False,
        trust_remote_code=False,
    )
    finalize_loaded_model(model)
    if any(layer.mlp.experts.gate_up_proj.dtype != torch.bfloat16 for layer in model.model.layers):
        raise RuntimeError("GPT-OSS experts must be dequantized to BF16 before inference")
    model.eval()
    return model, tokenizer


def load_adapter(model, name: str, identity: dict):
    """Attach or select a strict LoRA checkpoint on the loaded base without merging its weights."""
    source, revision = identity["id"], identity["revision"]
    config = PeftConfig.from_pretrained(source, revision=revision)
    if (
        not isinstance(config, LoraConfig)
        or config.base_model_name_or_path != MODEL_ID
        or config.revision not in (None, MODEL_REVISION)
    ):
        raise ValueError(f"Adapter {source!r} must be LoRA for the pinned GPT-OSS base")
    kwargs = {"adapter_name": name, "revision": revision, "strict_adapter_check": "error"}
    if isinstance(model, PeftModel):
        model.load_adapter(source, **kwargs)
        model.set_adapter(name, inference_mode=True)
    else:
        model = PeftModel.from_pretrained(model, source, config=config, **kwargs)
    return model.eval()


def render_prompt(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    """Render only prompt turns with the frozen training template and low reasoning effort."""
    return tokenizer.apply_chat_template(
        messages, reasoning_effort=REASONING_EFFORT, tokenize=True, add_generation_prompt=True, return_dict=False
    )


def _evaluate(
    model, tokenizer, cases: list[Case], prompts: list[list[int]], args: argparse.Namespace, seed: int
) -> tuple[list[dict], float]:
    order = sorted(range(len(cases)), key=lambda index: len(prompts[index]))
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    if tokenizer.convert_tokens_to_ids(RETURN) not in eos_ids or tokenizer.pad_token_id is None:
        raise ValueError("The pinned GPT-OSS model must stop on <|return|> and declare a padding token")
    vocab_size = len(tokenizer)
    do_sample = args.temperature > 0
    sampling = {"temperature": args.temperature, "top_k": 0, "top_p": 1.0} if do_sample else {}
    results = {}
    seconds = 0.0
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
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=do_sample,
                use_cache=True,
                return_dict_in_generate=False,
                pad_token_id=tokenizer.pad_token_id,
                **sampling,
            )
            torch.cuda.synchronize(model.device)
            elapsed = perf_counter() - started
            seconds += elapsed
            continuations = generated[:, encoded["input_ids"].size(1) :].tolist()
            for index, continuation in zip(indices, continuations, strict=True):
                tokens, truncated = split_completion(continuation, eos_ids)
                response = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                results[index] = {
                    **score_completion(
                        response,
                        cases[index],
                        truncated=truncated,
                        unknown_token=any(token >= vocab_size for token in tokens),
                    ),
                    "prompt_tokens": len(prompts[index]),
                    "prompt_tokens_sha256": _digest(prompts[index]),
                    "output_tokens": len(tokens),
                    "output_tokens_sha256": _digest(tokens),
                    "batch_latency_seconds": elapsed,
                }
            logger.info("Scored %d/%d documents (seed %d)", len(results), len(cases), seed)
    return [results[index] for index in range(len(cases))], seconds


def _write_report(path: Path, payload: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    logger.info("Wrote %s", path)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cases = load_cases(args.input)
    adapters = [(f"adapter-{index}", adapter_identity(source)) for index, source in enumerate(args.adapter, start=1)]
    variants = [("base", None), *adapters]
    args.output.mkdir(parents=True, exist_ok=True)
    reports = {name: {seed: f"{name}-seed-{seed}.json" for seed in args.seeds} for name, _ in variants}
    paths = [args.output / report for seeds in reports.values() for report in seeds.values()]
    paired = args.output / "paired.json"
    if existing := next((path for path in [*paths, paired] if path.exists()), None):
        raise FileExistsError(f"Use an output directory without an existing {existing.name}")

    started = perf_counter()
    model, tokenizer = load_model_and_tokenizer()
    torch.cuda.synchronize(model.device)
    model_load_seconds = perf_counter() - started
    prompts = [render_prompt(tokenizer, case.messages) for case in cases]
    data = {
        "path": str(args.input),
        "sha256": _sha256(args.input),
        "prompt_tokens_sha256": _digest(prompts),
        "chat_template_sha256": sha256(tokenizer.chat_template.encode()).hexdigest(),
        "relation_ids": sorted(cases[0].relation_ids),
    }
    model_metadata = {
        "id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dtype": "bfloat16",
        "quantization": "mxfp4-dequantized",
        "attention": "eager",
        "experts": model.config._experts_implementation,
        "gpu": torch.cuda.get_device_name(model.device),
        **_base_weight_identity(),
    }
    for name, adapter in variants:
        started = perf_counter()
        if adapter is not None:
            model = load_adapter(model, name, adapter)
        adapter_load_seconds = perf_counter() - started if adapter is not None else None
        for seed in args.seeds:
            results, seconds = _evaluate(model, tokenizer, cases, prompts, args, seed)
            _write_report(
                args.output / reports[name][seed],
                {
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
                        "reasoning_effort": REASONING_EFFORT,
                        "prompt_date": PROMPT_DATE,
                    },
                    "metrics": {
                        **summarize(results, cases[0].relation_ids),
                        "generation_seconds": seconds,
                        "model_load_seconds": model_load_seconds,
                        "adapter_load_seconds": adapter_load_seconds,
                        "median_output_tokens": median(case["output_tokens"] for case in results),
                    },
                    "responses_sha256": _digest([(case["id"], case["response"]) for case in results]),
                    "cases": results,
                },
            )
    _write_report(
        paired, {"data": data, "case_ids": [case.id for case in cases], "seeds": args.seeds, "reports": reports}
    )


if __name__ == "__main__":
    main()
