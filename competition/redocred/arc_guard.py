"""Score a fixed ARC-Challenge choice-ranking control for the Re-DocRED adapter."""

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path

import pyarrow.parquet as pq
import torch

logger = logging.getLogger(__name__)

SOURCE_REVISION = "210d026faf9955653af8916fad021475a3f00453"
SOURCE_URL = (
    f"https://huggingface.co/datasets/allenai/ai2_arc/resolve/{SOURCE_REVISION}"
    "/ARC-Challenge/test-00000-of-00001.parquet"
)
SOURCE_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
SOURCE_ROWS = 1172
SUBSET_SALT = "halo-npm-semver-arc-challenge-v1"
SUBSET_SIZE = 100
EXCLUDE_FILE_FIRST = 100
EXCLUDE_HASH_FIRST = 200
SYSTEM_PROMPT = "Answer the science question. Reply with exactly one of the displayed option labels."
ASSISTANT_OPENER = "<|start|>assistant"
FINAL = "<|channel|>final<|message|>"


@dataclass(frozen=True)
class Case:
    id: str
    messages: list[dict[str, str]]
    labels: tuple[str, ...]
    answer: str


def _digest(value) -> str:
    data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return sha256(data).hexdigest()


def load_cases(source: Path) -> tuple[list[Case], dict]:
    """Verify the ARC test shard and exclude the three previously used samples."""
    with source.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError(f"ARC-Challenge Parquet does not match the pinned source {SOURCE_URL}")
    rows = pq.read_table(source, columns=["id", "question", "choices", "answerKey"]).to_pylist()
    ids = [row["id"] for row in rows]
    if len(ids) != SOURCE_ROWS or len(set(ids)) != SOURCE_ROWS or any(not case_id for case_id in ids):
        raise ValueError("Expected 1,172 unique official ARC-Challenge test IDs")
    hash_order = sorted(rows, key=lambda row: (sha256(f"{SUBSET_SALT}:{row['id']}".encode()).digest(), row["id"]))
    excluded = set(ids[:EXCLUDE_FILE_FIRST]) | {row["id"] for row in hash_order[:EXCLUDE_HASH_FIRST]}
    selected = [row for row in hash_order if row["id"] not in excluded][:SUBSET_SIZE]
    cases = []
    for row in selected:
        labels = tuple(row["choices"]["label"])
        texts = row["choices"]["text"]
        question = row["question"].strip()
        if (
            not question
            or len(labels) < 2
            or len(labels) != len(set(labels))
            or len(labels) != len(texts)
            or not all(label and text.strip() for label, text in zip(labels, texts, strict=True))
            or row["answerKey"] not in labels
        ):
            raise ValueError(f"Invalid ARC-Challenge question or options for {row['id']}")
        choices = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts, strict=True))
        user = f"{question}\n\n{choices}"
        if "<|" in user:
            raise ValueError(f"ARC-Challenge question contains a Harmony control sequence: {row['id']}")
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        cases.append(Case(row["id"], messages, labels, row["answerKey"]))
    if len(cases) != SUBSET_SIZE:
        raise ValueError("ARC-Challenge subset is incomplete")
    return cases, {
        "source_url": SOURCE_URL,
        "source_revision": SOURCE_REVISION,
        "source_sha256": SOURCE_SHA256,
        "subset_salt": SUBSET_SALT,
        "excluded_file_first": EXCLUDE_FILE_FIRST,
        "excluded_hash_first": EXCLUDE_HASH_FIRST,
        "unique_excluded_count": len(excluded),
        "excluded_ids_sha256": _digest(sorted(excluded)),
        "subset_sha256": _digest([case.id for case in cases]),
        "cases": len(cases),
    }


def build_final_context(tokenizer, prompt: list[int]) -> list[int]:
    """Condition choice scoring on Harmony's final channel after the native assistant opener."""
    opener = tokenizer.encode(ASSISTANT_OPENER, add_special_tokens=False)
    if not opener or prompt[-len(opener) :] != opener:
        raise ValueError("The native Harmony prompt must end with the assistant opener")
    header = tokenizer.encode(FINAL, add_special_tokens=False)
    decoded = tokenizer.decode(header, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decoded != FINAL:
        raise ValueError("The pinned tokenizer does not preserve the Harmony final-channel header")
    return prompt + header


def choice_token_ids(tokenizer, labels: tuple[str, ...]) -> list[int]:
    """Require one exact answer token per displayed label after the native final header."""
    header = tokenizer.encode(FINAL, add_special_tokens=False)
    choices = []
    for label in labels:
        complete = tokenizer.encode(FINAL + label, add_special_tokens=False)
        if complete[: len(header)] != header or len(complete) != len(header) + 1:
            raise ValueError(f"Choice {label!r} must append exactly one token to the Harmony final header")
        suffix = complete[len(header) :]
        decoded = tokenizer.decode(suffix, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if decoded != label:
            raise ValueError(f"Choice token does not preserve the exact label {label!r}")
        choices.append(suffix[0])
    if len(set(choices)) != len(choices):
        raise ValueError("Multiple choice labels share a token")
    return choices


def rank_choices(logits: torch.Tensor, token_indices: list[int], labels: tuple[str, ...]) -> tuple[str, bool]:
    """Rank only displayed labels and pick the first source option on exact ties."""
    values = logits[token_indices]
    if not values.isfinite().all().item():
        raise ValueError("An ARC choice has a nonfinite logit")
    best = values.argmax().item()
    tied = values.eq(values[best]).sum().item() > 1
    return labels[best], tied


def evaluate(model, tokenizer, cases, prompts, choice_ids, *, batch_size: int) -> list[dict]:
    """Score all choices in one forward per length-sorted batch without generating text."""
    if tokenizer.padding_side != "left" or tokenizer.pad_token_id is None:
        raise ValueError("ARC choice scoring requires the shared left-padding GPT-OSS tokenizer")
    order = sorted(range(len(cases)), key=lambda index: (len(prompts[index]), index))
    vocabulary = sorted({token for options in choice_ids for token in options})
    choice_positions = {token: index for index, token in enumerate(vocabulary)}
    token_tensor = torch.tensor(vocabulary, device=model.device)
    results = {}
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            encoded = tokenizer.pad(
                {"input_ids": [prompts[index] for index in indices]}, padding=True, return_tensors="pt"
            ).to(model.device)
            attention = encoded["attention_mask"]
            positions = (attention.long().cumsum(dim=-1) - 1).masked_fill(attention == 0, 0)
            logits = model(
                **encoded, position_ids=positions, use_cache=False, logits_to_keep=1, return_dict=True
            ).logits
            if logits.shape[:2] != (len(indices), 1):
                raise RuntimeError("Expected one next-token logits row per ARC question")
            available = logits[:, 0].index_select(dim=-1, index=token_tensor).float().cpu()
            for index, logits_row in zip(indices, available, strict=True):
                case = cases[index]
                options = [choice_positions[token] for token in choice_ids[index]]
                selected, tied = rank_choices(logits_row, options, case.labels)
                results[index] = {"id": case.id, "correct": selected == case.answer, "tied": tied}
            logger.info("Scored %d/%d ARC questions", len(results), len(cases))
    return [results[index] for index in range(len(cases))]


def _summarize(results: list[dict]) -> dict:
    correct = sum(row["correct"] for row in results)
    return {
        "count": len(results),
        "correct": correct,
        "accuracy": correct / len(results),
        "ties": sum(row["tied"] for row in results),
    }


def _paired(base: list[dict], adapter: list[dict]) -> dict:
    counts = {"both_correct": 0, "adapter_only": 0, "base_only": 0, "both_wrong": 0}
    for left, right in zip(base, adapter, strict=True):
        if left["id"] != right["id"]:
            raise ValueError("ARC reports do not share the same question order")
        outcome = {
            (True, True): "both_correct",
            (False, True): "adapter_only",
            (True, False): "base_only",
            (False, False): "both_wrong",
        }[left["correct"], right["correct"]]
        counts[outcome] += 1
    counts["net_correct_delta"] = counts["adapter_only"] - counts["base_only"]
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Pinned local ARC-Challenge test Parquet")
    parser.add_argument("--output", type=Path, help="Fresh JSON report path")
    parser.add_argument("--adapter", help="Optional local LoRA adapter directory or pinned Hub source")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--verify-input", action="store_true", help="Verify the pinned sample without loading a model")
    args = parser.parse_args()
    if args.batch_size < 1 or (not args.verify_input and args.output is None):
        parser.error("--batch-size must be positive and --output is required for evaluation")
    if args.output and args.output.exists():
        raise FileExistsError(args.output)

    cases, data = load_cases(args.source)
    if args.verify_input:
        sys.stdout.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
        return

    from competition.redocred import evaluate as redocred  # noqa: PLC0415

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if redocred.FINAL != FINAL:
        raise RuntimeError("The relation evaluator and ARC guard must use the same Harmony final-channel marker")
    identity = redocred.adapter_identity(args.adapter) if args.adapter else None
    model, tokenizer = redocred.load_model_and_tokenizer()
    model.eval()
    prompts = [build_final_context(tokenizer, redocred.render_prompt(tokenizer, case.messages)) for case in cases]
    option_ids = [choice_token_ids(tokenizer, case.labels) for case in cases]
    data["prompt_tokens_sha256"] = _digest(prompts)
    data["choice_tokens_sha256"] = _digest(option_ids)
    data["chat_template_sha256"] = sha256(tokenizer.chat_template.encode()).hexdigest()
    data["choices"] = sum(map(len, option_ids))
    model_info = {
        "id": redocred.MODEL_ID,
        "revision": redocred.MODEL_REVISION,
        "reasoning_effort": redocred.REASONING_EFFORT,
        "attention": model.config._attn_implementation,
        "gpu": torch.cuda.get_device_name(model.device),
    }
    base = evaluate(model, tokenizer, cases, prompts, option_ids, batch_size=args.batch_size)
    post = None
    if identity is not None:
        model = redocred.load_adapter(model, "arc-paired", identity).eval()
        post = evaluate(model, tokenizer, cases, prompts, option_ids, batch_size=args.batch_size)
    report = {
        "data": data,
        "model": model_info,
        "adapter": identity,
        "scoring": {
            "batch_size": args.batch_size,
            "method": "rank displayed one-token labels by conditional next-token logits after Harmony final header",
            "tie_break": "first displayed option in official order",
        },
        "metrics": {
            "base": _summarize(base),
            "adapter": _summarize(post) if post is not None else None,
            "paired": _paired(base, post) if post is not None else None,
        },
        "cases": {"base": base, "adapter": post},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
