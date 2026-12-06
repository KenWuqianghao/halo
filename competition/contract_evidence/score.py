"""Score ContractNLI labels and citations from model text."""

import json
from collections import Counter

LABELS = ("E", "C", "N")


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("A response cannot repeat a statement key.")
    return result


def decode(response: str, statement_count: int, span_count: int) -> dict[str, tuple[str, set[int]]]:
    """Accept only explicit, unambiguous decisions and in-range evidence IDs."""
    text = response.strip()
    if text.startswith("```json\n") and text.endswith("\n```"):
        text = text.removeprefix("```json\n").removesuffix("\n```")
    try:
        payload = json.loads(text, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        return {}
    expected = {str(index) for index in range(1, statement_count + 1)}
    if not isinstance(payload, dict) or not payload.keys() <= expected:
        return {}
    decisions = {}
    for key, value in payload.items():
        if not isinstance(value, list) or len(value) != 2:
            continue
        choice, citations = value
        if choice not in LABELS or not isinstance(citations, list) or bool(citations) != (choice != "N"):
            continue
        if any(type(index) is not int or not 1 <= index <= span_count for index in citations):
            continue
        unique = set(citations)
        if len(unique) == len(citations):
            decisions[key] = (choice, unique)
    return decisions


def _f1(true_positive: int, false_positive: int, false_negative: int) -> float:
    denominator = 2 * true_positive + false_positive + false_negative
    return 2 * true_positive / denominator if denominator else 0.0


def metrics(rows: list[dict], responses: list[str]) -> dict:
    """Compute one set of decision and evidence metrics over the document set."""
    correct: Counter = Counter()
    totals: Counter = Counter()
    predicted: Counter = Counter()
    joint: Counter = Counter()
    sources: dict[str, Counter] = {}
    valid = evidence_tp = evidence_fp = evidence_fn = absent_with_citations = 0
    for row, response in zip(rows, responses, strict=True):
        group = sources.setdefault(row["source"], Counter())
        answers = decode(response, len(row["gold"]), row["span_count"])
        for key, (truth, ids) in row["gold"].items():
            choice, citations = answers.get(key, (None, set()))
            spans = set(ids)
            totals[truth] += 1
            group["total"] += 1
            valid += choice is not None
            predicted[choice] += 1
            if choice == truth:
                correct[truth] += 1
                group["label_correct"] += 1
                if citations == spans:
                    joint[truth] += 1
                    group["joint_correct"] += 1
            if truth == "N":
                absent_with_citations += bool(citations)
            else:
                evidence_tp += len(citations & spans)
                evidence_fp += len(citations - spans)
                evidence_fn += len(spans - citations)
    by_label = {
        label: {
            "total": totals[label],
            "predicted": predicted[label],
            "correct": correct[label],
            "joint_correct": joint[label],
            "f1": _f1(correct[label], predicted[label] - correct[label], totals[label] - correct[label]),
        }
        for label in LABELS
    }
    return {
        "total": totals.total(),
        "valid": valid,
        "label_correct": correct.total(),
        "joint_correct": joint.total(),
        "macro_f1": sum(row["f1"] for row in by_label.values()) / len(LABELS),
        "evidence_f1": _f1(evidence_tp, evidence_fp, evidence_fn),
        "evidence_counts": {"tp": evidence_tp, "fp": evidence_fp, "fn": evidence_fn},
        "absent_with_citations": absent_with_citations,
        "by_label": by_label,
        "by_source": {source: dict(group) for source, group in sources.items()},
    }


def advances(base: dict, adapter: dict) -> bool:
    """Require a development gain of three percentage points in both metrics."""
    return all(adapter[key] - base[key] >= 0.03 - 1e-12 for key in ("macro_f1", "evidence_f1"))
