"""Shared CLEVR-CoGenT count prompt and metrics."""

import math
from collections import Counter
from collections.abc import Sequence

ANSWER_LABELS = tuple("ABCDEFGHIJK")
ANSWER_MAPPING = ", ".join(f"{label}={count}" for count, label in enumerate(ANSWER_LABELS))


def question_prompt(question: str) -> str:
    """Return the user prompt shared by training and both evaluation modes."""
    return f"Answer the counting question with the letter for the count only.\n{ANSWER_MAPPING}\nQuestion: {question}"


def predict_count(logits: Sequence[float]) -> int:
    """Choose the count with the largest A–K logit, taking the first label on a tie."""
    if len(logits) != len(ANSWER_LABELS) or not all(math.isfinite(logit) for logit in logits):
        raise ValueError(f"Expected {len(ANSWER_LABELS)} finite answer logits.")
    return max(range(len(logits)), key=logits.__getitem__)


def summarize(predictions: Sequence[dict]) -> dict:
    """Compute exact accuracy, mean absolute error and per-count recall."""
    if not predictions:
        raise ValueError("Cannot score an empty split.")
    seen = set()
    support: Counter[int] = Counter()
    hits: Counter[int] = Counter()
    absolute_error = 0
    counts = range(len(ANSWER_LABELS))
    for row in predictions:
        row_id, label, prediction = row["id"], row["label"], row["prediction"]
        if (
            not isinstance(row_id, str)
            or not row_id
            or row_id in seen
            or type(label) is not int
            or label not in counts
            or type(prediction) is not int
            or prediction not in counts
        ):
            raise ValueError(f"Invalid or duplicate count prediction for {row_id!r}.")
        seen.add(row_id)
        support[label] += 1
        if prediction == label:
            hits[label] += 1
        absolute_error += abs(prediction - label)

    total = len(predictions)
    correct = sum(hits.values())
    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "mean_absolute_error": absolute_error / total,
        "per_count": {
            str(label): {
                "correct": hits[label],
                "total": support[label],
                "recall": hits[label] / support[label] if support[label] else None,
            }
            for label in counts
        },
    }
