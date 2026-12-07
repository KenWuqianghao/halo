"""Only the final user-facing segment supplies a FEN candidate."""

import pytest

from competition.muse_chess.evaluate import answer_text

EXAMPLE = "7k/8/8/8/8/8/8/K7"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (f"{EXAMPLE}<|eot|>", EXAMPLE),
        (f" to=user<|message|>{EXAMPLE}<|eot|>", EXAMPLE),
        (f" to=self<|message|>thinking<|eom|><|start|>assistant to=user<|message|>{EXAMPLE}<|eot|>", EXAMPLE),
        (f" to=self<|message|>{EXAMPLE}<|eom|>", ""),
        (f"```\n{EXAMPLE}\n```", f"```\n{EXAMPLE}\n```"),
    ],
)
def test_only_user_facing_answer_is_returned(raw, expected):
    assert answer_text(raw) == expected
