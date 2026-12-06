"""Check exact ARC option tokens, channel framing, and stable ranking."""

import pytest
import torch

from competition.redocred.arc_guard import FINAL, build_final_context, choice_token_ids, rank_choices


class StubTokenizer:
    vocabulary = {"<|start|>assistant": [90, 91], FINAL: [92, 93, 94], "A": [10], "4": [14]}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        if text.startswith(FINAL) and text != FINAL:
            return self.vocabulary[FINAL] + self.vocabulary[text.removeprefix(FINAL)]
        return self.vocabulary[text]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return next(text for text, tokens in self.vocabulary.items() if tokens == ids)


def test_final_channel_is_appended_after_native_assistant_opening():
    tokenizer = StubTokenizer()
    assert build_final_context(tokenizer, [1, 2, 90, 91]) == [1, 2, 90, 91, 92, 93, 94]
    with pytest.raises(ValueError, match="assistant opener"):
        build_final_context(tokenizer, [1, 2, 92, 93, 94])


def test_choice_ids_accept_actual_numeric_labels_and_refuse_multi_token_options():
    tokenizer = StubTokenizer()
    assert choice_token_ids(tokenizer, ("A", "4")) == [10, 14]
    tokenizer.vocabulary = {**tokenizer.vocabulary, "B": [11, 12]}
    with pytest.raises(ValueError, match="exactly one token"):
        choice_token_ids(tokenizer, ("B",))


def test_rank_choices_does_not_consider_nondisplayed_labels_and_breaks_ties_in_source_order():
    logits = torch.tensor([100.0, -2.0, -2.0, -1.0])
    assert rank_choices(logits, [2, 1], ("C", "A")) == ("C", True)
    assert rank_choices(logits, [2, 3], ("C", "D")) == ("D", False)
