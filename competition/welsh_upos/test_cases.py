"""Check Welsh UPOS case construction against small CoNLL-U sentences."""

import pytest

from competition.welsh_upos.cases import build_cases, parse_conllu


def _sentence(source_id: str, words: str, tags: str) -> str:
    lines = [f"# sent_id = {source_id}"]
    for index, (word, tag) in enumerate(zip(words.split(), tags.split(), strict=True), 1):
        lines.append(f"{index}\t{word}\t_\t{tag}\t_\t_\t_\t_\t_\t_")
    return "\n".join(lines)


def test_parser_retains_repeated_words_and_only_syntactic_token_rows():
    source = (
        "# sent_id = sample\n"
        "1-2\tyn'o\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tyn\t_\tADP\t_\t_\t_\t_\t_\t_\n"
        "2\to\t_\tPRON\t_\t_\t_\t_\t_\t_\n"
        "2.1\tmissing\t_\tAUX\t_\t_\t_\t_\t_\t_\n"
        "3\tyn\t_\tPART\t_\t_\t_\t_\t_\t_"
    )
    (sentence,) = parse_conllu(source)
    assert sentence.source_id == "sample"
    assert sentence.tokens == ("yn", "o", "yn")
    assert sentence.tags == ("ADP", "PRON", "PART")


def test_builder_preserves_test_and_excludes_lower_priority_overlaps():
    copied = "yn ysgol bach dyma'r disgybl sy'n rhedeg dros yr afon"
    reference = _sentence("copy", copied, "ADP NOUN ADJ ADV NOUN SCONJ VERB ADP DET NOUN")
    similar = _sentence("near", copied.replace("afon", "bont"), "ADP NOUN ADJ ADV NOUN SCONJ VERB ADP DET NOUN")
    train = "\n\n".join(
        [
            reference,
            similar,
            _sentence("dev-copy", "Siarad hwyl", "VERB NOUN"),
            _sentence("unique", "ailddefnyddio data", "VERB NOUN"),
        ]
    )
    dev = "\n\n".join([reference, _sentence("unique", "siarad hwyl", "VERB NOUN")])
    test = "\n\n".join([reference, _sentence("repeat", copied, "ADP NOUN ADJ ADV NOUN SCONJ VERB ADP DET NOUN")])
    rows, audit = build_cases({"train": train, "dev": dev, "test": test})
    assert [row["id"] for row in rows["test"]] == ["test:copy", "test:repeat"]
    assert [row["id"] for row in rows["dev"]] == ["dev:unique"]
    assert [row["id"] for row in rows["train"]] == ["train:unique"]
    assert audit["splits"]["train"]["removed_exact"] == 2
    assert audit["splits"]["train"]["removed_near"] == 1


def test_lookup_uses_train_only_and_breaks_ties_by_tag():
    rows, _ = build_cases(
        {
            "train": _sentence("a", "yn yn yn cath cath", "PART ADP NOUN NOUN NOUN"),
            "dev": _sentence("a", "chwarae hwyl", "VERB INTJ"),
            "test": _sentence("a", "YN chwarae gwahanol", "PART VERB ADJ"),
        }
    )
    training = rows["train"][0]
    held_out = rows["test"][0]
    assert training["messages"][-1] == {"role": "assistant", "content": "PART ADP NOUN NOUN NOUN"}
    assert [message["role"] for message in held_out["messages"]] == ["user"]
    assert '1. "YN"' in held_out["messages"][0]["content"]
    assert '2. "chwarae"' in held_out["messages"][0]["content"]
    assert held_out["tags"] == ["PART", "VERB", "ADJ"]
    assert held_out["lookup"] == ["ADP", "NOUN", "NOUN"]
    assert held_out["unseen"] == [False, True, True]


def test_parser_rejects_missing_or_invalid_upos():
    with pytest.raises(ValueError, match="UPOS"):
        parse_conllu(_sentence("invalid", "alarch", "_"))


def test_training_suggestion_excludes_the_same_sentence():
    rows, _ = build_cases(
        {
            "train": "\n\n".join(
                [
                    _sentence("own", "cerdded", "VERB"),
                    _sentence("other", "ci cath", "NOUN NOUN"),
                ]
            ),
            "dev": _sentence("dev", "cerdded eto", "VERB ADV"),
            "test": _sentence("test", "cerdded ymlaen", "VERB ADV"),
        }
    )
    own = next(case for case in rows["train"] if case["id"] == "train:own")
    assert own["lookup"] == ["NOUN"]
    assert own["unseen"] == [True]
    assert '"cerdded" NOUN' in own["messages"][0]["content"]
    assert rows["dev"][0]["lookup"][0] == "VERB"
    assert '"cerdded" VERB' in rows["test"][0]["messages"][0]["content"]
