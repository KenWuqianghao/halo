"""Check literal MASSIVE spans, split isolation, and matched prompts."""

import json
from collections import Counter

import pytest

from competition.massive_intent.data import SYSTEM_PROMPT, build_record, parse_slots, prepare_splits, select_dev_screen


def _row(case_id, split, utterance, *, intent="play_music", annotated=None):
    return {
        "id": case_id,
        "scenario": intent.split("_", maxsplit=1)[0],
        "intent": intent,
        "partition": split,
        "locale": "en-US",
        "utt": utterance,
        "annot_utt": utterance if annotated is None else annotated,
    }


def test_slots_preserve_literals_and_multiplicity():
    utterance = "play AC/DC and AC/DC again"
    labeled = "play [artist_name : AC/DC] and [artist_name : AC/DC] again"
    assert parse_slots(utterance, labeled) == [
        {"name": "artist_name", "value": "AC/DC"},
        {"name": "artist_name", "value": "AC/DC"},
    ]
    with pytest.raises(ValueError, match="does not reconstruct"):
        parse_slots(utterance, labeled.replace("AC/DC", "ac/dc"))
    with pytest.raises(ValueError, match="annotation"):
        parse_slots("play track", "play [song_name: track]")
    with pytest.raises(ValueError, match="slot name"):
        parse_slots("play track", "play [invented : track]")


def test_base_and_adapter_receive_identical_unannotated_messages():
    source = _row("3", "test", "play Alone now", annotated="play [song_name : Alone] now")
    evaluation = build_record(source, training=False)
    training = build_record(source, training=True)
    assert set(training) == {"id", "messages"}
    assert set(evaluation) == {"id", "messages", "answer", "scenario", "intent"}
    assert evaluation["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "play Alone now"},
    ]
    assert training["messages"][:2] == evaluation["messages"]
    assert (
        json.loads(training["messages"][2]["content"])
        == evaluation["answer"]
        == {
            "intent": "play_music",
            "slots": [{"name": "song_name", "value": "Alone"}],
        }
    )


def test_deduplication_keeps_official_test_and_removes_lexical_near_duplicates_from_training():
    rows = [
        _row("1", "train", "play   music"),
        _row("2", "train", "could you please play music on this speaker"),
        _row("3", "dev", "the volume needs to be lower", intent="audio_volume_down"),
        _row("4", "test", "Play music"),
        _row("5", "test", "could you please play music on the speaker"),
        _row("6", "train", "play jazz"),
        _row("7", "dev", "PLAY MUSIC"),
        _row("8", "train", "could you play Dawn now", annotated="could you play [song_name : Dawn] now"),
        _row("9", "test", "could you play Sam now", annotated="could you play [artist_name : Sam] now"),
        _row("10", "train", "play Dawn", annotated="play [song_name : Dawn]"),
        _row("11", "test", "play Sam", annotated="play [artist_name : Sam]"),
    ]
    outputs, audit = prepare_splits(rows)
    assert {name: [row["id"] for row in split] for name, split in outputs.items()} == {
        "train": ["6", "10"],
        "dev": ["3"],
        "test": ["4", "5", "9", "11"],
    }
    assert [row["id"] for row in audit["excluded_exact"]] == ["7", "1"]
    assert [row["id"] for row in audit["excluded_near"]] == ["2"]
    assert [row["id"] for row in audit["excluded_delex"]] == ["8"]
    assert audit["delex_exempt_short"] == {"train": 1, "dev": 0, "test": 1}
    assert all(not any(values.values()) for values in audit["output_overlap"].values())


def test_screen_uses_all_available_labels_and_never_depends_on_input_order():
    rows = [{"id": str(index), "intent": "play_music" if index < 10 else "play_game"} for index in range(13)]
    screen = select_dev_screen(rows, size=5)
    assert screen == select_dev_screen(list(reversed(rows)), size=5)
    assert Counter(row["intent"] for row in screen) == {"play_music": 3, "play_game": 2}
