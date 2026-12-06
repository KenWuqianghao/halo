"""Check source extraction and canonical log templates."""

from random import Random

import pytest

from competition.log_templates.cases import (
    PROMPT,
    build_rows,
    extract,
    mask_patterns,
    render,
    score_template,
    validate_eval_rows,
)


def test_extract_keeps_literals_and_conversions():
    source = """
import logging as log
logger = log.getLogger(__name__)
logger.warning("cache 2.0: %s (%d bytes), 100%%", path, size)
logger.debug(f"Loaded {device!r} with {elapsed:.2f} seconds")
logger.info("fixed protocol 2.0")
logger.error("unbound %s")
other.info("ignore the non-logger: %s", name)
logger.info(f"Adjacent {left}{right}")
"""
    cases = list(extract(source))
    assert [case.template for case in cases] == [
        "cache 2.0: <*> (<*> bytes), 100%",
        "Loaded <*> with <*> seconds",
        "fixed protocol 2.0",
    ]
    message, spans = render(cases[0], Random(10), "train")
    assert message.startswith("cache 2.0: ")
    assert message.endswith(" bytes), 100%")
    assert len(spans) == 2
    assert message[slice(*spans[1])].isdigit()


def test_scoring_rejects_literal_edits_and_aligns_repeated_values():
    message = "abc copied to abc"
    assert score_template(message, "<*> copied to <*>", [(0, 3), (14, 17)]) == (2, 2)
    assert score_template(message, "<*> renamed to <*>", [(0, 3), (14, 17)]) == (0, 2)
    assert score_template(message, "<*>", [(0, 3), (14, 17)]) == (0, 1)
    assert score_template("fixed", "fixed", []) == (0, 0)


def test_masking_baseline_retains_punctuation():
    assert mask_patterns("Read /tmp/report.csv, 921 bytes at 192.0.2.1.") == "Read <*>, <*> bytes at <*>."


def test_empty_checkout_stops_data_build(tmp_path):
    source_root = tmp_path / "sources"
    (source_root / "repo").mkdir(parents=True)
    manifest = tmp_path / "sources.tsv"
    manifest.write_text("test\towner/repo\tMIT\t" + "0" * 40 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contains no Python source"):
        build_rows(source_root, manifest)


def test_eval_rejects_prompts_with_answers():
    message = "example message"
    user = {"role": "user", "content": PROMPT + message}
    validate_eval_rows([{"prompt": [user], "message": message}])
    row = {"prompt": [user, {"role": "assistant", "content": "answer"}], "message": message}
    with pytest.raises(ValueError, match="exactly one user message"):
        validate_eval_rows([row])
