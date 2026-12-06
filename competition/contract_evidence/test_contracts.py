"""Check split isolation, prompt construction, and evidence scoring."""

import pytest

from competition.contract_evidence.prepare import audit_splits, contract_messages
from competition.contract_evidence.score import advances, decode, metrics


def _document(doc_id, text):
    return {"id": doc_id, "text": text, "spans": [(0, len(text))]}


def test_held_out_documents_take_duplicate_priority():
    source = " ".join(f"word{index}" for index in range(300))
    documents = {
        "test": [_document(1, source)],
        "dev": [_document(2, source.upper()), _document(3, "Development document.")],
        "train": [
            _document(4, source + " with an added signature paragraph"),
            _document(5, "Development  document."),
            _document(6, "An independent training document."),
        ],
    }
    kept, removed = audit_splits(documents)
    assert {split: [doc["id"] for doc in rows] for split, rows in kept.items()} == {
        "test": [1],
        "dev": [3],
        "train": [6],
    }
    assert [(row["id"], row["matches_id"]) for row in removed] == [(2, 1), (4, 1), (5, 3)]


def test_prompt_keeps_span_ids_and_unindexed_document_text():
    doc = _document(1, "Header. First clause. Second clause. Footer.")
    doc["spans"] = [(8, 21), (22, 36)]
    prompt = contract_messages(doc, {"1": "The statement."})[-1]["content"]
    assert "[1] First clause." in prompt
    assert "[2] Second clause." in prompt
    assert "Header." in prompt and "Footer." in prompt
    assert "1. The statement." in prompt


def test_parser_scores_numbered_records_independently():
    result = decode('{"1":["E",[1,3]],"2":["C",[4]],"3":["N",[]]}', 3, 3)
    assert result == {"1": ("E", {1, 3}), "3": ("N", set())}


@pytest.mark.parametrize(
    "response",
    [
        '{"1":["E",[1]],"1":["N",[]]}',
        '{"4":["N",[]]}',
        '{"1":["E",[true]]}',
        '{"1":["C",[1,1]]}',
        '{"1":["N",[1]]}',
        '{"1":["E",[]]}',
        '[["E",[1]]]',
    ],
)
def test_parser_rejects_ambiguous_or_unsupported_output(response):
    assert decode(response, 3, 3) == {}


def test_metrics_include_failed_decisions_and_wrong_evidence():
    row = {
        "source": "test source",
        "span_count": 4,
        "gold": {"1": ["E", [1, 2]], "2": ["C", [3]], "3": ["N", []]},
    }
    measured = metrics([row], ['{"1":["E",[1,4]],"3":["N",[]]}'])
    assert measured["label_correct"] == 2
    assert measured["joint_correct"] == 1
    assert measured["valid"] == 2
    assert measured["macro_f1"] == pytest.approx(2 / 3)
    assert measured["evidence_f1"] == pytest.approx(2 / 5)


def test_development_gate_requires_both_improvements():
    base = {"macro_f1": 0.52, "evidence_f1": 0.39}
    assert advances(base, {"macro_f1": 0.55, "evidence_f1": 0.42})
    assert not advances(base, {"macro_f1": 0.55, "evidence_f1": 0.41})
    assert not advances(base, {"macro_f1": 0.54, "evidence_f1": 0.42})
