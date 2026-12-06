"""Check coverage of singleton, missing, and repeated CORD receipt labels."""

import json

from competition.receipt_extraction.labels import compare, parse_output, receipt_target


def test_single_menu_and_missing_amounts():
    annotation = {
        "gt_parse": {
            "menu": {"nm": ["-", "Gyro Platter"], "cnt": "１X", "unitprice": "13,636"},
            "total": {"cashprice": "100.000"},
        },
    }
    result = receipt_target(json.dumps(annotation))
    assert result == {"items": [{"name": "- Gyro Platter", "quantity": "1X", "line_total": None}], "total": None}


def test_repeated_items_are_scored_as_repeated():
    item = {"name": "TEH", "quantity": "1", "line_total": "23.000"}
    target = {"items": [item, item], "total": "46.000"}
    prediction = parse_output(json.dumps({"items": [item], "total": "46.000"}))
    stats = compare(prediction, target)
    assert stats["correct_items"] == 1
    assert stats["reference_items"] == 2
    assert stats["predicted_items"] == 1
    assert stats["exact"] == 0
    assert stats["correct_total"] == 1


def test_only_schema_conformant_json_is_valid():
    assert parse_output('{"items":[],"total":"Rp. 35.000"}') == {"items": [], "total": "Rp. 35.000"}
    assert parse_output('{"items":[],"total":35000}') is None
    assert parse_output('{"items":[],"total":null,"total":"A"}') is None
    assert parse_output('{"items":[{"name":"tea","quantity":null}],"total":null}') is None
    assert parse_output('receipt: {"items":[],"total":null}') is None
    assert compare(None, {"total": None, "items": []})["exact"] == 0
