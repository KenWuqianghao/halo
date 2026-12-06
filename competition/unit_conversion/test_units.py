from decimal import Decimal

from competition.unit_conversion.cases import build_cases, convert
from competition.unit_conversion.score import score_answer


def test_exact_dimensioned_conversions():
    assert convert("60", "mi/h", "m/s", 4) == Decimal("26.8224")
    assert convert("1", "ft^2", "m^2", 7) == Decimal("0.0929030")
    assert convert("1", "US gal/min", "L/min", 6) == Decimal("3.785412")
    assert convert("1", "imperial gal", "L", 5) == Decimal("4.54609")


def test_absolute_temperatures_and_temperature_changes():
    assert convert("32", "degF", "degC", 2) == Decimal("0.00")
    assert convert("32", "delta_degF", "delta_degC", 2) == Decimal("17.78")
    assert convert("-40", "degC", "degF", 2) == Decimal("-40.00")


def test_round_half_away_from_zero():
    assert convert("12.5", "cm", "m", 2) == Decimal("0.13")
    assert convert("-12.5", "cm", "m", 2) == Decimal("-0.13")


def test_distinguishes_ambiguous_and_incompatible_requests():
    assert convert("4", "gallon", "L", 2) == "ambiguous_unit"
    assert convert("4", "kg", "m/s", 2) == "incompatible_dimensions"
    assert convert("4", "degF", "delta_degC", 2) == "incompatible_dimensions"


def test_exact_numbers_and_schema():
    expected = {"value": "0.50", "unit": "m"}
    assert score_answer('{"unit":"m","value":5e-1}', expected)
    assert score_answer('{"unit":"m","value":5e-1}', {**expected, "error": None})
    assert score_answer('{"error":"ambiguous_unit"}', {"error": "ambiguous_unit", "value": None, "unit": None})
    assert not score_answer('{"unit":"m","value":0.51}', expected)
    assert not score_answer('{"unit":"m","value":"0.50"}', expected)
    assert not score_answer('{"unit":"m","value":0.50,"value":0.50}', expected)
    assert not score_answer('{"unit":"m","value":NaN}', expected)
    assert not score_answer('{"value":0.50,"unit":"cm"}', expected)
    assert score_answer('{"error":"ambiguous_unit"}', {"error": "ambiguous_unit"})


def test_held_out_pairs_and_prompts_are_disjoint_and_reproducible():
    cases = {split: build_cases(split, 36) for split in ("train", "dev", "test")}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert {row.pair for row in cases[left]}.isdisjoint(row.pair for row in cases[right])
        assert {row.prompt for row in cases[left]}.isdisjoint(row.prompt for row in cases[right])
    assert cases["test"] == build_cases("test", 36)
