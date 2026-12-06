"""Build disjoint unit-conversion cases using exact conversion factors."""

import argparse
import json
import random
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

_FOOT = Fraction("0.3048")
_INCH = _FOOT / 12
_MILE = _FOOT * 5280
_POUND = Fraction("0.45359237")
_POUND_FORCE = _POUND * Fraction("9.80665")
_GAL_US = 231 * _INCH**3
_GAL_IMPERIAL = Fraction("0.00454609")
_KELVIN_OFFSET = Fraction("273.15")

# Factors are SI magnitudes. Absolute temperatures are affine, while differences only scale.
_SCALES = {
    "length": {"m": 1, "cm": Fraction(1, 100), "in": _INCH, "ft": _FOOT, "yd": _FOOT * 3},
    "mass": {"kg": 1, "g": Fraction(1, 1000), "lb": _POUND, "oz": _POUND / 16},
    "speed": {"m/s": 1, "km/h": Fraction(5, 18), "mi/h": _MILE / 3600, "ft/s": _FOOT},
    "area": {"m^2": 1, "cm^2": Fraction(1, 10000), "ft^2": _FOOT**2, "yd^2": (_FOOT * 3) ** 2},
    "volume": {
        "L": Fraction(1, 1000),
        "mL": Fraction(1, 1000000),
        "ft^3": _FOOT**3,
        "US gal": _GAL_US,
        "imperial gal": _GAL_IMPERIAL,
    },
    "flow": {
        "L/min": Fraction(1, 60000),
        "m^3/h": Fraction(1, 3600),
        "US gal/min": _GAL_US / 60,
        "imperial gal/min": _GAL_IMPERIAL / 60,
        "ft^3/s": _FOOT**3,
    },
    "pressure": {"kPa": 1000, "bar": 100000, "atm": 101325, "psi": _POUND_FORCE / _INCH**2},
    "density": {
        "kg/m^3": 1,
        "g/cm^3": 1000,
        "lb/ft^3": _POUND / _FOOT**3,
        "lb/US gal": _POUND / _GAL_US,
        "g/L": 1,
    },
    "absolute_temperature": {"K": 1, "degC": 1, "degF": Fraction(5, 9)},
    "temperature_difference": {"delta_K": 1, "delta_degC": 1, "delta_degF": Fraction(5, 9)},
}
_OFFSETS = {"degC": _KELVIN_OFFSET, "degF": Fraction("459.67") * Fraction(5, 9)}
_UNITS = {unit: (kind, Fraction(scale)) for kind, scales in _SCALES.items() for unit, scale in scales.items()}
_AMBIGUOUS = {
    "gallon": ("L", "mL", "ft^3", "US gal", "imperial gal"),
    "gallon/min": ("L/min", "m^3/h", "US gal/min", "imperial gal/min", "ft^3/s"),
    "ton": ("kg", "g", "lb", "oz"),
}
_SPLITS = {"train": 0, "dev": 1, "test": 2}
_TEMPLATES = {
    "train": (
        "Convert {value} {source} to {target}.",
        "The reading is {value} {source}. Express it in {target}.",
        "Give the equivalent in {target} for {value} {source}.",
    ),
    "dev": (
        "Our worksheet has {value} {source}, but the destination field uses {target}. Fill that field.",
        "Translate this measurement for a report in {target}: {value} {source}.",
    ),
    "test": (
        "A supplier wrote {value} {source} on a datasheet. The import requires {target}. What should get entered?",
        "Normalize the recorded value {value} {source} for an analyst working in {target}.",
        "A data pipeline received {value} {source}. Its output needs units of {target}. Compute the output.",
        "Reconcile the source reading of {value} {source} with the receiving system's {target} field.",
    ),
}
_FORMAT = (
    ' Give only a JSON object. For a valid conversion use "value" as a number and "unit" as the exact requested unit. '
    'Round the value to {digits} decimal places with ties away from zero. Use {{"error":"ambiguous_unit"}} if a unit is '
    'ambiguous and {{"error":"incompatible_dimensions"}} if the units describe different quantities. '
    "A unit prefixed delta_ denotes a temperature difference."
)


@dataclass
class Case:
    prompt: str
    pair: tuple[str, str]
    family: str
    source: str
    target: str
    amount: str
    digits: int
    expected: dict[str, str]


def convert(value: str, source: str, target: str, digits: int) -> Decimal | str:
    """Convert an exact decimal quantity or return an explicit conversion error."""
    if source in _AMBIGUOUS or target in _AMBIGUOUS:
        return "ambiguous_unit"
    source_kind, source_scale = _UNITS[source]
    target_kind, target_scale = _UNITS[target]
    if source_kind != target_kind:
        return "incompatible_dimensions"

    reference = Fraction(value) * source_scale + _OFFSETS.get(source, 0)
    result = (reference - _OFFSETS.get(target, 0)) / target_scale
    with localcontext() as context:
        context.prec = 60
        return (Decimal(result.numerator) / Decimal(result.denominator)).quantize(
            Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP
        )


def _partition(pairs: list[tuple[str, str]], split: str) -> list[tuple[str, str]]:
    if split == "train":
        return [pair for index, pair in enumerate(pairs) if index % 5 not in (0, 1)]
    return pairs[(0 if split == "dev" else 1) :: 5]


def build_cases(split: str, count: int) -> list[Case]:
    """Generate a balanced set with disjoint unordered pairs and wording across splits."""
    position = _SPLITS[split]
    rng = random.Random(1024 + position)
    templates = _TEMPLATES[split]
    pools = {kind: _partition(list(combinations(units, 2)), split) for kind, units in _SCALES.items()}
    groups = [list(scales)[:2] for scales in _SCALES.values()]
    incompatible = [pair for left, right in combinations(groups, 2) for pair in product(left, right)]
    pools["incompatible"] = _partition(incompatible, split)
    ambiguous = [(alias, target) for alias, targets in _AMBIGUOUS.items() for target in targets]
    pools["ambiguous"] = _partition(ambiguous, split)

    amounts = rng.sample(range(21 + position, 50000, 3), count)
    families = list(pools)
    rows = []
    for index, amount in enumerate(amounts):
        family = families[index % len(families)]
        source, target = rng.choice(pools[family])
        pair = tuple(sorted((source, target)))
        if rng.randrange(2) and family != "ambiguous":
            source, target = target, source
        quantity = Decimal(amount).scaleb(-2)
        if "temperature" in family:
            quantity %= 73
            if source != "K" and rng.randrange(2):
                quantity = -quantity
        amount = format(quantity, "f")
        digits = rng.choice((2, 3, 4))
        outcome = convert(amount, source, target, digits)
        expected = {"error": outcome} if isinstance(outcome, str) else {"value": format(outcome, "f"), "unit": target}
        prompt = rng.choice(templates).format(value=amount, source=source, target=target) + _FORMAT.format(
            digits=digits
        )
        rows.append(Case(prompt, pair, family, source, target, amount, digits, expected))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=_SPLITS, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for case in build_cases(args.split, args.count):
            messages = [{"role": "user", "content": case.prompt}]
            row = {"prompt": messages, "reasoning": "none"}
            if args.split == "train":
                answer = case.expected
                if "error" in answer:
                    response = json.dumps(answer)
                else:
                    response = f'{{"value":{answer["value"]},"unit":{json.dumps(answer["unit"])}}}'
                messages.append({"role": "assistant", "content": response})
            else:
                row.update(family=case.family, expected=case.expected)
            output.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
