"""Check the frozen conversion cases against Pint's independent unit definitions."""

from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

from pint import UnitRegistry

from competition.unit_conversion.cases import build_cases

_ALIASES = {
    "US gal": "gallon",
    "imperial gal": "imperial_gallon",
    "US gal/min": "gallon/min",
    "imperial gal/min": "imperial_gallon/min",
    "lb/US gal": "lb/gallon",
    "delta_K": "kelvin",
}
_SPLIT_COUNTS = {"train": 960, "dev": 60, "test": 192}


def main() -> None:
    registry = UnitRegistry(non_int_type=Decimal)
    checked = Counter()
    for split, count in _SPLIT_COUNTS.items():
        for case in build_cases(split, count):
            if case.family == "ambiguous":
                continue
            source = registry.Unit(_ALIASES.get(case.source, case.source))
            target = registry.Unit(_ALIASES.get(case.target, case.target))
            if case.family == "incompatible":
                mismatch = not source.is_compatible_with(target)
                if str(source.dimensionality) == str(target.dimensionality) == "[temperature]":
                    mismatch = case.source.startswith("delta_") != case.target.startswith("delta_")
                if not mismatch:
                    raise ValueError(f"The reference accepts incompatible case {case}.")
            else:
                amount = registry.Quantity(Decimal(case.amount), source).to(target).magnitude
                rounded = amount.quantize(Decimal(1).scaleb(-case.digits), rounding=ROUND_HALF_UP)
                if rounded != Decimal(case.expected["value"]):
                    raise ValueError(f"The reference gives {rounded} for {case}.")
            checked[split] += 1
    print(dict(checked))  # noqa: T201


if __name__ == "__main__":
    main()
