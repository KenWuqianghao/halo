"""The registry-order golden of today's registries. ``tests/common/goldens/registry_order.json`` stays at the bytes
of the commit a reference-benchmark comparison takes as its base, so this file is the one the CPU tier checks."""

from pathlib import Path

from tests.common.goldens import regen_main
from tests.common.goldens.registry_order import render

GOLDEN_PATH = Path(__file__).with_suffix(".json")

if __name__ == "__main__":
    regen_main(GOLDEN_PATH, render)
