"""Check the development gate and the pairing contract."""

import pytest

from competition.ministral_road_signs.experiment import development_passes, verify_pairs


def test_development_gate_requires_both_margins():
    assert development_passes(base=62, adapter=70, image_free=50, total=100)
    assert not development_passes(base=63, adapter=70, image_free=50, total=100)
    assert not development_passes(base=62, adapter=70, image_free=51, total=100)


def test_pairing_rejects_changed_inputs_and_adapter_identity():
    shared = {"data_sha256": "frozen", "seed": 42, "image_free": False}
    adapter_hashes = {"config_sha256": "config", "weights_sha256": "weights"}
    base = {"protocol": shared, "adapter": None}
    adapter = {"protocol": shared.copy(), "adapter": adapter_hashes}
    verify_pairs(base, adapter, adapter_hashes)
    with pytest.raises(ValueError, match="protocol"):
        verify_pairs(base, adapter | {"protocol": shared | {"seed": 43}}, adapter_hashes)
    with pytest.raises(ValueError, match="adapter"):
        verify_pairs(base, adapter | {"adapter": None}, adapter_hashes)
