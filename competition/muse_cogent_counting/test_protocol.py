from copy import deepcopy

import pytest

from competition.muse_cogent_counting.protocol import can_gain, passed_development, verify_pair


def report(correct, *, total=200, text_only=False, adapter=None):
    return {
        "metrics": {"correct": correct, "total": total},
        "protocol": {
            "data_sha256": "frozen data",
            "prompt_sha256": "text prompt" if text_only else "image prompt",
            "text_only": text_only,
            "seed": 42,
        },
        "adapter": adapter,
    }


def test_base_gate_allows_exactly_five_points_of_headroom():
    assert can_gain(report(190))
    assert not can_gain(report(191))


def test_gate_includes_equal_threshold_and_rejects_each_shortfall():
    identity = {"weights_sha256": "adapter weights"}
    base = report(160)
    assert passed_development(base, report(170, adapter=identity), report(140, text_only=True, adapter=identity))
    assert not passed_development(base, report(169, adapter=identity), report(140, text_only=True, adapter=identity))
    assert not passed_development(base, report(170, adapter=identity), report(141, text_only=True, adapter=identity))


def test_protocol_rejects_mismatched_images_and_adapters():
    identity = {"weights_sha256": "adapter weights"}
    base = report(160)
    candidate = report(170, adapter=identity)
    modified = deepcopy(candidate)
    modified["protocol"]["data_sha256"] = "different data"
    with pytest.raises(ValueError, match="protocol"):
        verify_pair(base, modified, identity)
    modified = deepcopy(candidate)
    modified["adapter"]["weights_sha256"] = "different adapter"
    with pytest.raises(ValueError, match="adapter"):
        verify_pair(base, modified, identity)


def test_text_only_must_keep_the_frozen_references():
    identity = {"weights_sha256": "adapter weights"}
    control = report(140, text_only=True, adapter=identity)
    control["protocol"]["data_sha256"] = "different rows"
    with pytest.raises(ValueError, match="control"):
        passed_development(report(160), report(170, adapter=identity), control)


@pytest.mark.parametrize("correct,total", [(1, 0), (201, 200), (-1, 200), (True, 200)])
def test_invalid_counts_are_refused(correct, total):
    with pytest.raises(ValueError, match="counts"):
        can_gain(report(correct, total=total))
