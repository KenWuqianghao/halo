"""Check matched CoGenT scores and the frozen development gate."""

BASE_GAIN_POINTS = 5
VISION_GAIN_POINTS = 15


def _counts(report: dict) -> tuple[int, int]:
    metrics = report["metrics"]
    correct, total = metrics["correct"], metrics["total"]
    if type(correct) is not int or type(total) is not int or not 0 <= correct <= total or total == 0:
        raise ValueError("Expected valid integer counts from a nonempty split.")
    return correct, total


def can_gain(base: dict) -> bool:
    """Require room for at least a five-point improvement."""
    if base["adapter"] is not None or base["protocol"]["text_only"] is not False:
        raise ValueError("The development screen requires the untrained image arm.")
    correct, total = _counts(base)
    return 100 * (total - correct) >= BASE_GAIN_POINTS * total


def verify_pair(base: dict, candidate: dict, identity: dict) -> None:
    """Require identical inputs and the expected frozen adapter."""
    if base["adapter"] is not None or not identity or candidate["adapter"] != identity:
        raise ValueError("The pair must use the untrained model and the frozen adapter.")
    if base["protocol"] != candidate["protocol"] or base["protocol"]["text_only"] is not False:
        raise ValueError("The two image arms must use the same scoring protocol.")
    if _counts(base)[1] != _counts(candidate)[1]:
        raise ValueError("The two image arms must score the same number of examples.")


def verify_text_control(candidate: dict, control: dict) -> None:
    """Require the text-only control to use the same adapter and evaluation split."""
    protocol = dict(control["protocol"])
    if protocol.pop("text_only") is not True:
        raise ValueError("The text-only control must omit the images.")
    protocol.update(text_only=False, prompt_sha256=candidate["protocol"]["prompt_sha256"])
    if (
        candidate["protocol"] != protocol
        or candidate["adapter"] != control["adapter"]
        or _counts(candidate)[1] != _counts(control)[1]
    ):
        raise ValueError("The text control must keep the frozen examples and model settings.")


def passed_development(base: dict, candidate: dict, control: dict) -> bool:
    """Require gains over both the base image arm and the adapter text control."""
    verify_pair(base, candidate, candidate["adapter"])
    verify_text_control(candidate, control)
    base_correct, total = _counts(base)
    candidate_correct, _ = _counts(candidate)
    control_correct, _ = _counts(control)
    return (
        100 * (candidate_correct - base_correct) >= BASE_GAIN_POINTS * total
        and 100 * (candidate_correct - control_correct) >= VISION_GAIN_POINTS * total
    )
