"""Report descriptive effects for the fixed temporal benchmark.

Comparisons share endpoints and calendar periods, so the benchmark does not
report inferential p-values or confidence intervals for these comparisons.
"""

DESCRIPTIVE_STATUS = "descriptive_only_shared_endpoint_and_period_dependence"
INFERENCE_UNIT = "none_independence_not_established"


def unavailable_interval(*_args: object, **_kwargs: object) -> tuple[float, float]:
    """Return missing bounds for an interval that was not estimated."""
    return float("nan"), float("nan")
