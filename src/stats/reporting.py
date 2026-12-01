"""Conservative reporting policy for the fixed, overlapping temporal benchmark.

Distinct comparison edges do not establish independent sampling units. Until
an exchangeability design is justified, report effects but not p-values or CIs.
"""

DESCRIPTIVE_STATUS = "descriptive_only_shared_endpoint_and_period_dependence"
INFERENCE_UNIT = "none_independence_not_established"


def unavailable_interval(*_args: object, **_kwargs: object) -> tuple[float, float]:
    """Keep legacy output schemas readable without inventing interval coverage."""
    return float("nan"), float("nan")
