"""Inference for aligned score arrays with observed values in row zero."""

import numpy as np


def compute_confidence_intervals(*, scores: np.ndarray, confidence_level: float = 0.95) -> dict[str, np.ndarray]:
    """Return percentile intervals and bootstrap standard errors by column."""
    if not 0 < confidence_level < 1 or len(scores) < 3:
        raise ValueError("Require 0 < confidence_level < 1 and at least two replicates")
    tail = (1 - confidence_level) / 2
    low, high = np.quantile(a=scores[1:], q=[tail, 1 - tail], axis=0)
    return dict(estimate=scores[0], bootstrap_se=scores[1:].std(axis=0, ddof=1), ci_lower=low, ci_upper=high)


def compute_pairwise_comparisons(*, scores: np.ndarray, confidence_level: float = 0.95) -> dict[str, np.ndarray]:
    """Compare every column pair in one metric family using shared, centered max-|t| draws."""
    a, b = np.triu_indices(n=scores.shape[1], k=1)
    differences = scores[:, a] - scores[:, b]
    result = compute_confidence_intervals(scores=differences, confidence_level=confidence_level)
    observed = result.pop("estimate")
    se = result["bootstrap_se"]
    constant = np.ptp(differences, axis=0) == 0
    se[constant] = 0
    valid = se > 0
    critical = 0.0
    if valid.any():
        centered = differences[1:, valid] - observed[valid]
        maxima = np.abs(centered / se[valid]).max(axis=1)
        critical = np.quantile(a=maxima, q=confidence_level)
    margin = np.where(valid | constant, critical * se, np.nan)
    return dict(
        model_a=a,
        model_b=b,
        difference=observed,
        **result,
        simultaneous_ci_lower=observed - margin,
        simultaneous_ci_upper=observed + margin,
    )
