"""Inference for aligned bootstrap score arrays with observed values in row zero.

Score arrays stack the observed estimate above one row per replicate, columns being metrics or models. This module
turns those arrays into percentile intervals, standard errors, and multiple-comparison-aware pairwise contrasts.
"""

import numpy as np


def compute_confidence_intervals(*, scores: np.ndarray, confidence_level: float = 0.95) -> dict[str, np.ndarray]:
    """Summarize bootstrap score arrays with percentile intervals and standard errors.

    Row zero holds the observed estimate; the remaining rows are bootstrap replicates. Intervals are the empirical
    ``tail`` and ``1 - tail`` quantiles of the replicate rows, and the standard error is their sample deviation.

    :param scores: Score array of shape ``(n_replicates + 1, n_columns)``, observed values in row zero.
    :param confidence_level: Central coverage of the interval, strictly between zero and one.

    :raises ValueError: If ``confidence_level`` is outside ``(0, 1)`` or there are fewer than two replicates.

    :returns: Mapping with ``estimate``, ``bootstrap_se``, ``ci_lower`` and ``ci_upper``, one value per column.
    """
    if not 0 < confidence_level < 1 or len(scores) < 3:
        raise ValueError("Require 0 < confidence_level < 1 and at least two replicates")
    tail = (1 - confidence_level) / 2
    low, high = np.quantile(a=scores[1:], q=[tail, 1 - tail], axis=0)
    return dict(estimate=scores[0], bootstrap_se=scores[1:].std(axis=0, ddof=1), ci_lower=low, ci_upper=high)


def compute_pairwise_comparisons(*, scores: np.ndarray, confidence_level: float = 0.95) -> dict[str, np.ndarray]:
    """Compare every column pair within a metric family with simultaneous confidence intervals.

    Columns are treated as competing models of the same metric. For each pair the replicate differences are drawn from
    the shared bootstrap, giving marginal intervals. A simultaneous interval widens them by a single critical value from
    the centered max-``|t|`` distribution, which controls family-wise coverage across all pairs without per-pair
    correction. Pairs with zero spread are reported as exactly constant.

    :param scores: Score array of shape ``(n_replicates + 1, n_columns)``, observed values in row zero.
    :param confidence_level: Coverage of the marginal and simultaneous intervals, strictly between zero and one.

    :raises ValueError: If ``confidence_level`` is outside ``(0, 1)`` or there are fewer than two replicates.

    :returns: Mapping with pair indices ``model_a`` and ``model_b``, observed ``difference``, ``bootstrap_se``,
        marginal ``ci_lower``/``ci_upper`` and ``simultaneous_ci_lower``/``simultaneous_ci_upper``. Simultaneous bounds
        are ``NaN`` for non-constant pairs with zero standard error.
    """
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
