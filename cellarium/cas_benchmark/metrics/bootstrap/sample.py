"""Resample aligned groups without materializing replicate confusion matrices."""

import numpy as np

from cellarium.cas_benchmark.metrics.f_measure import compute_metrics_from_counts


def generate_bootstrap_samples(*, n_groups: int, n_resamples: int, seed: int) -> np.ndarray:
    """Draw one row of group multiplicities per replicate."""
    if n_groups < 1 or n_resamples < 1:
        raise ValueError("n_groups and n_resamples must be positive")
    rng = np.random.default_rng(seed=seed)
    return rng.multinomial(n=n_groups, pvals=np.full(shape=n_groups, fill_value=1 / n_groups), size=n_resamples)


def compute_coverage_bootstrap(
    *, samples: np.ndarray, totals: np.ndarray, missings: np.ndarray
) -> dict[str, np.ndarray]:
    """Pool per-group cell totals with the shared draws, with the observed values at index zero."""
    weights = samples.astype(np.float64)
    pooled_total = weights @ totals
    pooled_missing = weights @ missings
    total = np.concatenate(([totals.sum()], pooled_total)).round().astype(np.int64)
    missing = np.concatenate(([missings.sum()], pooled_missing)).round().astype(np.int64)
    return {
        "n_cells_total": total,
        "n_cells_missing": missing,
        "coverage": 1 - missing / total,
    }


def compute_bootstrap_metrics(*, samples: np.ndarray, counts: np.ndarray, hierarchical: bool) -> dict[str, np.ndarray]:
    """Score aligned (group, TP/FP/FN, label) counts, with the observed score at index zero."""
    if counts.ndim != 3 or counts.shape[:2] != (samples.shape[1], 3):
        raise ValueError("Expected aligned group counts with three channels")
    active = counts.any(axis=(0, 1))
    data = np.ascontiguousarray(counts[:, :, active], dtype=np.float64).reshape(len(counts), -1)
    result = {}
    for start in range(0, len(samples), 128):
        weights = samples[start : start + 128].astype(np.float64)
        pooled = weights @ data
        if start == 0:
            pooled = np.vstack((data.sum(axis=0), pooled))
        scores = compute_metrics_from_counts(counts=pooled.reshape(len(pooled), 3, -1), hierarchical=hierarchical)
        for name, values in scores.items():
            if name not in result:
                result[name] = np.empty(shape=len(samples) + 1)
            offset = start + int(start != 0)
            result[name][offset : offset + len(values)] = values
    return result
