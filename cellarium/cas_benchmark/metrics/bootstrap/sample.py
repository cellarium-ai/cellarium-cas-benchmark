"""Resample aligned groups and score replicates without materializing replicate confusion matrices.

Because TP/FP/FN counts are additive, a bootstrap replicate's metrics follow from a single matrix product of its group
multiplicities with the observed per-group counts. This module draws those multiplicities and applies them to coverage
and F-measure counts, keeping memory proportional to the number of groups rather than replicates times labels.
"""

import numpy as np

from cellarium.cas_benchmark.metrics.f_measure import compute_metrics_from_counts


def generate_bootstrap_samples(*, n_groups: int, n_resamples: int, seed: int) -> np.ndarray:
    """Draw bootstrap multiplicity rows for a paired group resample.

    Each row is a multinomial draw of ``n_groups`` items over ``n_groups`` equally likely groups, so a row sums to
    ``n_groups`` and its entry ``j`` counts how often group ``j`` was drawn. Samples are paired: the same draw weights
    every metric of a replicate.

    :param n_groups: Number of groups to resample from.
    :param n_resamples: Number of bootstrap replicates to draw.
    :param seed: Seed for the random generator, making draws reproducible.

    :raises ValueError: If ``n_groups`` or ``n_resamples`` is less than one.

    :returns: Integer multiplicity matrix of shape ``(n_resamples, n_groups)``.
    """
    if n_groups < 1 or n_resamples < 1:
        raise ValueError("n_groups and n_resamples must be positive")
    rng = np.random.default_rng(seed=seed)
    return rng.multinomial(n=n_groups, pvals=np.full(shape=n_groups, fill_value=1 / n_groups), size=n_resamples)


def compute_coverage_bootstrap(
    *, samples: np.ndarray, totals: np.ndarray, missings: np.ndarray
) -> dict[str, np.ndarray]:
    """Pool per-group coverage counts across bootstrap replicates.

    Multiply the shared draw matrix by the per-group totals and missings to obtain pooled counts per replicate, then
    prepend the observed (unweighted) sums as row zero. Coverage is ``1 - missing / total`` per row.

    :param samples: Multiplicity matrix of shape ``(n_resamples, n_groups)`` from
        :func:`generate_bootstrap_samples`.
    :param totals: Per-group total cell counts, shape ``(n_groups,)``.
    :param missings: Per-group missing cell counts, shape ``(n_groups,)``.

    :returns: Mapping with ``n_cells_total``, ``n_cells_missing`` and ``coverage`` arrays, each of length
        ``n_resamples + 1`` with the observed value at index zero.
    """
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
    """Score every bootstrap replicate from additive per-group counts.

    Because TP/FP/FN are additive, a replicate's scores follow from a single matrix product of its multiplicity row with
    the per-group counts. Replicates are scored in chunks to bound memory; the observed score is prepended as row zero.

    :param samples: Multiplicity matrix of shape ``(n_resamples, n_groups)`` from
        :func:`generate_bootstrap_samples`.
    :param counts: Per-group confusion counts of shape ``(n_groups, 3, n_labels)``, with TP/FP/FN on the second axis.
    :param hierarchical: Whether to compute hierarchical rather than flat metrics.

    :raises ValueError: If ``counts`` is not three-dimensional or its first two axes do not match the groups and the
        three TP/FP/FN channels.

    :returns: Mapping of metric name to a score array of length ``n_resamples + 1``, observed value at index zero.
    """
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
