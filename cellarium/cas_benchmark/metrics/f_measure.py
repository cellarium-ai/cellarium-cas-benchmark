"""Flat and hierarchical F-measure metrics computed from additive TP/FP/FN counts.

Both metric families share one scoring implementation. They differ only in how counts are extracted (see
:mod:`cellarium.cas_benchmark.metrics.counts`) and in which classes enter the macro average:

- flat macro averages labels present in truth *or* predictions, matching scikit-learn's default;
- hierarchical macro averages ontology nodes with nonzero true support.

Counts may carry leading batch axes so bootstrap resampling can score many pooled draws at once.
"""

import typing as t

import numpy as np
import scipy.sparse
from cellarium.cas.postprocessing.cell_ontology.cell_ontology_cache import CellOntologyCache

from cellarium.cas_benchmark.metrics.counts.flat import flat_counts
from cellarium.cas_benchmark.metrics.counts.hierarchical import hierarchical_counts

__all__ = [
    "compute_f_measure_from_cm",
    "compute_hierarchical_f_measure_from_cm",
    "compute_metric_report",
    "compute_metrics_from_counts",
    "safe_div",
    "safe_f1",
]

# Column order of the reported metric dicts, without the ``h_`` prefix.
SCORE_ORDER = (
    "precision_micro",
    "recall_micro",
    "f1_micro",
    "f1_macro",
    "precision_macro",
    "recall_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
)


def safe_div(*, numerator: float, denominator: float, zero_division: float = 0.0) -> np.ndarray:
    """Divide elementwise, returning *zero_division* where the denominator is nonpositive.

    :param numerator: Dividend, scalar or array.
    :param denominator: Divisor, scalar or array of the result's shape.
    :param zero_division: Fallback value, applied to every position with a nonpositive denominator.

    :returns: Array of quotients; scalar inputs yield a zero-dimensional array.
    """
    denominator = np.asarray(denominator, dtype=float)
    fallback = np.full(shape=np.shape(denominator), fill_value=zero_division, dtype=float)
    return np.divide(np.asarray(numerator, dtype=float), denominator, out=fallback, where=denominator > 0)


def safe_f1(*, precision: np.ndarray, recall: np.ndarray, zero_division: float = 0.0) -> np.ndarray:
    """Compute F1 from precision and recall, returning *zero_division* where both are zero.

    :param precision: Precision scores.
    :param recall: Recall scores.
    :param zero_division: Fallback value.

    :returns: F1 scores.
    """
    return safe_div(numerator=2 * precision * recall, denominator=precision + recall, zero_division=zero_division)


def compute_precision_recall_f1(
    *, tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, zero_division: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-class precision, recall and F1 from per-class counts.

    :param tp: True positives; any number of leading batch axes followed by classes.
    :param fp: False positives, same shape as *tp*.
    :param fn: False negatives, same shape as *tp*.
    :param zero_division: Fallback value for undefined ratios.

    :returns: ``(precision, recall, f1)`` arrays.
    """
    precision = safe_div(numerator=tp, denominator=tp + fp, zero_division=zero_division)
    recall = safe_div(numerator=tp, denominator=tp + fn, zero_division=zero_division)
    f1 = safe_f1(precision=precision, recall=recall, zero_division=zero_division)
    return precision, recall, f1


def compute_micro_metrics(
    *, tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, zero_division: float = 0.0
) -> dict[str, np.ndarray]:
    """Score globally pooled counts: micro precision, recall and F1.

    :param tp: True positives; classes on the last axis.
    :param fp: False positives, same shape as *tp*.
    :param fn: False negatives, same shape as *tp*.
    :param zero_division: Fallback value for undefined ratios.

    :returns: Mapping with ``precision_micro``, ``recall_micro`` and ``f1_micro``.
    """
    precision, recall, f1 = compute_precision_recall_f1(
        tp=tp.sum(axis=-1), fp=fp.sum(axis=-1), fn=fn.sum(axis=-1), zero_division=zero_division
    )
    return {"precision_micro": precision, "recall_micro": recall, "f1_micro": f1}


def compute_macro_metrics(
    *,
    precision: np.ndarray,
    recall: np.ndarray,
    f1: np.ndarray,
    mask: np.ndarray,
    zero_division: float = 0.0,
) -> dict[str, np.ndarray]:
    """Average per-class scores over the classes selected by *mask*.

    :param precision: Per-class precision.
    :param recall: Per-class recall.
    :param f1: Per-class F1.
    :param mask: Boolean array selecting the classes to average.
    :param zero_division: Fallback value when no class is selected.

    :returns: Mapping with ``precision_macro``, ``recall_macro`` and ``f1_macro``.
    """
    n_classes = mask.sum(axis=-1)

    def average(values: np.ndarray) -> np.ndarray:
        return safe_div(numerator=values.sum(axis=-1, where=mask), denominator=n_classes, zero_division=zero_division)

    return {"precision_macro": average(precision), "recall_macro": average(recall), "f1_macro": average(f1)}


def compute_weighted_metrics(
    *,
    precision: np.ndarray,
    recall: np.ndarray,
    f1: np.ndarray,
    support: np.ndarray,
    mask: np.ndarray,
    zero_division: float = 0.0,
) -> dict[str, np.ndarray]:
    """Average per-class scores weighted by true-label support.

    :param precision: Per-class precision.
    :param recall: Per-class recall.
    :param f1: Per-class F1.
    :param support: True support per class.
    :param mask: Boolean array selecting the classes to include.
    :param zero_division: Fallback value when total support is zero.

    :returns: Mapping with ``precision_weighted``, ``recall_weighted`` and ``f1_weighted``.
    """
    total_support = support.sum(axis=-1)

    def average(values: np.ndarray) -> np.ndarray:
        return safe_div(
            numerator=(values * support).sum(axis=-1, where=mask),
            denominator=total_support,
            zero_division=zero_division,
        )

    return {"precision_weighted": average(precision), "recall_weighted": average(recall), "f1_weighted": average(f1)}


def compute_metrics_from_counts(
    *, counts: np.ndarray, hierarchical: bool, zero_division: float = 0.0
) -> dict[str, np.ndarray]:
    """Score ``(..., 3, n_classes)`` arrays of TP, FP and FN.

    :param counts: Array whose second-to-last axis holds true positives, false positives and false negatives.
    :param hierarchical: Use hierarchical macro averaging over truth-supported nodes when true.
    :param zero_division: Fallback value for undefined ratios.

    :returns: Mapping of metric name to an array shaped like the leading axes of *counts*. Hierarchical
        metrics carry the ``h_`` prefix so both families can live in one report.
    """
    tp, fp, fn = np.moveaxis(np.asarray(counts, dtype=float), -2, 0)
    support = tp + fn
    mask = support > 0 if hierarchical else (support > 0) | (fp > 0)
    precision, recall, f1 = compute_precision_recall_f1(tp=tp, fp=fp, fn=fn, zero_division=zero_division)
    scores = (
        compute_micro_metrics(tp=tp, fp=fp, fn=fn, zero_division=zero_division)
        | compute_macro_metrics(precision=precision, recall=recall, f1=f1, mask=mask, zero_division=zero_division)
        | compute_weighted_metrics(
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
            mask=mask,
            zero_division=zero_division,
        )
    )
    prefix = "h_" if hierarchical else ""
    return {f"{prefix}{name}": value for name, value in scores.items()}


def compute_metric_report(*, counts: np.ndarray, hierarchical: bool, zero_division: float) -> dict[str, t.Any]:
    """Return global totals plus every metric as plain Python values, in report column order.

    :param counts: ``(3, n_classes)`` array of TP, FP and FN for a single confusion matrix.
    :param hierarchical: Prefix keys with ``h_`` and use hierarchical macro averaging when true.
    :param zero_division: Fallback value for undefined ratios.

    :returns: Flat mapping ready for CSV serialization.
    """
    prefix = "h_" if hierarchical else ""
    totals = {f"{prefix}{name}": int(row.sum()) for name, row in zip(("tp", "fp", "fn"), counts, strict=True)}
    scores = compute_metrics_from_counts(counts=counts, hierarchical=hierarchical, zero_division=zero_division)
    return totals | {f"{prefix}{name}": float(scores[f"{prefix}{name}"]) for name in SCORE_ORDER}


def compute_f_measure_from_cm(
    cm: scipy.sparse.csr_matrix,
    zero_division: float = 0.0,
) -> dict[str, t.Any]:
    """Compute standard F-measure metrics from a (possibly sparse) confusion matrix.

    :param cm: Square sparse confusion matrix, rows = true labels, cols = predicted labels.
    :param zero_division: Value to return when a denominator is zero (default ``0.0``).
        Mirrors the ``zero_division`` parameter in :mod:`sklearn.metrics`.

    :returns: Dict with keys:

        - ``tp`` — global true positives (``int``).
        - ``fp`` — global false positives (``int``).
        - ``fn`` — global false negatives (``int``).
        - ``precision_micro`` — micro precision.
        - ``recall_micro`` — micro recall.
        - ``f1_micro`` — micro F1.
        - ``f1_macro`` — macro F1 over labels present in truth or predictions.
        - ``precision_macro`` — macro precision over the same labels.
        - ``recall_macro`` — macro recall over the same labels.
        - ``precision_weighted`` — support-weighted precision over the same labels.
        - ``recall_weighted`` — support-weighted recall over the same labels.
        - ``f1_weighted`` — support-weighted F1 over the same labels.
    """
    return compute_metric_report(counts=flat_counts(cm=cm), hierarchical=False, zero_division=zero_division)


def compute_hierarchical_f_measure_from_cm(
    cm: scipy.sparse.csr_matrix,
    label_order: t.List[str],
    ontology_cache: CellOntologyCache,
    zero_division: float = 0.0,
) -> dict[str, t.Any]:
    """Compute hierarchical (Kiritchenko et al.) F-measure metrics from a confusion matrix.

    Each nonzero cell ``M[true, pred]`` with count *c* matches the ancestor sets of the true and predicted
    labels, contributing ``c * |T ∩ P|`` hierarchical true positives, ``c * |P − T|`` false positives and
    ``c * |T − P|`` false negatives. Micro metrics pool these counts globally; macro metrics average per-node
    one-vs-rest scores over nodes with nonzero true support.

    :param cm: Square sparse confusion matrix of shape ``(N, N)`` where N = ``len(label_order)``.
    :param label_order: Labels corresponding to the matrix rows and columns.
    :param ontology_cache: Ontology used for ancestor lookup (self-inclusive, root-exclusive).
    :param zero_division: Value to return when a denominator is zero (default ``0.0``).

    :returns: Dict with keys:

        - ``h_tp`` — global hierarchical true positives (``int``).
        - ``h_fp`` — global hierarchical false positives (``int``).
        - ``h_fn`` — global hierarchical false negatives (``int``).
        - ``h_precision_micro`` — micro hierarchical precision.
        - ``h_recall_micro`` — micro hierarchical recall.
        - ``h_f1_micro`` — micro hierarchical F1.
        - ``h_f1_macro`` — macro hierarchical F1 over truth-supported ontology nodes.
        - ``h_precision_macro`` — macro hierarchical precision over the same nodes.
        - ``h_recall_macro`` — macro hierarchical recall over the same nodes.
        - ``h_precision_weighted`` — support-weighted hierarchical precision.
        - ``h_recall_weighted`` — support-weighted hierarchical recall.
        - ``h_f1_weighted`` — support-weighted hierarchical F1.
    """
    nodes = hierarchical_counts(cm=cm, label_order=label_order, ontology_cache=ontology_cache)
    counts = np.asarray(list(nodes.values()), dtype=float).reshape(-1, 3).T
    return compute_metric_report(counts=counts, hierarchical=True, zero_division=zero_division)
