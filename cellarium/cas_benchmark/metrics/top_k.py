"""
Top-k prediction selection for flat F-measure.

These functions turn ranked inferred-label columns into the per-cell predictions used to build a flat confusion
matrix. They are metric policy, not orchestration.
"""

import pandas as pd
from cellarium.cas.logging import logger

__all__ = [
    "ranked_inferred_label_columns",
    "build_f_measure_predictions",
    "effective_inferred_labels",
]


def ranked_inferred_label_columns(inferred_label: str, top_k: int) -> list[str]:
    """
    Derive the ranked inferred-label column names for a top-k value.

    :param inferred_label: Top-ranked predicted-label column name ending in ``_1``.
    :param top_k: Number of ranked columns to derive.

    :raises ValueError: If *top_k* > 1 but *inferred_label* does not end in ``_1``.

    :returns: ``[inferred_label, ..., {prefix}_{top_k}]``.
    """
    if top_k == 1:
        return [inferred_label]

    prefix, sep, rank_suffix = inferred_label.rpartition("_")
    if sep == "" or rank_suffix != "1":
        raise ValueError(
            "--f-measure-top-k > 1 requires --inferred-label to end with '_1' so ranked columns can be derived."
        )
    return [f"{prefix}_{rank}" for rank in range(1, top_k + 1)]


def build_f_measure_predictions(
    y_true: list[str],
    y_pred: list[str],
    labels_df: pd.DataFrame,
    inferred_labels_for_k: list[str],
) -> list[str]:
    """
    Return per-cell predictions for flat F-measure given a list of ranked label columns.

    When only one column is provided (k=1) the top-1 predictions are returned unchanged. Otherwise, a cell's true
    label replaces its prediction if it appears anywhere in the top-k columns; the top-1 prediction is used as
    fallback.

    :param y_true: Ground-truth labels for each cell.
    :param y_pred: Top-1 predicted labels for each cell.
    :param labels_df: Ranked predicted-label columns, one row per cell.
    :param inferred_labels_for_k: Ranked label columns in force for this k (already clamped).

    :returns: Per-cell predictions to feed into the flat confusion matrix.
    """
    if len(inferred_labels_for_k) == 1:
        return y_pred
    ranked_predictions = labels_df[inferred_labels_for_k].astype(str)
    return [
        true_label if true_label in top_k_predictions else fallback_prediction
        for true_label, top_k_predictions, fallback_prediction in zip(
            y_true,
            ranked_predictions.itertuples(index=False, name=None),
            y_pred,
        )
    ]


def effective_inferred_labels(
    inferred_label: str,
    k: int,
    labels_df: pd.DataFrame,
) -> list[str]:
    """
    Return ranked label columns for k, clamped to those that actually exist in labels_df.

    Stops at the first missing rank so that models with fewer ranked columns than k are handled gracefully: their
    metrics for k >= max_available_rank equal those at max_available_rank.

    :param inferred_label: Top-ranked predicted-label column name ending in ``_1``.
    :param k: Maximum k to derive columns for.
    :param labels_df: Ranked predicted-label columns, one row per cell.

    :returns: Ranked label columns present in *labels_df*, in rank order.
    """
    all_cols = ranked_inferred_label_columns(inferred_label, k)
    effective = []
    for col in all_cols:
        if col in labels_df.columns:
            effective.append(col)
        else:
            break
    if len(effective) < len(all_cols):
        logger.debug(
            "k=%d: clamped to %d ranked column(s) -- '%s' not found in inferred_labels.csv",
            k,
            len(effective),
            all_cols[len(effective)],
        )
    return effective
