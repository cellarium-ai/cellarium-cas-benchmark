"""
Loading and validation of annotate-output inputs for benchmark computation.

A *sample* is one annotate output directory paired with the labelled ``.h5ad`` it was annotated from. Its contents
are read into plain Python structures; nothing here computes metrics or writes artifacts.
"""

import json
import typing as t
from pathlib import Path

import anndata
import pandas as pd
from cellarium.cas.cli._io import INFERRED_LABELS_FILENAME
from cellarium.cas.postprocessing.cell_ontology.cell_ontology_cache import CellOntologyCache

from cellarium.cas_benchmark.metrics.confusion_matrix import UNASSIGNED_LABEL

BENCHMARK_REQUIRED_FILES = (INFERRED_LABELS_FILENAME,)

__all__ = [
    "BENCHMARK_REQUIRED_FILES",
    "load_sample_data",
    "load_ontology_cache_from_resource",
]


def load_sample_data(
    annotate_dir: Path,
    test_file_path: Path,
    gt_label: str,
    inferred_label: str,
) -> t.Tuple[t.List[str], t.List[str], pd.DataFrame, pd.DataFrame]:
    """
    Load ground-truth labels, top-1 predictions, inferred labels, and missing predictions.

    Cells whose *inferred_label* is empty (NaN) have no prediction. They keep their ground-truth label, get
    ``UNASSIGNED_LABEL`` as prediction, and are listed in the returned ``cell_id``/``gt_label`` DataFrame.

    :param annotate_dir: Annotate output directory containing ``inferred_labels.csv``.
    :param test_file_path: Labelled ``.h5ad`` holding the ground-truth labels.
    :param gt_label: Column name in the ``.h5ad`` ``obs`` holding ground-truth labels.
    :param inferred_label: Column name in ``inferred_labels.csv`` holding top-ranked predictions.

    :raises ValueError: If the ground-truth column is absent from the ``.h5ad`` obs, the inferred-label column is
        absent from ``inferred_labels.csv``, or cell counts differ.

    :returns: ``(y_true, y_pred, labels_df, missing)`` tuple.
    """
    adata = anndata.read_h5ad(test_file_path, backed="r")
    try:
        obs = adata.obs
    finally:
        adata.file.close()
    if gt_label not in obs.columns:
        raise ValueError(
            f"Ground-truth column '{gt_label}' not found in {test_file_path}.\n"
            f"Available obs columns: {sorted(obs.columns.tolist())}"
        )
    y_true = obs[gt_label].astype(str).tolist()

    labels_csv = annotate_dir / INFERRED_LABELS_FILENAME
    labels_df = pd.read_csv(labels_csv, index_col=0)
    if inferred_label not in labels_df.columns:
        raise ValueError(
            f"Inferred-label column '{inferred_label}' not found in {labels_csv}.\n"
            f"Available columns: {sorted(labels_df.columns.tolist())}"
        )
    if len(y_true) != len(labels_df):
        raise ValueError(f"{test_file_path} has {len(y_true)} cells but {labels_csv} has {len(labels_df)} rows.")

    no_prediction = labels_df[inferred_label].isna().to_numpy()
    missing = pd.DataFrame(
        {
            "cell_id": labels_df.index[no_prediction],
            "gt_label": [label for label, absent in zip(y_true, no_prediction) if absent],
        }
    )
    y_pred = [
        UNASSIGNED_LABEL if absent else str(label)
        for label, absent in zip(labels_df[inferred_label], no_prediction, strict=True)
    ]

    return y_true, y_pred, labels_df, missing


def load_ontology_cache_from_resource(resource_path: Path) -> CellOntologyCache:
    """
    Build a ``CellOntologyCache`` from a shared ``ontology_resource.json`` file.

    :param resource_path: Path to the ontology resource file.

    :raises FileNotFoundError: If the resource file is absent.

    :returns: Cache for that ontology resource.
    """
    with open(resource_path) as fh:
        resource = json.load(fh)
    return CellOntologyCache(resource)
