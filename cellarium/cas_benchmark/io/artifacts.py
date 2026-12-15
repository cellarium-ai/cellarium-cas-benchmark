"""
Artifact persistence for CAS benchmarking.

An artifact is a directory containing the confusion matrix in SciPy's NPZ format plus a JSON metadata file.
Per-sample artifacts may also contain a missing-predictions CSV, read directly (``pandas.read_csv``) when needed;
its filename constant lives here.
"""

import json
import typing as t
from pathlib import Path

import pandas as pd
import scipy.sparse

MISSING_PREDICTIONS_FILENAME = "missing_predictions.csv"
CM_MATRIX_FILENAME = "confusion_matrix.npz"
CM_META_FILENAME = "confusion_matrix_meta.json"

__all__ = [
    "MISSING_PREDICTIONS_FILENAME",
    "load_confusion_matrix",
    "save_confusion_matrix",
    "plain_value",
]


def plain_value(value: t.Any) -> t.Any:
    """Convert numpy scalars and missing values to plain Python values for JSON and CSV output."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def save_confusion_matrix(
    cm: scipy.sparse.csr_matrix,
    meta: t.Dict[str, t.Any],
    output_dir: t.Union[str, Path],
) -> None:
    """
    Save a sparse confusion matrix and its metadata to *output_dir*.

    Writes two files:

    - ``confusion_matrix.npz`` -- the sparse matrix in SciPy's NPZ format.
    - ``confusion_matrix_meta.json`` -- JSON metadata (model_name, test_sample, label_order, ...).

    :param cm: Sparse confusion matrix to save.
    :param meta: Metadata dict (must contain at minimum ``model_name``, ``label_order``, ``matrix_shape``).
    :param output_dir: Directory to write files into (created if absent).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scipy.sparse.save_npz(str(output_dir / CM_MATRIX_FILENAME), cm.tocsr())
    with open(output_dir / CM_META_FILENAME, "w") as fh:
        json.dump(meta, fh, indent=2)


def load_confusion_matrix(
    source_dir: t.Union[str, Path],
) -> t.Tuple[scipy.sparse.csr_matrix, t.Dict[str, t.Any]]:
    """
    Load a sparse confusion matrix and its metadata from *source_dir*.

    :param source_dir: Directory containing ``confusion_matrix.npz`` and ``confusion_matrix_meta.json``.
    :returns: ``(cm, meta)`` tuple.
    :raises FileNotFoundError: If either required file is absent.
    """
    source_dir = Path(source_dir)
    matrix_path = source_dir / CM_MATRIX_FILENAME
    meta_path = source_dir / CM_META_FILENAME

    if not matrix_path.exists():
        raise FileNotFoundError(f"Confusion matrix not found: {matrix_path}. Run the confusion-matrix step first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Confusion matrix metadata not found: {meta_path}.")

    cm = scipy.sparse.load_npz(str(matrix_path)).tocsr()
    with open(meta_path) as fh:
        meta = json.load(fh)
    return cm, meta
