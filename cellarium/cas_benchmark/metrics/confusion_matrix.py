"""
Confusion-matrix building, storage, and aggregation for CAS benchmarking.

The confusion matrix is the shared base artifact from which both F-measure and
hierarchical F-measure metrics are derived.  Rows represent true labels; columns
represent predicted labels.  All matrices are expanded to the full Cell Ontology
``cl_names`` label universe so that aggregation across runs is always safe.
"""

import typing as t

import numpy as np
import scipy.sparse

CM_MATRIX_FILENAME = "confusion_matrix.npz"
CM_META_FILENAME = "confusion_matrix_meta.json"
# Predicted-only label appended to the ontology universe for cells without a prediction.
UNASSIGNED_LABEL = "__unassigned__"


def build_confusion_matrix(
    y_true: t.List[str],
    y_pred: t.List[str],
    label_order: t.List[str],
) -> scipy.sparse.csr_matrix:
    """
    Build a sparse confusion matrix aligned to *label_order*.

    The matrix is ``len(label_order) × len(label_order)``.  Row *i* is the true
    class at position *i* in *label_order*; column *j* is the predicted class.

    :param y_true: Ground-truth label per cell.
    :param y_pred: Predicted label per cell (same length as *y_true*).
    :param label_order: Ordered list of all valid labels (the ontology ``cl_names``).
        This determines the row/column ordering of the matrix.
    :raises ValueError: If any label in *y_true* or *y_pred* is not present in
        *label_order*.  Check your crosswalk and ground-truth column.
    :returns: CSR sparse matrix of shape ``(len(label_order), len(label_order))``.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true and y_pred must have the same length, got {len(y_true)} and {len(y_pred)}.")

    label_set = set(label_order)
    bad_true = sorted({lbl for lbl in y_true if lbl not in label_set})
    bad_pred = sorted({lbl for lbl in y_pred if lbl not in label_set})

    if bad_true or bad_pred:
        parts = ["Labels found that are not in the ontology (cl_names)."]
        if bad_true:
            parts.append(f"  Ground-truth labels not in ontology ({len(bad_true)} unique): {bad_true[:10]}")
        if bad_pred:
            parts.append(f"  Predicted labels not in ontology ({len(bad_pred)} unique): {bad_pred[:10]}")
        parts.append("For Azimuth outputs, curate the crosswalk so every Azimuth label maps to a valid CL term ID.")
        raise ValueError("\n".join(parts))

    label_index = {label: index for index, label in enumerate(label_order)}
    n_labels = len(label_order)
    true_index = np.fromiter((label_index[label] for label in y_true), dtype=np.int64, count=len(y_true))
    pred_index = np.fromiter((label_index[label] for label in y_pred), dtype=np.int64, count=len(y_pred))

    keys, counts = np.unique(true_index * n_labels + pred_index, return_counts=True)
    rows, cols = np.divmod(keys, n_labels)
    return scipy.sparse.csr_matrix((counts.astype(np.int64), (rows, cols)), shape=(n_labels, n_labels))


def aggregate_confusion_matrices(
    cms: t.List[scipy.sparse.csr_matrix],
) -> scipy.sparse.csr_matrix:
    """
    Element-wise sum a list of confusion matrices.

    All matrices must have the same shape.  Use the ``label_order`` stored in each
    matrix's metadata to verify alignment before calling this function.

    :param cms: Non-empty list of sparse confusion matrices with identical shapes.

    :raises ValueError: If *cms* is empty or matrices have mismatched shapes.

    :returns: Summed CSR sparse matrix.
    """
    if not cms:
        raise ValueError("Cannot aggregate an empty list of confusion matrices.")

    shapes = {cm.shape for cm in cms}
    if len(shapes) > 1:
        raise ValueError(f"All confusion matrices must have the same shape; found shapes: {shapes}.")

    result = cms[0].astype(np.int64)
    for cm in cms[1:]:
        result = result + cm.astype(np.int64)
    return result.tocsr()
