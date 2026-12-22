"""Additive flat F-measure counts extracted from a confusion matrix."""

import numpy as np
import scipy.sparse

__all__ = ["flat_counts"]


def flat_counts(*, cm: scipy.sparse.csr_matrix) -> np.ndarray:
    """Return TP, FP and FN rows in label order.

    Rows are ``(tp, fp, fn)`` and columns follow the matrix's label order, so callers can pool counts across
    bootstrap draws before scoring. Counts are integer, matching the flat metric's pre-refactor behaviour.

    :param cm: Square sparse confusion matrix, rows = true labels, cols = predicted labels.

    :returns: ``(3, n_labels)`` integer array.
    """
    tp = cm.diagonal().astype(np.int64, copy=False)
    fp = np.asarray(cm.sum(axis=0)).ravel().astype(np.int64, copy=False) - tp
    fn = np.asarray(cm.sum(axis=1)).ravel().astype(np.int64, copy=False) - tp
    return np.stack((tp, fp, fn))
