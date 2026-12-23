"""Additive hierarchical F-measure counts extracted from a confusion matrix."""

import scipy.sparse
from cellarium.cas.postprocessing.cell_ontology.cell_ontology_cache import CellOntologyCache

from cellarium.cas_benchmark.metrics.confusion_matrix import UNASSIGNED_LABEL

__all__ = ["hierarchical_counts"]


def hierarchical_counts(
    *, cm: scipy.sparse.csr_matrix, label_order: list[str], ontology_cache: CellOntologyCache
) -> dict[str, list[float]]:
    """Return each ontology ancestor's ``[tp, fp, fn]``.

    Each nonzero matrix cell contributes to the ancestor nodes of its true and predicted labels, so node counts
    are additive across bootstrap draws and can be pooled before scoring. Fractional cell counts are preserved.

    :param cm: Square sparse confusion matrix, rows = true labels, cols = predicted labels.
    :param label_order: Labels corresponding to the matrix rows and columns.
    :param ontology_cache: Ontology used for ancestor lookup; the root is excluded.

    :returns: Mapping of ontology node to ``[tp, fp, fn]``, including nodes that are only ever predicted.
    """
    tp, fp, fn = range(3)
    counts: dict[str, list[float]] = {}
    entries = cm.tocoo()
    for row, col, count in zip(entries.row, entries.col, entries.data, strict=True):
        if count == 0:
            continue
        weight = float(count)
        truth = ontology_cache.get_ancestors(label_order[row], remove_root=True)
        prediction = (
            set()
            if label_order[col] == UNASSIGNED_LABEL
            else ontology_cache.get_ancestors(label_order[col], remove_root=True)
        )
        for node in truth | prediction:
            if node not in counts:
                counts[node] = [0.0, 0.0, 0.0]
            if node not in truth:
                counts[node][fp] += weight
            elif node not in prediction:
                counts[node][fn] += weight
            else:
                counts[node][tp] += weight
    return counts
