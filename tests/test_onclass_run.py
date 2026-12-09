"""Unit tests for OnClass adapter-owned preprocessing and ranking."""

import anndata
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cellarium.cas_benchmark.comparators.onclass.run import _predictions_dataframe, _prepare_counts

MODEL_GENES = ["A", "B", "MISSING"]


def _adata(*, counts, symbols=("b", "A", "a", "unused"), obs_names=("c1",), x=None, layer=True, symbol_col=True):
    """Build an AnnData whose counts sit in a layer (default) or only in ``X``."""
    counts = np.asarray(counts, dtype=float).reshape(len(obs_names), -1)
    n_vars = counts.shape[1]
    var = pd.DataFrame(index=[f"decoy{i}" for i in range(n_vars)])
    if symbol_col:
        var["feature_name"] = list(symbols)
    matrix = counts if x is None else np.asarray(x, dtype=float).reshape(counts.shape)
    adata = anndata.AnnData(X=matrix, obs=pd.DataFrame(index=list(obs_names)), var=var)
    if layer:
        adata.layers["counts"] = counts
    return adata


@pytest.mark.parametrize("wrap", [np.asarray, sparse.csr_matrix])
def test_prepare_counts_sums_duplicates_uses_counts_layer_and_does_not_normalize(wrap):
    adata = _adata(counts=[3, 1, 4, 9], x=[100, 100, 100, 100])
    adata.layers["counts"] = wrap(adata.layers["counts"])

    counts, matched = _prepare_counts(adata=adata, model_genes=MODEL_GENES)

    assert matched == ["A", "B"]
    np.testing.assert_array_equal(counts, [[5, 3]])


def test_prepare_counts_falls_back_to_x_and_var_names():
    adata = _adata(counts=[[2, 7]], symbols=(), layer=False, symbol_col=False)
    adata.var_names = ["b", "a"]

    counts, matched = _prepare_counts(adata=adata, model_genes=MODEL_GENES)

    assert matched == ["A", "B"]
    np.testing.assert_array_equal(counts, [[7, 2]])


@pytest.mark.parametrize(
    "adata, match",
    [
        (anndata.AnnData(X=np.zeros((0, 2)), var=pd.DataFrame(index=["a", "b"])), "at least one cell"),
        (_adata(counts=[[1, 1, 1, 1], [1, 1, 1, 1]], obs_names=("c1", "c1")), "unique"),
        (_adata(counts=[1, 1, 1, 1], symbols=("a", " ", "b", "c")), "missing or empty"),
        (_adata(counts=[1, -1, 1, 1]), "negative"),
        (_adata(counts=[1, np.nan, 1, 1]), "finite"),
        (_adata(counts=[1, np.inf, 1, 1]), "finite"),
        (_adata(counts=[1, 1, 1, 1], symbols=("x", "y", "z", "w")), "do not overlap"),
    ],
)
def test_prepare_counts_rejects_invalid_input(adata, match):
    with pytest.raises(ValueError, match=match):
        _prepare_counts(adata=adata, model_genes=MODEL_GENES)


def test_predictions_rank_descending_with_original_index_tie_break():
    class_ids = ["CL:0000001", "CL:0000002", "CL:0000003"]  # index 2 plays an unseen class

    df = _predictions_dataframe(
        obs_names=["c1", "c2"],
        all_scores=np.array([[0.2, 0.2, 0.6], [0.5, 0.5, 0.0]]),
        class_ids=class_ids,
        top_k=2,
    )

    assert df.columns.tolist() == ["predicted_label_1", "predicted_score_1", "predicted_label_2", "predicted_score_2"]
    assert df.loc["c1"].tolist() == ["CL:0000003", 0.6, "CL:0000001", 0.2]
    assert df.loc["c2"].tolist() == ["CL:0000001", 0.5, "CL:0000002", 0.5]


@pytest.mark.parametrize(
    "scores",
    [
        np.ones((2, 3)),
        np.array([[0.1, np.nan, 0.2]]),
        np.array([[0.1, np.inf, 0.2]]),
        np.array([[0.1, -0.1, 0.2]]),
        np.zeros((1, 3)),
    ],
)
def test_predictions_reject_malformed_scores(scores):
    with pytest.raises(ValueError):
        _predictions_dataframe(obs_names=["c1"], all_scores=scores, class_ids=["a", "b", "c"], top_k=2)
