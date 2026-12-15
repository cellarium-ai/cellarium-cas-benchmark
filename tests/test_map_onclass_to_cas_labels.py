"""End-to-end tests for converting OnClass predictions and benchmarking them."""

import json

import anndata
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cellarium.cas_benchmark.cli import benchmark_group
from cellarium.cas_benchmark.comparators.onclass.helpers.onclass_to_cas_annotation import onclass_to_cas_annotation
from tests._fixtures import MOCK_ONTOLOGY_RESOURCE

MODEL_NAME = "onclass_1.3_OnClass_full_fixture_refined_noquota"
PREDICTIONS = pd.DataFrame(
    {
        "predicted_label_1": ["CL:0000002", "CL:0000002"],
        "predicted_score_1": [0.8, 0.8],
        "predicted_label_2": ["CL:0000003", "CL:0000003"],
        "predicted_score_2": [0.2, 0.2],
    },
    index=["cell2", "cell1"],  # reversed relative to the H5AD
)
CROSSWALK = pd.DataFrame(
    {
        "onclass_cl_id": ["CL:0000002", "CL:0000003"],
        "cl_id": ["CL:0000002", "CL:0000003"],
        "cl_label": ["child_a", "child_b"],
    }
)


def _convert(
    tmp_path, *, predictions=PREDICTIONS, crosswalk=CROSSWALK, obs_names=("cell1", "cell2"), output="annotate"
):
    """Write fixture inputs and run the full OnClass converter."""
    h5ad_path = tmp_path / "sample.h5ad"
    anndata.AnnData(
        X=np.ones((2, 1), dtype=np.float32),
        obs=pd.DataFrame({"truth": ["CL:0000002", "CL:0000003"]}, index=list(obs_names)),
    ).write_h5ad(h5ad_path)
    predictions.to_csv(tmp_path / "predictions.csv")
    crosswalk.to_csv(tmp_path / "crosswalk.csv", index=False)
    (tmp_path / "ontology.json").write_text(json.dumps(MOCK_ONTOLOGY_RESOURCE))
    return onclass_to_cas_annotation(
        predictions_csv_path=str(tmp_path / "predictions.csv"),
        h5ad_path=str(h5ad_path),
        output_dir=str(tmp_path / "annotate_parent" / output),
        crosswalk_csv_path=str(tmp_path / "crosswalk.csv"),
        crosswalk_label_col="onclass_cl_id",
        crosswalk_cl_id_col="cl_id",
        crosswalk_cl_label_col="cl_label",
        ontology_resource_path=str(tmp_path / "ontology.json"),
        model_name=MODEL_NAME,
        top_k=2,
    )


def test_conversion_allows_unmapped_crosswalk_target(tmp_path):
    crosswalk = pd.concat(
        [
            CROSSWALK,
            pd.DataFrame({"onclass_cl_id": ["unseen_label"], "cl_id": [None], "cl_label": [None]}),
        ]
    )

    result = _convert(tmp_path, crosswalk=crosswalk)

    labels = pd.read_csv(result["inferred_labels_path"], index_col=0)
    assert labels["cas_cell_type_name_1"].tolist() == ["CL:0000002", "CL:0000002"]


def test_converted_output_benchmarks_with_top_one_hierarchical_and_top_k_flat(tmp_path):
    result = _convert(tmp_path)

    labels = pd.read_csv(result["inferred_labels_path"], index_col=0)
    assert labels.index.tolist() == ["cell1", "cell2"]
    assert labels["cas_cell_type_name_1"].tolist() == ["CL:0000002", "CL:0000002"]
    assert (
        json.loads((tmp_path / "annotate_parent" / "annotate" / "metadata.json").read_text())["model_name"]
        == MODEL_NAME
    )

    output_dir = tmp_path / "benchmark_results"
    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(
        [
            {
                "sample_id": "onclass_sample",
                "annotate_dir": result["output_dir"],
                "test_file_path": str(tmp_path / "sample.h5ad"),
                "model_name": MODEL_NAME,
                "dataset_id": "dataset_1",
                "donor_id": "donor_1",
                "assay": "assay_1",
                "suspension_type": "cell",
                "tissue": "tissue_1",
            }
        ]
    ).to_csv(manifest_path, index=False)
    cli = CliRunner().invoke(
        benchmark_group,
        [
            "all",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--gt-label",
            "truth",
            "--inferred-label",
            "cas_cell_type_name_1",
            "--ontology-resource",
            str(tmp_path / "ontology.json"),
            "--f-measure-top-k",
            "2",
        ],
    )
    assert cli.exit_code == 0, cli.output

    flat = pd.read_csv(output_dir / "f_measure_by_model_name.csv").iloc[0]
    assert flat["model_name"] == MODEL_NAME
    np.testing.assert_allclose(flat["f1_micro_k1"], 0.5)
    np.testing.assert_allclose(flat["f1_micro_k2"], 1.0)
    # top-1: cell1 exact (tp 2), cell2 predicts child_a vs child_b (shared parent tp 1, fp 1, fn 1)
    hierarchical = pd.read_csv(output_dir / "hierarchical_f_measure_by_model_name.csv").iloc[0]
    np.testing.assert_allclose(hierarchical["h_f1_micro"], 0.75)


@pytest.mark.parametrize(
    "overrides, match",
    [
        (
            {"crosswalk": pd.concat([CROSSWALK, CROSSWALK.iloc[:1]])},
            "must be unique",
        ),
        (
            {"crosswalk": CROSSWALK.iloc[:1]},
            r"OnClass class labels missing from the crosswalk: \['CL:0000003'\]",
        ),
        (
            {"predictions": pd.concat([PREDICTIONS, PREDICTIONS.iloc[:1]])},
            "duplicate barcodes",
        ),
        (
            {"obs_names": ("cell1", "cell1")},
            "observation names must be unique",
        ),
    ],
)
def test_conversion_rejects_invalid_supplied_data(tmp_path, overrides, match):
    with pytest.raises(ValueError, match=match):
        _convert(tmp_path, **overrides)
