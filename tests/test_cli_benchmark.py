import json
import shutil
import typing as t
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from cellarium.cas_benchmark.cli import benchmark_group
from cellarium.cas_benchmark.io import load_manifest, validate_group_by
from cellarium.cas_benchmark.metrics.top_k import ranked_inferred_label_columns
from cellarium.cas_benchmark.pipeline import (
    run_aggregate,
    run_aggregate_step,
    run_build_cms,
    run_confusion_matrix_step,
    run_f_measure_step,
    run_hierarchical_f_measure_step,
    run_report_metrics,
)
from tests._fixtures import MOCK_ONTOLOGY_RESOURCE


def _write_json(path: Path, payload: t.Dict[str, t.Any]) -> None:
    with open(path, "w") as f:
        json.dump(payload, f)


def _manifest_row(
    annotate_dir: Path,
    test_file_path: Path,
    *,
    sample_id: str = "run_model_a_sample_1",
    model_name: str = "m1",
    dataset_id: str = "d1",
) -> t.Dict[str, t.Any]:
    return {
        "sample_id": sample_id,
        "annotate_dir": str(annotate_dir),
        "test_file_path": str(test_file_path),
        "model_name": model_name,
        "dataset_id": dataset_id,
        "donor_id": "donor_1",
        "assay": "assay_1",
        "suspension_type": "cell",
        "tissue": "tissue_1",
    }


def _write_benchmark_fixture(
    tmp_path: Path,
    include_rank_3: bool = True,
) -> t.Tuple[Path, Path, Path, Path]:
    input_path = tmp_path / "sample.h5ad"
    cell_ids = ["cell_1", "cell_2", "cell_3"]
    adata = anndata.AnnData(
        X=np.ones((3, 1), dtype=np.float32),
        obs=pd.DataFrame(
            {"truth": ["CL:0000002", "CL:0000003", "CL:0000004"]},
            index=cell_ids,
        ),
        var=pd.DataFrame(index=["gene_1"]),
    )
    adata.write_h5ad(input_path)

    annotate_parent = tmp_path / "annotate_outputs"
    annotate_dir = annotate_parent / "run_model_a_sample_1"
    annotate_dir.mkdir(parents=True)

    _write_json(annotate_dir / "metadata.json", {"input_path": str(input_path), "model_name": "m1"})
    _write_json(annotate_dir / "ontology_resource.json", MOCK_ONTOLOGY_RESOURCE)
    _write_json(annotate_dir / "ontology_response.json", {})

    inferred_labels = pd.DataFrame(
        {
            "cas_cell_type_name_1": ["CL:0000002", "CL:0000002", "CL:0000002"],
            "cas_cell_type_name_2": ["CL:0000001", "CL:0000003", "CL:0000004"],
        },
        index=cell_ids,
    )
    if include_rank_3:
        inferred_labels["cas_cell_type_name_3"] = ["CL:0000001", "CL:0000001", "CL:0000001"]
    inferred_labels.to_csv(annotate_dir / "inferred_labels.csv")

    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame([_manifest_row(annotate_dir, input_path)]).to_csv(manifest_path, index=False)

    return annotate_parent, tmp_path / "benchmark_results", annotate_dir / "ontology_resource.json", manifest_path


def _run_pipeline(
    manifest_path: Path,
    benchmark_dir: Path,
    ontology_resource: Path,
    group_by: t.Sequence[str] = ("model_name",),
    f_measure_top_k: int = 1,
) -> None:
    manifest = load_manifest(manifest_path)
    run_confusion_matrix_step(
        manifest=manifest,
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource,
        gt_label="truth",
        inferred_label="cas_cell_type_name_1",
        f_measure_top_k=f_measure_top_k,
    )
    run_aggregate_step(manifest=manifest, output_dir=benchmark_dir, group_by=group_by)
    run_f_measure_step(manifest=manifest, output_dir=benchmark_dir, group_by=())
    run_f_measure_step(manifest=manifest, output_dir=benchmark_dir, group_by=group_by)


def test_top_k_flat_f_measure_does_not_change_hierarchical(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)

    _run_pipeline(manifest_path, benchmark_dir, ontology_resource_path, f_measure_top_k=2)
    run_hierarchical_f_measure_step(
        manifest=load_manifest(manifest_path),
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
    )

    assert (benchmark_dir / "cm_raw_k1").exists()
    assert (benchmark_dir / "cm_raw_k2").exists()
    assert not (benchmark_dir / "cm_raw").exists()

    per_sample = pd.read_csv(benchmark_dir / "f_measure_per_sample.csv").iloc[0]
    assert per_sample["tp_k2"] == 3
    assert per_sample["fp_k2"] == 0
    assert per_sample["fn_k2"] == 0
    np.testing.assert_allclose(per_sample["f1_micro_k2"], 1.0)
    assert "f1_micro_k1" in per_sample.index

    per_group = pd.read_csv(benchmark_dir / "f_measure_by_model_name.csv").iloc[0]
    assert per_group["tp_k2"] == 3
    assert per_group["fp_k2"] == 0
    assert per_group["fn_k2"] == 0
    np.testing.assert_allclose(per_group["f1_micro_k2"], 1.0)

    hierarchical = pd.read_csv(benchmark_dir / "hierarchical_f_measure_per_sample.csv").iloc[0]
    assert hierarchical["h_fp"] > 0
    assert hierarchical["h_fn"] > 0
    assert hierarchical["coverage"] == 1.0


def test_ranked_inferred_label_columns_requires_top_one_suffix():
    with pytest.raises(ValueError, match="requires --inferred-label to end with '_1'"):
        ranked_inferred_label_columns("prediction", 2)


def test_top_k_clamps_to_available_columns(tmp_path):
    """When k exceeds available ranked columns, metrics are clamped to max available rank."""
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path, include_rank_3=False)

    _run_pipeline(manifest_path, benchmark_dir, ontology_resource_path, f_measure_top_k=3)

    per_sample = pd.read_csv(benchmark_dir / "f_measure_per_sample.csv").iloc[0]
    assert per_sample["f1_micro_k3"] == per_sample["f1_micro_k2"]
    assert per_sample["tp_k3"] == per_sample["tp_k2"]


def test_default_top_one_preserves_existing_flat_f_measure(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)

    _run_pipeline(manifest_path, benchmark_dir, ontology_resource_path)

    per_sample = pd.read_csv(benchmark_dir / "f_measure_per_sample.csv").iloc[0]
    assert per_sample["tp_k1"] == 1
    assert per_sample["fp_k1"] == 2
    assert per_sample["fn_k1"] == 2
    np.testing.assert_allclose(per_sample["f1_micro_k1"], 1 / 3)

    per_group = pd.read_csv(benchmark_dir / "f_measure_by_model_name.csv").iloc[0]
    assert per_group["tp_k1"] == 1
    assert per_group["fp_k1"] == 2
    assert per_group["fn_k1"] == 2
    np.testing.assert_allclose(per_group["f1_micro_k1"], 1 / 3)


def test_top_k_option_is_only_on_matrix_build_commands():
    runner = CliRunner()

    confusion_matrix_help = runner.invoke(benchmark_group, ["confusion-matrix", "--help"])
    all_help = runner.invoke(benchmark_group, ["all", "--help"])
    hierarchical_help = runner.invoke(benchmark_group, ["hierarchical", "--help"])

    assert confusion_matrix_help.exit_code == 0
    assert all_help.exit_code == 0
    assert hierarchical_help.exit_code == 0
    assert "--f-measure-top-k" in confusion_matrix_help.output
    assert "--f-measure-top-k" in all_help.output
    assert "--f-measure-top-k" not in hierarchical_help.output


def test_cells_without_prediction_are_scored_unassigned(tmp_path):
    annotate_parent, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)
    labels_path = annotate_parent / "run_model_a_sample_1" / "inferred_labels.csv"
    labels = pd.read_csv(labels_path, index_col=0)
    labels.loc["cell_2"] = np.nan
    labels.to_csv(labels_path)

    _run_pipeline(manifest_path, benchmark_dir, ontology_resource_path)
    run_hierarchical_f_measure_step(
        manifest=load_manifest(manifest_path),
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
    )

    missing = pd.read_csv(benchmark_dir / "cm_raw_k1" / "run_model_a_sample_1" / "missing_predictions.csv")
    assert missing.to_dict("records") == [{"cell_id": "cell_2", "gt_label": "CL:0000003"}]
    per_sample = pd.read_csv(benchmark_dir / "f_measure_per_sample.csv").iloc[0]
    assert per_sample[["n_cells_total", "n_cells_missing"]].tolist() == [3, 1]
    assert per_sample["coverage"] == pytest.approx(2 / 3)
    assert per_sample[["tp_k1", "fp_k1", "fn_k1"]].tolist() == [1, 2, 2]
    hierarchical = pd.read_csv(benchmark_dir / "hierarchical_f_measure_per_sample.csv").iloc[0]
    assert hierarchical[["h_tp", "h_fp", "h_fn"]].tolist() == [3, 1, 4]


def test_no_missing_predictions_file_when_every_cell_is_predicted(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)

    _run_pipeline(manifest_path, benchmark_dir, ontology_resource_path)

    assert not (benchmark_dir / "cm_raw_k1" / "run_model_a_sample_1" / "missing_predictions.csv").exists()
    assert pd.read_csv(benchmark_dir / "f_measure_per_sample.csv")["coverage"].iloc[0] == 1.0


def test_group_by_composite_columns_aggregate_and_name_output(tmp_path):
    annotate_parent, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)

    second_dir = annotate_parent / "run_model_a_sample_2"
    shutil.copytree(annotate_parent / "run_model_a_sample_1", second_dir)

    manifest = pd.read_csv(manifest_path)
    second_row = manifest.iloc[0].copy()
    second_row["sample_id"] = "run_model_a_sample_2"
    second_row["annotate_dir"] = str(second_dir)
    second_row["dataset_id"] = "d2"
    pd.concat([manifest, second_row.to_frame().T], ignore_index=True).to_csv(manifest_path, index=False)

    manifest_df = load_manifest(manifest_path)

    run_confusion_matrix_step(
        manifest=manifest_df,
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
        gt_label="truth",
        inferred_label="cas_cell_type_name_1",
    )

    run_aggregate_step(manifest=manifest_df, output_dir=benchmark_dir, group_by=("model_name",))
    run_f_measure_step(manifest=manifest_df, output_dir=benchmark_dir, group_by=("model_name",))
    by_model = pd.read_csv(benchmark_dir / "f_measure_by_model_name.csv")
    assert len(by_model) == 1
    assert by_model.loc[0, "n_samples"] == 2
    assert by_model.loc[0, "tp_k1"] == 2

    run_aggregate_step(
        manifest=manifest_df,
        output_dir=benchmark_dir,
        group_by=("model_name", "dataset_id"),
    )
    run_f_measure_step(
        manifest=manifest_df,
        output_dir=benchmark_dir,
        group_by=("model_name", "dataset_id"),
    )
    by_model_dataset = pd.read_csv(benchmark_dir / "f_measure_by_model_name__dataset_id.csv")
    assert len(by_model_dataset) == 2
    assert set(by_model_dataset["dataset_id"]) == {"d1", "d2"}


def test_confusion_matrix_step_processes_samples_in_parallel(tmp_path):
    annotate_parent, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)

    second_dir = annotate_parent / "run_model_a_sample_2"
    shutil.copytree(annotate_parent / "run_model_a_sample_1", second_dir)

    manifest = pd.read_csv(manifest_path)
    second_row = manifest.iloc[0].copy()
    second_row["sample_id"] = "run_model_a_sample_2"
    second_row["annotate_dir"] = str(second_dir)
    pd.concat([manifest, second_row.to_frame().T], ignore_index=True).to_csv(manifest_path, index=False)

    run_confusion_matrix_step(
        manifest=load_manifest(manifest_path),
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
        gt_label="truth",
        inferred_label="cas_cell_type_name_1",
        max_workers=2,
    )

    assert (benchmark_dir / "cm_raw_k1" / "run_model_a_sample_1").exists()
    assert (benchmark_dir / "cm_raw_k1" / "run_model_a_sample_2").exists()


def test_confusion_matrix_step_rejects_zero_workers(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)

    with pytest.raises(ValueError, match="max_workers"):
        run_confusion_matrix_step(
            manifest=load_manifest(manifest_path),
            output_dir=benchmark_dir,
            ontology_resource_path=ontology_resource_path,
            gt_label="truth",
            inferred_label="cas_cell_type_name_1",
            max_workers=0,
        )


def test_cli_all_command_runs_from_manifest(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)
    runner = CliRunner()

    result = runner.invoke(
        benchmark_group,
        [
            "all",
            "--manifest",
            str(manifest_path),
            "--output-dir",
            str(benchmark_dir),
            "--gt-label",
            "truth",
            "--inferred-label",
            "cas_cell_type_name_1",
            "--ontology-resource",
            str(ontology_resource_path),
            "--group-by-list",
            "model_name,dataset_id",
            "--group-by-list",
            "model_name",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (benchmark_dir / "f_measure_by_model_name__dataset_id.csv").exists()
    assert (benchmark_dir / "hierarchical_f_measure_by_model_name__dataset_id.csv").exists()


def test_report_empty_group_by_writes_per_sample_only(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    run_confusion_matrix_step(
        manifest=manifest,
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
        gt_label="truth",
        inferred_label="cas_cell_type_name_1",
    )

    run_f_measure_step(manifest=manifest, output_dir=benchmark_dir, group_by=())
    run_hierarchical_f_measure_step(
        manifest=manifest,
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
        group_by=(),
    )

    assert (benchmark_dir / "f_measure_per_sample.csv").exists()
    assert (benchmark_dir / "hierarchical_f_measure_per_sample.csv").exists()
    assert not (benchmark_dir / "f_measure_by_model_name.csv").exists()


def test_aggregate_requires_group_by(tmp_path):
    _, benchmark_dir, _, manifest_path = _write_benchmark_fixture(tmp_path)
    manifest = load_manifest(manifest_path)

    with pytest.raises(ValueError, match="at least one column"):
        run_aggregate_step(manifest=manifest, output_dir=benchmark_dir, group_by=())


def test_manager_worker_entry_points(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)
    run_build_cms(
        manifest_path=manifest_path,
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
        gt_label="truth",
        inferred_label="cas_cell_type_name_1",
    )
    assert (benchmark_dir / "cm_raw_k1" / "run_model_a_sample_1").exists()

    run_aggregate(
        manifest_path=manifest_path,
        output_dir=benchmark_dir,
        group_by=("model_name",),
    )
    assert (benchmark_dir / "cm_aggregate_k1" / "model_name" / "m1").exists()

    run_report_metrics(
        manifest_path=manifest_path,
        output_dir=benchmark_dir,
        group_by=(),
        ontology_resource_path=ontology_resource_path,
    )
    assert (benchmark_dir / "f_measure_per_sample.csv").exists()
    assert (benchmark_dir / "hierarchical_f_measure_per_sample.csv").exists()

    run_report_metrics(
        manifest_path=manifest_path,
        output_dir=benchmark_dir,
        group_by=("model_name",),
        ontology_resource_path=ontology_resource_path,
    )
    assert (benchmark_dir / "f_measure_by_model_name.csv").exists()
    assert (benchmark_dir / "hierarchical_f_measure_by_model_name.csv").exists()


def test_manifest_rejects_duplicate_annotate_dir(tmp_path):
    _, _, _, manifest_path = _write_benchmark_fixture(tmp_path)
    manifest = pd.read_csv(manifest_path)
    duplicate = manifest.iloc[0].copy()
    duplicate["sample_id"] = "run_model_a_sample_2"
    pd.concat([manifest, duplicate.to_frame().T], ignore_index=True).to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="duplicate annotate_dir"):
        load_manifest(manifest_path)


def test_manifest_rejects_missing_required_column(tmp_path):
    _, _, _, manifest_path = _write_benchmark_fixture(tmp_path)
    manifest = pd.read_csv(manifest_path).drop(columns=["model_name"])
    manifest.to_csv(manifest_path, index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_manifest(manifest_path)


def test_group_by_rejects_path_column(tmp_path):
    _, _, _, manifest_path = _write_benchmark_fixture(tmp_path)
    manifest = load_manifest(manifest_path)

    with pytest.raises(ValueError, match="path or sample identity"):
        validate_group_by(manifest, ("test_file_path",))


def test_confusion_matrix_step_skips_existing_samples(tmp_path):
    _, benchmark_dir, ontology_resource_path, manifest_path = _write_benchmark_fixture(tmp_path)
    manifest = load_manifest(manifest_path)
    kwargs = dict(
        manifest=manifest,
        output_dir=benchmark_dir,
        ontology_resource_path=ontology_resource_path,
        gt_label="truth",
        inferred_label="cas_cell_type_name_1",
        max_workers=1,
    )
    run_confusion_matrix_step(**kwargs)
    meta_files = sorted((benchmark_dir / "cm_raw_k1").rglob("confusion_matrix_meta.json"))
    before = [f.stat().st_mtime_ns for f in meta_files]

    run_confusion_matrix_step(**kwargs)

    assert meta_files
    assert [f.stat().st_mtime_ns for f in meta_files] == before
