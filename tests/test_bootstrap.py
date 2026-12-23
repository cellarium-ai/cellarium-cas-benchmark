import shutil
import tarfile

import numpy as np
import pandas as pd
import scipy.sparse
from click.testing import CliRunner

from cellarium.cas_benchmark.cli import benchmark_group
from cellarium.cas_benchmark.metrics.bootstrap import compute_bootstrap_metrics, compute_pairwise_comparisons
from cellarium.cas_benchmark.metrics.bootstrap.sample import generate_bootstrap_samples
from cellarium.cas_benchmark.metrics.counts.flat import flat_counts
from cellarium.cas_benchmark.metrics.counts.hierarchical import hierarchical_counts
from cellarium.cas_benchmark.metrics.f_measure import (
    compute_f_measure_from_cm,
    compute_hierarchical_f_measure_from_cm,
)
from tests._fixtures import LABELS, ONTOLOGY_CACHE
from tests.test_cli_benchmark import _manifest_row, _write_benchmark_fixture


def _random_confusion_matrices(seed: int, n_groups: int, fractional: bool) -> list[scipy.sparse.csr_matrix]:
    rng = np.random.default_rng(seed=seed)
    matrices = []
    for _ in range(n_groups):
        values = rng.random(size=(4, 4)) * 3 if fractional else rng.integers(low=0, high=12, size=(4, 4))
        matrices.append(scipy.sparse.csr_matrix(values))
    return matrices


def _pool(matrix_list, weights) -> scipy.sparse.csr_matrix:
    return sum((cm * weight for cm, weight in zip(matrix_list, weights, strict=True)), start=0 * matrix_list[0])


def test_vectorized_bootstrap_matches_scoring_pooled_matrices():
    """Resampling additive counts must equal summing sampled matrices before scoring.

    Hierarchical values can differ in the last bit because float summation order follows node order; the
    tolerance reflects summation order, not a scoring difference.
    """
    samples = generate_bootstrap_samples(n_groups=5, n_resamples=40, seed=11)
    draws = np.vstack(([1, 1, 1, 1, 1], samples))
    for fractional, hierarchical in ((False, False), (True, True)):
        matrices = _random_confusion_matrices(seed=5, n_groups=5, fractional=fractional)

        def extract(cm):
            if hierarchical:
                return hierarchical_counts(cm=cm, label_order=LABELS, ontology_cache=ONTOLOGY_CACHE)
            return flat_counts(cm=cm)

        def score(cm):
            if hierarchical:
                return compute_hierarchical_f_measure_from_cm(cm=cm, label_order=LABELS, ontology_cache=ONTOLOGY_CACHE)
            return compute_f_measure_from_cm(cm=cm)

        per_matrix = [extract(cm=cm) for cm in matrices]
        if hierarchical:
            nodes = sorted(set().union(*per_matrix))
            counts = np.array([[row.get(node, [0.0, 0.0, 0.0]) for node in nodes] for row in per_matrix])
            counts = counts.transpose(0, 2, 1)
        else:
            counts = np.stack(per_matrix)
        vectorized = compute_bootstrap_metrics(samples=samples, counts=counts, hierarchical=hierarchical)
        expected = [score(cm=_pool(matrices, row)) for row in draws]
        for name, values in vectorized.items():
            np.testing.assert_allclose(values, [row[name] for row in expected], rtol=1e-12, atol=1e-12)


def test_simultaneous_bounds():
    scores = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    result = compute_pairwise_comparisons(scores=scores)
    np.testing.assert_allclose(result["difference"], [1, 1, 0])
    np.testing.assert_allclose(result["simultaneous_ci_upper"], [2, 2, np.sqrt(3)])


def test_shared_donor_draws(tmp_path):
    parent, out, ontology, manifest = _write_benchmark_fixture(tmp_path)
    rows = []
    for model in ("a", "b"):
        for i in range(3):
            sample = f"{model}{i}"
            path = tmp_path / f"{i}.h5ad"
            shutil.copyfile(src=tmp_path / "sample.h5ad", dst=path)
            directory = parent / sample
            shutil.copytree(src=parent / "run_model_a_sample_1", dst=directory)
            if i == 2 and model == "a":
                file = directory / "inferred_labels.csv"
                predictions = pd.read_csv(file, index_col=0)
                predictions.iloc[1:, 0] = predictions.iloc[1:, 1]
                predictions.to_csv(file)
            rows.append(
                _manifest_row(
                    annotate_dir=directory,
                    test_file_path=path,
                    sample_id=sample,
                    model_name=model,
                    dataset_id="x" if i < 2 else "y",
                )
            )
    pd.DataFrame(rows[::-1]).to_csv(manifest, index=False)
    runner = CliRunner()
    options = ["--output-dir", str(out), "--ontology-resource", str(ontology), "--bootstrap-n-resamples", "131"]
    result = runner.invoke(
        benchmark_group,
        [
            "all",
            *options,
            "--manifest",
            str(manifest),
            "--gt-label",
            "truth",
            "--inferred-label",
            "cas_cell_type_name_1",
            "--group-by-list",
            "model_name,dataset_id,donor_id",
            "--bootstrap",
            "--f-measure-top-k",
            "2",
            "--max-workers",
            "1",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    draws = (
        pd.read_csv(out / "bootstrap_samples.csv")
        .pivot(index="bootstrap_id", columns="dataset_id", values="multiplicity")
        .fillna(0)
    )
    assert (draws.x + draws.y == 2).all()
    scores = pd.read_csv(out / "bootstrap_metrics.csv")
    a = scores[scores.model_name == "a"].set_index("bootstrap_id")
    np.testing.assert_allclose(a.f1_micro_k1.iloc[1:], (2 * draws.x + 3 * draws.y) / (6 * draws.x + 3 * draws.y))
    np.testing.assert_allclose(scores.f1_micro_k2, 1)
    assert (scores.coverage == 1).all()
    assert scores.groupby("bootstrap_id").n_cells_total.nunique().eq(1).all()
    ci = pd.read_csv(out / "bootstrap_confidence_intervals.csv")
    np.testing.assert_allclose(ci.query("model_name == 'a' and metric == 'f1_micro_k1'").estimate, 5 / 9)
    np.testing.assert_allclose(ci.query("model_name == 'a' and metric == 'coverage'").estimate, 1.0)
    pairs = pd.read_csv(out / "bootstrap_pairwise_comparisons.csv").set_index("metric")
    np.testing.assert_allclose(pairs.loc["f1_micro_k1", "difference"], 2 / 9)
    assert pairs.loc["f1_micro_k2", "simultaneous_ci_upper"] == 0
    assert "h_f1_macro" in pairs.index
    with tarfile.open(name=out / "confusion_matrices.tar") as archive:
        archive.extractall(path=out, filter="data")
    result = runner.invoke(benchmark_group, ["bootstrap", *options])
    assert result.exit_code == 0, result.output
    pd.testing.assert_frame_equal(scores, pd.read_csv(out / "bootstrap_metrics.csv"))
    shutil.rmtree(out / "cm_aggregate_k1/model_name__dataset_id__donor_id/b__x__donor_1")
    result = runner.invoke(benchmark_group, ["bootstrap", *options])
    assert "Mismatched resampling units" in result.output


def test_bootstrap_accepts_models_with_different_coverage(tmp_path):
    parent, out, ontology, manifest = _write_benchmark_fixture(tmp_path)
    rows = []
    for model in ("a", "b"):
        directory = parent / f"{model}0"
        shutil.copytree(src=parent / "run_model_a_sample_1", dst=directory)
        if model == "b":
            file = directory / "inferred_labels.csv"
            predictions = pd.read_csv(file, index_col=0)
            predictions.iloc[0, 0] = np.nan
            predictions.to_csv(file)
        rows.append(
            _manifest_row(
                annotate_dir=directory,
                test_file_path=tmp_path / "sample.h5ad",
                sample_id=f"{model}0",
                model_name=model,
                dataset_id="x",
            )
        )
    pd.DataFrame(rows).to_csv(manifest, index=False)
    result = CliRunner().invoke(
        benchmark_group,
        [
            "all",
            "--output-dir",
            str(out),
            "--ontology-resource",
            str(ontology),
            "--manifest",
            str(manifest),
            "--gt-label",
            "truth",
            "--inferred-label",
            "cas_cell_type_name_1",
            "--group-by-list",
            "model_name,dataset_id,donor_id",
            "--bootstrap",
            "--f-measure-top-k",
            "2",
            "--max-workers",
            "1",
            "--bootstrap-n-resamples",
            "11",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    scores = pd.read_csv(out / "bootstrap_metrics.csv")
    observed = scores[scores.bootstrap_id == 0].set_index("model_name")
    assert observed.loc["a", "coverage"] == 1.0
    np.testing.assert_allclose(observed.loc["b", "coverage"], 2 / 3)
    assert observed.loc["a", "n_cells_total"] == observed.loc["b", "n_cells_total"]
