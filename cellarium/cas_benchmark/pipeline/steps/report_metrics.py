"""
Metric report step.

Turns confusion-matrix artifacts into per-sample and grouped CSV reports. Metric math stays in ``metrics``; this
module owns row identity, coverage, filenames, and CSV serialization.
"""

import typing as t
from pathlib import Path

import pandas as pd
import scipy.sparse
from cellarium.cas.logging import logger

from cellarium.cas_benchmark import io
from cellarium.cas_benchmark.metrics.f_measure import compute_f_measure_from_cm
from cellarium.cas_benchmark.metrics.hierarchical_f_measure import (
    compute_hierarchical_f_measure_from_cm,
)

__all__ = ["run_f_measure_step", "run_hierarchical_f_measure_step"]

MetricFunction = t.Callable[[scipy.sparse.csr_matrix, dict[str, t.Any]], dict[str, t.Any]]
SuffixFunction = t.Callable[[int], str]


def _coverage(meta: dict[str, t.Any]) -> dict[str, t.Any]:
    """Return ``n_cells_total``, ``n_cells_missing``, and ``coverage`` from confusion-matrix metadata."""
    total = meta.get("n_cells_total")
    missing = meta.get("n_cells_missing")
    coverage = None if total is None or missing is None or total == 0 else (total - missing) / total
    return {"n_cells_total": total, "n_cells_missing": missing, "coverage": coverage}


def _identity_row(record: dict[str, t.Any], manifest: pd.DataFrame) -> dict[str, t.Any]:
    """Return non-path manifest columns for a per-sample metrics row."""
    return {
        column: io.plain_value(record[column]) for column in manifest.columns if column not in io.MANIFEST_PATH_COLUMNS
    }


def _sample_metric_rows(
    *,
    manifest: pd.DataFrame,
    k_cm_dirs: dict[int, Path],
    metric_fn: MetricFunction,
    suffix_fn: SuffixFunction,
    include_coverage: bool,
) -> list[dict[str, t.Any]]:
    """Build metric rows for every manifest sample."""
    if 1 not in k_cm_dirs:
        raise FileNotFoundError("cm_raw_k1 is required to report per-sample metrics.")

    rows: list[dict[str, t.Any]] = []
    for record in manifest.to_dict("records"):
        sample_name = io.safe_dirname(str(record["sample_id"]))
        _, meta_k1 = io.load_confusion_matrix(k_cm_dirs[1] / sample_name)
        row = _identity_row(record, manifest)
        if include_coverage:
            row.update(_coverage(meta_k1))
        for k, cm_dir in sorted(k_cm_dirs.items()):
            cm, _ = io.load_confusion_matrix(cm_dir / sample_name)
            metrics = metric_fn(cm, meta_k1)
            row.update({f"{name}{suffix_fn(k)}": value for name, value in metrics.items()})
        rows.append(row)
    return rows


def _aggregate_roots(output_dir: Path, group_by_name: str, k_values: t.Iterable[int]) -> dict[int, Path]:
    """Return the grouped-artifact root directory for each k."""
    return {k: io.cm_aggregate_k_dir(output_dir, k) / group_by_name for k in k_values}


def _group_metric_rows(
    *,
    manifest: pd.DataFrame,
    group_by: tuple[str, ...],
    aggregate_roots: dict[int, Path],
    metric_fn: MetricFunction,
    suffix_fn: SuffixFunction,
    include_coverage: bool,
) -> list[dict[str, t.Any]]:
    """Build metric rows for every manifest group."""
    if 1 not in aggregate_roots:
        raise FileNotFoundError("cm_aggregate_k1 is required to report grouped metrics.")

    rows: list[dict[str, t.Any]] = []
    for group_key, _ in io.iter_manifest_groups(manifest, group_by):
        group_name = io.group_slug(group_key)
        _, meta_k1 = io.load_confusion_matrix(aggregate_roots[1] / group_name)
        row = {column: io.plain_value(value) for column, value in zip(group_by, group_key)}
        row["n_samples"] = meta_k1.get("n_samples_aggregated")
        if include_coverage:
            row.update(_coverage(meta_k1))
        for k, root in sorted(aggregate_roots.items()):
            cm, _ = io.load_confusion_matrix(root / group_name)
            metrics = metric_fn(cm, meta_k1)
            row.update({f"{name}{suffix_fn(k)}": value for name, value in metrics.items()})
        rows.append(row)
    return rows


def run_f_measure_step(
    manifest: pd.DataFrame,
    output_dir: t.Union[str, Path],
    group_by: t.Sequence[str] = (),
) -> None:
    """
    Compute standard F-measure metrics for one report worker.

    An empty *group_by* means per-sample metrics: reads ``cm_raw_k{n}/<sample_id>/`` and writes
    ``f_measure_per_sample.csv``. A non-empty *group_by* means grouped metrics: reads
    ``cm_aggregate_k{n}/<group_by_slug>/<group_slug>/`` and writes ``f_measure_by_<group_by_slug>.csv``.

    Metric columns are suffixed with ``_k{n}``.

    :param manifest: Validated manifest DataFrame.
    :param output_dir: Benchmarking workspace directory.
    :param group_by: Ordered manifest columns defining a group. Empty means per-sample.

    :raises FileNotFoundError: If the required matrices are absent.
    """
    group_by = io.validate_group_by(manifest, group_by, allow_empty=True)
    output_dir_path = Path(output_dir).resolve()
    logger.info("Starting F-measure report (%s).", f"by {list(group_by)}" if group_by else "per sample")
    k_raw_dirs = io.discover_k_dirs(output_dir_path, "cm_raw_k")
    if not k_raw_dirs or 1 not in k_raw_dirs:
        raise FileNotFoundError(f"cm_raw_k1 not found in {output_dir_path}. Run the confusion-matrix step first.")

    def metric_fn(cm: scipy.sparse.csr_matrix, _meta: dict[str, t.Any]) -> dict[str, t.Any]:
        return compute_f_measure_from_cm(cm)

    def suffix_fn(k: int) -> str:
        return f"_k{k}"

    if not group_by:
        per_sample_rows = _sample_metric_rows(
            manifest=manifest,
            k_cm_dirs=k_raw_dirs,
            metric_fn=metric_fn,
            suffix_fn=suffix_fn,
            include_coverage=True,
        )
        per_sample_path = output_dir_path / "f_measure_per_sample.csv"
        pd.DataFrame(per_sample_rows).to_csv(per_sample_path, index=False)
        logger.info("Wrote %s (%d rows)", per_sample_path, len(per_sample_rows))
        return

    group_by_name = io.group_by_slug(group_by)
    aggregate_roots = _aggregate_roots(output_dir_path, group_by_name, sorted(k_raw_dirs))
    if not aggregate_roots[1].exists():
        raise FileNotFoundError(
            f"Aggregated matrices not found for group_by={list(group_by)}: {aggregate_roots[1]}. "
            "Run the aggregate step first."
        )

    per_group_rows = _group_metric_rows(
        manifest=manifest,
        group_by=group_by,
        aggregate_roots=aggregate_roots,
        metric_fn=metric_fn,
        suffix_fn=suffix_fn,
        include_coverage=True,
    )
    per_group_path = output_dir_path / f"f_measure_by_{group_by_name}.csv"
    pd.DataFrame(per_group_rows).to_csv(per_group_path, index=False)
    logger.info("Wrote %s (%d rows)", per_group_path, len(per_group_rows))


def run_hierarchical_f_measure_step(
    manifest: pd.DataFrame,
    output_dir: t.Union[str, Path],
    ontology_resource_path: t.Union[str, Path],
    group_by: t.Sequence[str] = (),
) -> None:
    """
    Compute hierarchical F-measure metrics for one report worker.

    An empty *group_by* means per-sample metrics: reads ``cm_raw_k1/`` and writes
    ``hierarchical_f_measure_per_sample.csv``. A non-empty *group_by* means grouped metrics: reads
    ``cm_aggregate_k1/<group_by_slug>/<group_slug>/`` and writes
    ``hierarchical_f_measure_by_<group_by_slug>.csv``. Always uses top-1 predictions.

    :param manifest: Validated manifest DataFrame.
    :param output_dir: Benchmarking workspace directory.
    :param ontology_resource_path: Shared ontology resource used to build the matrices.
    :param group_by: Ordered manifest columns defining a group. Empty means per-sample.

    :raises FileNotFoundError: If required directories or the ontology resource are absent.
    """
    group_by = io.validate_group_by(manifest, group_by, allow_empty=True)
    output_dir_path = Path(output_dir).resolve()
    logger.info("Starting hierarchical F-measure report (%s).", f"by {list(group_by)}" if group_by else "per sample")
    cm_raw_k1 = io.cm_raw_k_dir(output_dir_path, 1)
    if not cm_raw_k1.exists():
        raise FileNotFoundError(
            f"Required benchmark directory not found: {cm_raw_k1}. Run the confusion-matrix step first."
        )

    ontology_cache = io.load_ontology_cache_from_resource(Path(ontology_resource_path).resolve())

    def metric_fn(cm: scipy.sparse.csr_matrix, meta: dict[str, t.Any]) -> dict[str, t.Any]:
        return compute_hierarchical_f_measure_from_cm(cm, meta["label_order"], ontology_cache)

    if not group_by:
        per_sample_rows = _sample_metric_rows(
            manifest=manifest,
            k_cm_dirs={1: cm_raw_k1},
            metric_fn=metric_fn,
            suffix_fn=lambda _k: "",
            include_coverage=False,
        )
        per_sample_path = output_dir_path / "hierarchical_f_measure_per_sample.csv"
        pd.DataFrame(per_sample_rows).to_csv(per_sample_path, index=False)
        logger.info("Wrote %s (%d rows)", per_sample_path, len(per_sample_rows))
        return

    group_by_name = io.group_by_slug(group_by)
    aggregate_k1_root = io.cm_aggregate_k_dir(output_dir_path, 1) / group_by_name
    if not aggregate_k1_root.exists():
        raise FileNotFoundError(
            f"Required benchmark directory not found: {aggregate_k1_root}. Run the aggregate step first."
        )

    per_group_rows = _group_metric_rows(
        manifest=manifest,
        group_by=group_by,
        aggregate_roots={1: aggregate_k1_root},
        metric_fn=metric_fn,
        suffix_fn=lambda _k: "",
        include_coverage=False,
    )
    per_group_path = output_dir_path / f"hierarchical_f_measure_by_{group_by_name}.csv"
    pd.DataFrame(per_group_rows).to_csv(per_group_path, index=False)
    logger.info("Wrote %s (%d rows)", per_group_path, len(per_group_rows))
