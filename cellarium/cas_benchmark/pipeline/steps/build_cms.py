"""
Confusion-matrix building step.

The manifest is the source of truth for samples. This module owns the application logic that turns one manifest
row into per-k confusion-matrix artifacts under ``cm_raw_k{n}/``.
"""

import os
import typing as t
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from cellarium.cas.logging import logger
from tqdm import tqdm

from cellarium.cas_benchmark import io
from cellarium.cas_benchmark.metrics.confusion_matrix import UNASSIGNED_LABEL, build_confusion_matrix
from cellarium.cas_benchmark.metrics.top_k import (
    build_f_measure_predictions,
    effective_inferred_labels,
)

__all__ = ["run_confusion_matrix_step"]


# ponytail: fixed factor; inputs are <=101 MB and workers idle on GCS latency. Measure RSS if samples grow.
_IO_OVERSUBSCRIPTION = 8


def run_confusion_matrix_step(
    manifest: pd.DataFrame,
    output_dir: t.Union[str, Path],
    ontology_resource_path: t.Union[str, Path],
    gt_label: str,
    inferred_label: str,
    f_measure_top_k: int = 1,
    max_workers: int | None = None,
) -> None:
    """
    Build per-sample confusion matrices and write them to ``<output_dir>/cm_raw_k{n}/``.

    One directory is created for each k in 1..f_measure_top_k. ``cm_raw_k1/`` contains top-1 predictions and is the
    source of truth for hierarchical F-measure. Every matrix is aligned to the shared ontology resource's label
    universe.

    :param manifest: Validated manifest DataFrame.
    :param output_dir: Benchmarking workspace directory (created if absent).
    :param ontology_resource_path: Shared ``ontology_resource.json`` snapshot for the whole run.
    :param gt_label: Column name in the original ``.h5ad`` ``obs`` that contains ground-truth labels.
    :param inferred_label: Column name in ``inferred_labels.csv`` that contains top-ranked predicted labels.
    :param f_measure_top_k: Maximum k to evaluate. Metrics are computed for every k from 1 to this value.
    :param max_workers: Number of worker processes. ``None`` uses one per available CPU core, capped at the number
        of manifest samples.

    :raises ValueError: If *f_measure_top_k* or *max_workers* is invalid, or sample data is inconsistent.
    :raises FileNotFoundError: If the ontology resource or a manifest input is missing.
    """
    if f_measure_top_k < 1:
        raise ValueError("f_measure_top_k must be at least 1.")

    output_dir_path = Path(output_dir).resolve()
    ontology_cache = io.load_ontology_cache_from_resource(Path(ontology_resource_path).resolve())
    label_order = [*ontology_cache.cl_names, UNASSIGNED_LABEL]

    k_cm_dirs: dict[int, Path] = {}
    for k in range(1, f_measure_top_k + 1):
        directory = io.cm_raw_k_dir(output_dir_path, k)
        directory.mkdir(parents=True, exist_ok=True)
        k_cm_dirs[k] = directory

    records = manifest.to_dict("records")
    worker_count = _resolve_worker_count(max_workers=max_workers, n_samples=len(records))
    manifest_columns = tuple(manifest.columns)
    logger.info(
        "Building confusion matrices: %d samples, top-k=%d, %d workers.",
        len(records),
        f_measure_top_k,
        worker_count,
    )

    if worker_count <= 1:
        for record in tqdm(records, desc="Building confusion matrices", unit="sample", disable=None):
            _process_manifest_record(
                record=record,
                manifest_columns=manifest_columns,
                k_cm_dirs=k_cm_dirs,
                label_order=label_order,
                gt_label=gt_label,
                inferred_label=inferred_label,
            )
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _process_manifest_record,
                    record=record,
                    manifest_columns=manifest_columns,
                    k_cm_dirs=k_cm_dirs,
                    label_order=label_order,
                    gt_label=gt_label,
                    inferred_label=inferred_label,
                )
                for record in records
            ]
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Building confusion matrices",
                unit="sample",
                disable=None,
            ):
                future.result()

    logger.info(
        "Confusion matrices ready for %d samples (top-k=%d) in %s", len(records), f_measure_top_k, output_dir_path
    )


def _resolve_worker_count(*, max_workers: int | None, n_samples: int) -> int:
    """
    Resolve the number of worker processes for one build invocation.

    ``None`` selects ``_IO_OVERSUBSCRIPTION`` worker processes per available CPU core, capped at the number of
    samples. Each sample reads two small files over a network filesystem, so workers mostly wait on I/O.

    :param max_workers: Explicit worker count, or ``None`` for the automatic default.
    :param n_samples: Number of manifest records to process.

    :raises ValueError: If *max_workers* is less than 1.

    :returns: Worker count; ``0`` when there is no work.
    """
    if max_workers is not None and max_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if n_samples == 0:
        return 0
    requested = max_workers if max_workers is not None else (os.cpu_count() or 1) * _IO_OVERSUBSCRIPTION
    return min(requested, n_samples)


def _process_manifest_record(
    *,
    record: dict[str, t.Any],
    manifest_columns: t.Iterable[str],
    k_cm_dirs: dict[int, Path],
    label_order: list[str],
    gt_label: str,
    inferred_label: str,
) -> None:
    """
    Load one manifest sample, derive its metadata, and write its per-k confusion matrices.

    Samples whose metadata file already exists for every k are skipped. The metadata file is written after the matrix,
    so its presence marks a finished artifact. Delete ``cm_raw_k{n}/<sample>/`` to force a rebuild.

    :param record: One manifest row as a plain dictionary.
    :param manifest_columns: Manifest columns to copy into matrix metadata.
    :param k_cm_dirs: Mapping of each k to its ``cm_raw_k{k}`` output directory.
    :param label_order: Full Cell Ontology ``cl_names`` universe the matrix is aligned to.
    :param gt_label: Manifest column containing ground-truth labels.
    :param inferred_label: Manifest column containing top-ranked predicted labels.
    """
    annotate_dir = Path(record["annotate_dir"])
    sample_id = str(record["sample_id"])
    if all((cm_dir / io.safe_dirname(sample_id) / io.CM_META_FILENAME).exists() for cm_dir in k_cm_dirs.values()):
        return

    y_true, y_pred, labels_df, missing = io.load_sample_data(
        annotate_dir=annotate_dir,
        test_file_path=Path(record["test_file_path"]),
        gt_label=gt_label,
        inferred_label=inferred_label,
    )
    meta_base = _sample_meta_base(
        record=record,
        manifest_columns=manifest_columns,
        annotate_dir=annotate_dir,
        gt_label=gt_label,
        inferred_label=inferred_label,
        label_order=label_order,
        n_cells_total=len(y_true),
        n_cells_missing=len(missing),
    )
    _build_sample_matrices(
        k_cm_dirs=k_cm_dirs,
        y_true=y_true,
        y_pred=y_pred,
        labels_df=labels_df,
        label_order=label_order,
        meta_base=meta_base,
        inferred_label=inferred_label,
        missing=missing,
    )


def _sample_meta_base(
    *,
    record: dict[str, t.Any],
    manifest_columns: t.Iterable[str],
    annotate_dir: Path,
    gt_label: str,
    inferred_label: str,
    label_order: list[str],
    n_cells_total: int,
    n_cells_missing: int,
) -> dict[str, t.Any]:
    """
    Build metadata shared by every k matrix for one sample.

    Manifest columns not already represented by a standard metadata field are copied verbatim, so optional grouping
    columns survive into the artifacts.

    :param record: One manifest row as a plain dictionary.
    :param manifest_columns: Manifest columns to copy into metadata.
    :param annotate_dir: Sample annotation directory.
    :param gt_label: Manifest column containing ground-truth labels.
    :param inferred_label: Manifest column containing top-ranked predicted labels.
    :param label_order: Full Cell Ontology ``cl_names`` universe the matrix is aligned to.
    :param n_cells_total: Number of cells in the sample, including cells without predictions.
    :param n_cells_missing: Number of cells without predictions.

    :returns: Metadata dictionary shared by all k matrices for the sample.
    """
    meta_base: dict[str, t.Any] = {
        "sample_id": str(record["sample_id"]),
        "model_name": record["model_name"],
        "test_sample": record["test_file_path"],
        "annotate_dir": str(annotate_dir),
        "gt_label": gt_label,
        "inferred_label": inferred_label,
        "label_order": label_order,
        "n_cells_total": n_cells_total,
        "n_cells_missing": n_cells_missing,
    }
    for column in manifest_columns:
        if column not in meta_base:
            meta_base[column] = io.plain_value(record[column])
    return meta_base


def _build_sample_matrices(
    *,
    k_cm_dirs: dict[int, Path],
    y_true: list[str],
    y_pred: list[str],
    labels_df: pd.DataFrame,
    label_order: list[str],
    meta_base: dict[str, t.Any],
    inferred_label: str,
    missing: pd.DataFrame,
) -> None:
    """
    Build and save one confusion matrix per k value for a single manifest sample.

    When *missing* is non-empty it is written as ``missing_predictions.csv`` beside the ``k=1`` matrix.

    :param k_cm_dirs: Mapping of each k to its ``cm_raw_k{k}`` output directory.
    :param y_true: Ground-truth labels for each cell.
    :param y_pred: Top-1 predicted labels for each cell.
    :param labels_df: Ranked predicted-label columns, one row per cell.
    :param label_order: Full Cell Ontology ``cl_names`` universe the matrix is aligned to.
    :param meta_base: Metadata fields shared by all k matrices built from this sample.
    :param inferred_label: Top-ranked predicted-label column name ending in ``_1``.
    :param missing: DataFrame of cells without predictions (``cell_id``/``gt_label``).
    """
    sample_id = str(meta_base["sample_id"])
    for k, cm_dir in k_cm_dirs.items():
        effective_cols = effective_inferred_labels(inferred_label, k, labels_df)
        f_measure_y_pred = build_f_measure_predictions(y_true, y_pred, labels_df, effective_cols)
        cm = build_confusion_matrix(y_true, f_measure_y_pred, label_order)
        meta: dict[str, t.Any] = {
            **meta_base,
            "matrix_shape": list(cm.shape),
            "f_measure_top_k": k,
            "f_measure_inferred_labels": effective_cols,
        }
        sample_cm_dir = cm_dir / io.safe_dirname(sample_id)
        io.save_confusion_matrix(cm, meta, sample_cm_dir)
        if k == 1 and not missing.empty:
            missing.to_csv(sample_cm_dir / io.MISSING_PREDICTIONS_FILENAME, index=False)
            logger.warning(
                "%d of %d cells have no prediction and were scored as %s -> %s",
                len(missing),
                meta_base["n_cells_total"],
                UNASSIGNED_LABEL,
                sample_cm_dir / io.MISSING_PREDICTIONS_FILENAME,
            )
