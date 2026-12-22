"""
Manager for the manifest-driven benchmark pipeline.

``run_all_steps`` is the local convenience composition root. ``run_build_cms``, ``run_aggregate``, and
``run_report_metrics`` are single-worker entry points. ``run_report_metrics`` writes all metric types for
per-sample rows when the grouping spec is empty, or for groups otherwise.
"""

import tarfile
import typing as t
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns
from tempfile import TemporaryDirectory

from cellarium.cas.logging import logger

from cellarium.cas_benchmark import io
from cellarium.cas_benchmark.pipeline.steps.aggregate_cms import run_aggregate_step
from cellarium.cas_benchmark.pipeline.steps.bootstrap import DEFAULT_UNIT, run_bootstrap_step, validate_bootstrap
from cellarium.cas_benchmark.pipeline.steps.build_cms import run_confusion_matrix_step
from cellarium.cas_benchmark.pipeline.steps.report_metrics import (
    run_f_measure_step,
    run_hierarchical_f_measure_step,
)

CONFUSION_MATRICES_ARCHIVE = "confusion_matrices.tar"

__all__ = ["run_all_steps", "run_build_cms", "run_aggregate", "run_report_metrics"]


def run_build_cms(
    manifest_path: t.Union[str, Path],
    output_dir: t.Union[str, Path],
    ontology_resource_path: t.Union[str, Path],
    gt_label: str,
    inferred_label: str,
    f_measure_top_k: int = 1,
    max_workers: int | None = None,
) -> None:
    """
    Run one confusion-matrix build worker.

    Loads the manifest and writes per-sample matrices under ``cm_raw_k{n}/<sample_id>/``. Samples are processed in
    parallel by default, with one process per available CPU core capped at the number of samples.

    :param manifest_path: Path to the manifest CSV.
    :param output_dir: Benchmarking workspace directory.
    :param ontology_resource_path: Shared ``ontology_resource.json`` snapshot.
    :param gt_label: Ground-truth obs column name in the original ``.h5ad``.
    :param inferred_label: Predicted-label column name in ``inferred_labels.csv``.
    :param f_measure_top_k: Maximum k to build.
    :param max_workers: Worker process count. ``None`` oversubscribes CPU cores for I/O-bound builds.

    :raises FileNotFoundError: If the ontology resource or a manifest input is missing.
    :raises ValueError: If *f_measure_top_k*, *max_workers*, or sample data is invalid.
    """
    manifest = io.load_manifest(manifest_path)
    run_confusion_matrix_step(
        manifest=manifest,
        output_dir=output_dir,
        ontology_resource_path=ontology_resource_path,
        gt_label=gt_label,
        inferred_label=inferred_label,
        f_measure_top_k=f_measure_top_k,
        max_workers=max_workers,
    )


def run_aggregate(
    manifest_path: t.Union[str, Path],
    output_dir: t.Union[str, Path],
    group_by: t.Sequence[str],
) -> None:
    """
    Run one aggregation worker for a single grouping criterion.

    The worker loads the manifest, computes every group for *group_by*, and writes
    ``cm_aggregate_k{n}/<group_by_slug>/<group_slug>/``.

    :param manifest_path: Path to the manifest CSV.
    :param output_dir: Benchmarking workspace directory.
    :param group_by: Ordered manifest columns defining the grouping criterion.

    :raises FileNotFoundError: If raw matrices are absent.
    :raises ValueError: If *group_by* is empty or invalid.
    """
    manifest = io.load_manifest(manifest_path)
    run_aggregate_step(manifest=manifest, output_dir=output_dir, group_by=group_by)


def run_report_metrics(
    manifest_path: t.Union[str, Path],
    output_dir: t.Union[str, Path],
    ontology_resource_path: t.Union[str, Path],
    group_by: t.Sequence[str] = (),
) -> None:
    """
    Run one report worker for all metric types.

    An empty *group_by* computes per-sample metrics. A non-empty *group_by* computes grouped metrics.
    Flat and hierarchical F-measure are always written.

    :param manifest_path: Path to the manifest CSV.
    :param output_dir: Benchmarking workspace directory.
    :param ontology_resource_path: Shared ontology resource. Required for hierarchical metrics.
    :param group_by: Grouping columns. Empty means per-sample.

    :raises FileNotFoundError: If the required matrices or ontology resource are absent.
    :raises ValueError: If *group_by* is invalid.
    """
    manifest = io.load_manifest(manifest_path)
    run_f_measure_step(
        manifest=manifest,
        output_dir=output_dir,
        group_by=group_by,
    )
    run_hierarchical_f_measure_step(
        manifest=manifest,
        output_dir=output_dir,
        ontology_resource_path=ontology_resource_path,
        group_by=group_by,
    )


def run_all_steps(
    manifest_path: t.Union[str, Path],
    output_dir: t.Union[str, Path],
    ontology_resource_path: t.Union[str, Path],
    gt_label: str,
    inferred_label: str,
    group_by_list: t.Sequence[t.Sequence[str]] = (("model_name",),),
    f_measure_top_k: int = 1,
    max_workers: int | None = None,
    *,
    bootstrap_group_by: t.Sequence[str] | None = None,
    bootstrap_resample_by: t.Sequence[str] = DEFAULT_UNIT,
    bootstrap_n_resamples: int = 10_000,
    bootstrap_confidence_level: float = 0.95,
    bootstrap_seed: int = 42,
) -> None:
    """
    Run the full benchmark pipeline: confusion-matrix -> (aggregate -> F-measure -> hierarchical) per grouping.

    Build and per-sample reports run once. Aggregation and grouped reports run once per entry of *group_by_list*.
    Every run builds from scratch in a local temporary directory. Copy artifacts to *output_dir* only after
    all steps succeed. Publication is not atomic; use a fresh output directory to avoid mixing runs.

    :param manifest_path: Path to the manifest CSV.
    :param output_dir: Destination directory for completed benchmark artifacts.
    :param ontology_resource_path: Shared ``ontology_resource.json`` snapshot.
    :param gt_label: Ground-truth obs column name in the original ``.h5ad``.
    :param inferred_label: Predicted-label column name in ``inferred_labels.csv``.
    :param group_by_list: Grouping criteria; each is an ordered tuple of manifest columns defining a group.
    :param f_measure_top_k: Maximum k for flat F-measure.
    :param max_workers: Worker process count for the confusion-matrix build. ``None`` oversubscribes CPU cores for
        I/O-bound builds.
    :param bootstrap_group_by: Existing aggregation to bootstrap, or None to disable.
    :param bootstrap_resample_by: Columns identifying independent units.
    :param bootstrap_n_resamples: Shared draw count per reporting stratum.
    :param bootstrap_confidence_level: Coverage for percentile and simultaneous intervals.
    :param bootstrap_seed: Random seed for shared draws.

    :raises FileNotFoundError: If prerequisite artifacts or the ontology resource are missing.
    :raises ValueError: If the manifest or grouping columns are invalid.
    :raises OSError: If staging or publishing artifacts fails.
    """
    manifest = io.load_manifest(manifest_path)
    group_by_list = [io.validate_group_by(manifest, group_by) for group_by in group_by_list]
    if bootstrap_group_by is not None:
        options = dict(
            group_by=tuple(bootstrap_group_by),
            resample_by=tuple(bootstrap_resample_by),
            n_resamples=bootstrap_n_resamples,
            confidence_level=bootstrap_confidence_level,
            seed=bootstrap_seed,
        )
        validate_bootstrap(**options)
        if tuple(bootstrap_group_by) not in group_by_list:
            raise ValueError("Include the bootstrap grouping in group_by_list")

    with TemporaryDirectory(prefix="cas-benchmark-") as temp_dir:
        workspace = Path(temp_dir)
        run_confusion_matrix_step(
            manifest=manifest,
            output_dir=workspace,
            ontology_resource_path=ontology_resource_path,
            gt_label=gt_label,
            inferred_label=inferred_label,
            f_measure_top_k=f_measure_top_k,
            max_workers=max_workers,
        )
        run_f_measure_step(manifest=manifest, output_dir=workspace, group_by=())
        run_hierarchical_f_measure_step(
            manifest=manifest,
            output_dir=workspace,
            ontology_resource_path=ontology_resource_path,
            group_by=(),
        )
        for group_by in group_by_list:
            run_aggregate_step(manifest=manifest, output_dir=workspace, group_by=group_by)
            run_f_measure_step(manifest=manifest, output_dir=workspace, group_by=group_by)
            run_hierarchical_f_measure_step(
                manifest=manifest,
                output_dir=workspace,
                ontology_resource_path=ontology_resource_path,
                group_by=group_by,
            )
        if bootstrap_group_by is not None:
            run_bootstrap_step(output_dir=workspace, ontology_resource_path=ontology_resource_path, **options)

        destination = Path(output_dir).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        logger.info("Publishing benchmark artifacts to %s", destination)
        # Matrices go out as one sequentially written tar; GCS FUSE chokes on thousands of small objects.
        matrix_dirs = ("cm_raw_k*", "cm_aggregate_k*")
        copytree(
            src=workspace,
            dst=destination,
            dirs_exist_ok=True,
            copy_function=copyfile,
            ignore=ignore_patterns(*matrix_dirs),
        )
        with (destination / CONFUSION_MATRICES_ARCHIVE).open("wb") as stream:
            with tarfile.open(fileobj=stream, mode="w|") as archive:
                for matrix_dir in sorted(p for pattern in matrix_dirs for p in workspace.glob(pattern)):
                    archive.add(matrix_dir, arcname=matrix_dir.name)
        logger.info("Published benchmark artifacts to %s", destination)
