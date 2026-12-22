"""
Click command definitions for ``cellarium-cas-benchmark``.

Benchmark implementations live in the :mod:`cellarium.cas_benchmark.pipeline` package, which imports heavy
dependencies at file level. This module stays lightweight so ``--help`` stays fast.

Pipeline
--------
1. ``cellarium-cas-benchmark confusion-matrix``  -- build per-sample CMs -> ``cm_raw_k{n}/``
2. ``cellarium-cas-benchmark aggregate``          -- aggregate by selected columns -> ``cm_aggregate_k{n}/...``
3. ``cellarium-cas-benchmark f-measure``          -- F-measure CSVs
4. ``cellarium-cas-benchmark hierarchical``       -- hierarchical F-measure CSVs
5. ``cellarium-cas-benchmark all``                -- convenience: runs all four steps
"""

from pathlib import Path

import click

_manifest_option = click.option(
    "--manifest",
    required=True,
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    help=(
        "CSV manifest. Required columns: annotate_dir, test_file_path, model_name. "
        "Optional: sample_id, dataset_id, donor_id, assay, suspension_type, tissue."
    ),
)

_output_dir_option = click.option(
    "--output-dir",
    required=True,
    type=click.Path(file_okay=False, resolve_path=True),
    help="Benchmarking workspace directory. All artifacts are written here.",
)

_gt_label_option = click.option(
    "--gt-label",
    required=True,
    help=(
        "Column name in the ground-truth .h5ad obs that contains cell type labels (e.g. 'cell_type_ontology_term_id')."
    ),
)

_inferred_label_option = click.option(
    "--inferred-label",
    required=True,
    help=(
        "Column name in inferred_labels.csv that contains the predicted cell type labels (e.g. 'cas_cell_type_name_1')."
    ),
)

_f_measure_top_k_option = click.option(
    "--f-measure-top-k",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help=(
        "Number of ranked inferred-label columns to consider for flat F-measure. Columns are derived from "
        "--inferred-label by replacing its trailing rank; hierarchical F-measure remains top-1."
    ),
)

_max_workers_option = click.option(
    "--max-workers",
    type=click.IntRange(min=1),
    default=None,
    help="Worker process count. Defaults to one per CPU core.",
)

_ontology_resource_option = click.option(
    "--ontology-resource",
    required=True,
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    help="Shared ontology_resource.json snapshot used to build every confusion matrix in this run.",
)

_aggregate_group_by_option = click.option(
    "--group-by",
    multiple=True,
    default=("model_name",),
    show_default=True,
    help=(
        "Manifest column used for grouped metrics. Repeat to group by several columns, e.g. "
        "--group-by model_name --group-by dataset_id. Aggregate requires at least one column."
    ),
)

_report_group_by_option = click.option(
    "--group-by",
    multiple=True,
    default=(),
    help=(
        "Manifest column used for grouped metrics. Repeat to group by several columns. "
        "Omit to compute per-sample metrics only."
    ),
)

_group_by_list_option = click.option(
    "--group-by-list",
    multiple=True,
    default=("model_name",),
    show_default=True,
    help=(
        "Grouping criterion as comma-separated manifest columns. Repeat for several groupings, e.g. "
        "--group-by-list model_name --group-by-list model_name,tissue."
    ),
)


@click.group("benchmark")
def benchmark_group() -> None:
    """Compute benchmarking metrics against annotate outputs listed in a CSV manifest."""


@benchmark_group.command("confusion-matrix")
@_manifest_option
@_output_dir_option
@_gt_label_option
@_inferred_label_option
@_ontology_resource_option
@_f_measure_top_k_option
@_max_workers_option
def confusion_matrix_command(
    manifest: str,
    output_dir: str,
    gt_label: str,
    inferred_label: str,
    ontology_resource: str,
    f_measure_top_k: int,
    max_workers: int | None,
) -> None:
    """Build per-sample confusion matrices and save them to <output-dir>/cm_raw_k{n}/.

    Reads ground-truth labels from the manifest's test_file_path and predicted labels from each sample's
    inferred_labels.csv. Matrices are aligned to the shared ontology resource's cl_names universe.
    """
    from cellarium.cas_benchmark import io
    from cellarium.cas_benchmark.io import load_manifest
    from cellarium.cas_benchmark.pipeline import run_confusion_matrix_step

    try:
        run_confusion_matrix_step(
            manifest=load_manifest(manifest),
            output_dir=output_dir,
            ontology_resource_path=ontology_resource,
            gt_label=gt_label,
            inferred_label=inferred_label,
            f_measure_top_k=f_measure_top_k,
            max_workers=max_workers,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.UsageError(str(exc)) from exc

    for k in range(1, f_measure_top_k + 1):
        click.echo(f"Saved confusion matrices (k={k}) -> {io.cm_raw_k_dir(Path(output_dir).resolve(), k)}")


@benchmark_group.command("aggregate")
@_manifest_option
@_output_dir_option
@_aggregate_group_by_option
def aggregate_command(manifest: str, output_dir: str, group_by: tuple[str, ...]) -> None:
    """Aggregate per-sample confusion matrices by selected manifest columns.

    Writes one aggregated matrix per group into <output-dir>/cm_aggregate_k{n}/<group_by>/<group>/.
    """
    from cellarium.cas_benchmark import io
    from cellarium.cas_benchmark.io import load_manifest
    from cellarium.cas_benchmark.pipeline import run_aggregate_step

    try:
        run_aggregate_step(
            manifest=load_manifest(manifest),
            output_dir=output_dir,
            group_by=group_by,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.UsageError(str(exc)) from exc

    output_path = Path(output_dir).resolve()
    for k in io.discover_k_dirs(output_path, "cm_raw_k"):
        target = io.cm_aggregate_k_dir(output_path, k) / io.group_by_slug(group_by)
        click.echo(f"Aggregated groups by {list(group_by)} (k={k}) -> {target}")


@benchmark_group.command("f-measure")
@_manifest_option
@_output_dir_option
@_report_group_by_option
def f_measure_command(manifest: str, output_dir: str, group_by: tuple[str, ...]) -> None:
    """Compute standard F-measure metrics for one report worker.

    Omit ``--group-by`` to write ``f_measure_per_sample.csv``.
    Provide ``--group-by`` to write ``f_measure_by_<group_by>.csv``.
    """
    from cellarium.cas_benchmark import io
    from cellarium.cas_benchmark.io import load_manifest
    from cellarium.cas_benchmark.pipeline import run_f_measure_step

    try:
        run_f_measure_step(
            manifest=load_manifest(manifest),
            output_dir=output_dir,
            group_by=group_by,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.UsageError(str(exc)) from exc

    output_path = Path(output_dir).resolve()
    if group_by:
        path = output_path / f"f_measure_by_{io.group_by_slug(group_by)}.csv"
    else:
        path = output_path / "f_measure_per_sample.csv"
    click.echo(f"Wrote F-measure -> {path}")


@benchmark_group.command("hierarchical")
@_manifest_option
@_output_dir_option
@_ontology_resource_option
@_report_group_by_option
def hierarchical_command(
    manifest: str,
    output_dir: str,
    ontology_resource: str,
    group_by: tuple[str, ...],
) -> None:
    """Compute hierarchical F-measure metrics for one report worker.

    Implements the Kiritchenko et al. approach. Omit ``--group-by`` to write
    ``hierarchical_f_measure_per_sample.csv``. Provide ``--group-by`` to write
    ``hierarchical_f_measure_by_<group_by>.csv``.
    """
    from cellarium.cas_benchmark import io
    from cellarium.cas_benchmark.io import load_manifest
    from cellarium.cas_benchmark.pipeline import run_hierarchical_f_measure_step

    try:
        run_hierarchical_f_measure_step(
            manifest=load_manifest(manifest),
            output_dir=output_dir,
            ontology_resource_path=ontology_resource,
            group_by=group_by,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.UsageError(str(exc)) from exc

    output_path = Path(output_dir).resolve()
    if group_by:
        path = output_path / f"hierarchical_f_measure_by_{io.group_by_slug(group_by)}.csv"
    else:
        path = output_path / "hierarchical_f_measure_per_sample.csv"
    click.echo(f"Wrote hierarchical F-measure -> {path}")


def _bootstrap_options(command):
    command = click.option("--bootstrap-group-by", default="model_name,dataset_id,donor_id", show_default=True)(command)
    command = click.option("--bootstrap-resample-by", default="dataset_id,donor_id", show_default=True)(command)
    command = click.option("--bootstrap-n-resamples", default=10_000, type=click.IntRange(min=2))(command)
    command = click.option("--bootstrap-confidence-level", default=0.95, type=float)(command)
    return click.option("--bootstrap-seed", default=42, type=click.IntRange(min=0))(command)


def _columns(spec: str, /) -> tuple[str, ...]:
    return tuple(column.strip() for column in spec.split(","))


@benchmark_group.command("bootstrap")
@_output_dir_option
@_ontology_resource_option
@_bootstrap_options
def bootstrap_command(
    output_dir,
    ontology_resource,
    bootstrap_group_by,
    bootstrap_resample_by,
    bootstrap_n_resamples,
    bootstrap_confidence_level,
    bootstrap_seed,
):
    """Bootstrap existing, unpacked group matrices without rebuilding predictions."""
    from cellarium.cas_benchmark.pipeline import run_bootstrap_step

    try:
        run_bootstrap_step(
            output_dir=output_dir,
            ontology_resource_path=ontology_resource,
            group_by=_columns(bootstrap_group_by),
            resample_by=_columns(bootstrap_resample_by),
            n_resamples=bootstrap_n_resamples,
            confidence_level=bootstrap_confidence_level,
            seed=bootstrap_seed,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.UsageError(str(exc)) from exc


@benchmark_group.command("all")
@_manifest_option
@_output_dir_option
@_gt_label_option
@_inferred_label_option
@_ontology_resource_option
@_group_by_list_option
@_f_measure_top_k_option
@_max_workers_option
@click.option("--bootstrap", is_flag=True, help="Bootstrap a grouping included in --group-by-list.")
@_bootstrap_options
def all_command(
    manifest: str,
    output_dir: str,
    gt_label: str,
    inferred_label: str,
    ontology_resource: str,
    group_by_list: tuple[str, ...],
    f_measure_top_k: int,
    max_workers: int | None,
    bootstrap: bool,
    bootstrap_group_by: str,
    bootstrap_resample_by: str,
    bootstrap_n_resamples: int,
    bootstrap_confidence_level: float,
    bootstrap_seed: int,
) -> None:
    """Run the full benchmark pipeline in one command.

    Equivalent to confusion-matrix -> aggregate -> f-measure -> hierarchical in sequence.
    """
    from cellarium.cas_benchmark import io
    from cellarium.cas_benchmark.pipeline import run_all_steps

    groupings = [_columns(spec) for spec in group_by_list]

    try:
        run_all_steps(
            manifest_path=manifest,
            output_dir=output_dir,
            ontology_resource_path=ontology_resource,
            gt_label=gt_label,
            inferred_label=inferred_label,
            group_by_list=groupings,
            f_measure_top_k=f_measure_top_k,
            max_workers=max_workers,
            bootstrap_group_by=_columns(bootstrap_group_by) if bootstrap else None,
            bootstrap_resample_by=_columns(bootstrap_resample_by),
            bootstrap_n_resamples=bootstrap_n_resamples,
            bootstrap_confidence_level=bootstrap_confidence_level,
            bootstrap_seed=bootstrap_seed,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise click.UsageError(str(exc)) from exc

    output_path = Path(output_dir).resolve()
    for k in range(1, f_measure_top_k + 1):
        click.echo(f"Confusion matrices (k={k}) -> {io.cm_raw_k_dir(output_path, k)}")
    click.echo(f"F-measure per sample -> {output_path / 'f_measure_per_sample.csv'}")
    click.echo(f"Hierarchical per sample -> {output_path / 'hierarchical_f_measure_per_sample.csv'}")
    for group_by in groupings:
        name = io.group_by_slug(group_by)
        for k in range(1, f_measure_top_k + 1):
            click.echo(f"Aggregated groups [{name}] (k={k}) -> {io.cm_aggregate_k_dir(output_path, k) / name}")
        click.echo(f"F-measure per group [{name}] -> {output_path / f'f_measure_by_{name}.csv'}")
        click.echo(f"Hierarchical per group [{name}] -> {output_path / f'hierarchical_f_measure_by_{name}.csv'}")
