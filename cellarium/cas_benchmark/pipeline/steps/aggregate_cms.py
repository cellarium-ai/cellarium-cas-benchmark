"""
Confusion-matrix aggregation step.

Groups manifest samples by selected columns, sums their confusion matrices, and writes grouped artifacts. Matrix
compatibility and grouping remain fully explicit.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import scipy.sparse
from cellarium.cas.logging import logger

from cellarium.cas_benchmark import io
from cellarium.cas_benchmark.metrics.confusion_matrix import aggregate_confusion_matrices

__all__ = ["run_aggregate_step"]


def run_aggregate_step(
    manifest: pd.DataFrame,
    output_dir: str | Path,
    group_by: Sequence[str] = ("model_name",),
) -> None:
    """
    Aggregate per-sample confusion matrices by selected manifest columns.

    Groups manifest rows by *group_by*, sums each group's matrices, and writes one aggregated matrix per group per
    k under ``cm_aggregate_k{n}/<group_by_slug>/<group_slug>/``.

    :param manifest: Validated manifest DataFrame.
    :param output_dir: Benchmarking workspace directory (must already contain ``cm_raw_k{n}/``).
    :param group_by: Ordered manifest columns defining a group.

    :raises FileNotFoundError: If no ``cm_raw_k{n}`` directory exists or a sample artifact is missing.
    :raises ValueError: If grouping columns are invalid, no artifacts are present, or matrices disagree.
    """
    group_by = io.validate_group_by(manifest, group_by)
    output_dir_path = Path(output_dir).resolve()
    logger.info("Starting aggregation by %s.", list(group_by))
    k_raw_dirs = io.discover_k_dirs(output_dir_path, "cm_raw_k")

    if not k_raw_dirs:
        raise FileNotFoundError(
            f"No cm_raw_k{{n}} directories found in {output_dir_path}. Run the confusion-matrix step first."
        )

    for k, raw_dir in k_raw_dirs.items():
        n_groups = _aggregate_cm_tree(
            manifest=manifest,
            raw_dir=raw_dir,
            output_dir=output_dir_path,
            k=k,
            group_by=group_by,
        )
        target = io.cm_aggregate_k_dir(output_dir_path, k) / io.group_by_slug(group_by)
        logger.info("Aggregated %d group(s) by %s for k=%d -> %s", n_groups, list(group_by), k, target)


def _aggregate_cm_tree(
    manifest: pd.DataFrame,
    raw_dir: Path,
    output_dir: Path,
    k: int,
    group_by: tuple[str, ...],
) -> int:
    """
    Aggregate one k-level tree of per-sample confusion matrices into grouped matrices.

    :param manifest: Validated manifest DataFrame.
    :param raw_dir: Directory of per-sample confusion-matrix artifacts for one k.
    :param output_dir: Benchmarking workspace directory.
    :param k: Top-k value being aggregated.
    :param group_by: Ordered manifest columns defining a group.

    :raises FileNotFoundError: If *raw_dir* does not exist.
    :raises ValueError: If no groups are found, group slugs collide, or matrices disagree.

    :returns: Number of groups aggregated.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"cm_raw directory not found: {raw_dir}. Run the confusion-matrix step first.")

    groups = list(io.iter_manifest_groups(manifest, group_by))
    if not groups:
        raise ValueError(f"Manifest has no rows to aggregate from {raw_dir}.")

    group_by_name = io.group_by_slug(group_by)
    seen_slugs: dict[str, tuple[Any, ...]] = {}

    for group_key, rows in groups:
        group_name = io.group_slug(group_key)
        if group_name in seen_slugs and seen_slugs[group_name] != group_key:
            raise ValueError(
                f"Group values collide after filesystem sanitization: {seen_slugs[group_name]} and {group_key}. "
                "Rename one of the values or add another grouping column."
            )
        seen_slugs[group_name] = group_key

        agg_cm, agg_meta, group_values = _aggregate_group(
            rows=rows,
            raw_dir=raw_dir,
            group_key=group_key,
            group_by=group_by,
        )
        group_dir = io.cm_aggregate_group_dir(output_dir, k, group_by_name, group_name)
        io.save_confusion_matrix(agg_cm, agg_meta, group_dir)
        logger.info(
            "Saved aggregated CM for group %s (%d samples) -> %s",
            group_values,
            agg_meta["n_samples_aggregated"],
            group_dir,
        )

    return len(groups)


def _aggregate_group(
    *,
    rows: pd.DataFrame,
    raw_dir: Path,
    group_key: tuple[Any, ...],
    group_by: tuple[str, ...],
) -> tuple[scipy.sparse.csr_matrix, dict[str, Any], dict[str, Any]]:
    """
    Load, validate, and aggregate the confusion matrices of one manifest group.

    :param rows: Manifest rows belonging to the group.
    :param raw_dir: Directory of per-sample confusion-matrix artifacts for one k.
    :param group_key: Group column values.
    :param group_by: Ordered manifest columns defining a group.

    :raises FileNotFoundError: If a sample artifact is missing.
    :raises ValueError: If the group's matrices disagree in shape or label order.

    :returns: Aggregated matrix, its metadata, and the group's values keyed by grouping column.
    """
    cms, metas, records = _load_group_entries(rows=rows, raw_dir=raw_dir)
    _validate_group_entries(group_key=group_key, metas=metas)
    agg_cm = aggregate_confusion_matrices(cms)
    group_values = {column: io.plain_value(value) for column, value in zip(group_by, group_key)}
    agg_meta = _build_group_meta(
        group_by=group_by,
        group_values=group_values,
        metas=metas,
        records=records,
        agg_cm=agg_cm,
    )
    return agg_cm, agg_meta, group_values


def _load_group_entries(
    *,
    rows: pd.DataFrame,
    raw_dir: Path,
) -> tuple[list[scipy.sparse.csr_matrix], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Load the confusion matrix and metadata of every manifest row in *rows*.

    :param rows: Manifest rows belonging to one group.
    :param raw_dir: Directory of per-sample confusion-matrix artifacts for one k.

    :raises FileNotFoundError: If a sample artifact is missing.

    :returns: Matrices, metadata dicts, and manifest records, in manifest order.
    """
    records = rows.to_dict("records")
    sample_dirs = [raw_dir / io.safe_dirname(str(record["sample_id"])) for record in records]
    with ThreadPoolExecutor() as pool:  # file reads release the GIL; default worker count is enough
        cms, metas = zip(*pool.map(io.load_confusion_matrix, sample_dirs))
    return list(cms), list(metas), records


def _build_group_meta(
    *,
    group_by: tuple[str, ...],
    group_values: dict[str, Any],
    metas: list[dict[str, Any]],
    records: list[dict[str, Any]],
    agg_cm: scipy.sparse.csr_matrix,
) -> dict[str, Any]:
    """
    Build the metadata document describing one aggregated group matrix.

    :param group_by: Ordered manifest columns defining a group.
    :param group_values: Group column values keyed by the grouping columns.
    :param metas: Per-sample metadata dicts aggregated into the group.
    :param records: Manifest records aggregated into the group.
    :param agg_cm: Aggregated confusion matrix.

    :returns: Metadata dict ready for serialization next to the aggregated matrix.
    """
    agg_meta: dict[str, Any] = {
        "group_by": list(group_by),
        "group_values": group_values,
        "source_sample_ids": [str(record["sample_id"]) for record in records],
        "source_annotate_dirs": [meta.get("annotate_dir") for meta in metas],
        "source_test_file_paths": [meta.get("test_sample") for meta in metas],
        "label_order": list(metas[0]["label_order"]),
        "matrix_shape": list(agg_cm.shape),
        "n_samples_aggregated": len(metas),
        "n_cells_total": _sum_or_none(metas=metas, key="n_cells_total"),
        "n_cells_missing": _sum_or_none(metas=metas, key="n_cells_missing"),
    }
    if "model_name" in group_values:
        agg_meta["model_name"] = group_values["model_name"]
    return agg_meta


def _validate_group_entries(
    *,
    group_key: tuple[Any, ...],
    metas: list[dict[str, Any]],
) -> None:
    """
    Validate that every group entry shares the first entry's matrix shape and label order.

    :param group_key: Group being validated (used in error messages).
    :param metas: Confusion-matrix metadata dicts for every sample in the group.

    :raises ValueError: If any entry's shape or label order differs from the first entry's.
    """
    expected_label_order = list(metas[0]["label_order"])
    expected_shape = tuple(metas[0]["matrix_shape"])
    for meta in metas:
        if list(meta["label_order"]) != expected_label_order:
            raise ValueError(
                f"Label order mismatch for group {group_key}: matrices from different ontology "
                "versions cannot be aggregated. Rebuild the confusion matrices with one ontology resource."
            )
        if tuple(meta["matrix_shape"]) != expected_shape:
            raise ValueError(
                f"Shape mismatch for group {group_key}: {tuple(meta['matrix_shape'])} vs {expected_shape}."
            )


def _sum_or_none(
    *,
    metas: list[dict[str, Any]],
    key: str,
) -> int | None:
    """
    Sum *key* across metadata dicts.

    :param metas: Metadata dicts to sum over.
    :param key: Metadata key to sum.

    :returns: The sum, or ``None`` if any dict lacks *key* (artifact predates cell-count tracking).
    """
    values = [meta.get(key) for meta in metas]
    return None if any(value is None for value in values) else sum(values)
