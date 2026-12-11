"""Map OnClass predictions to CAS-compatible label files."""

from __future__ import annotations

import anndata
import pandas as pd

from cellarium.cas_benchmark.comparators.shared.ranked_predictions import (
    map_ranked_predictions_to_cas_labels,
)


def _validate_crosswalk(
    *,
    crosswalk_csv_path: str,
    crosswalk_label_col: str,
    crosswalk_cl_id_col: str,
) -> None:
    """Reject missing columns, blank source labels, and duplicate source labels.

    Blank target Cell Ontology IDs are allowed: the popV Tabula Sapiens crosswalk
    leaves unseen classes unmapped. A predicted blank-target label still fails
    later validation because it cannot resolve to a benchmark ontology term.
    """
    crosswalk_df = pd.read_csv(crosswalk_csv_path)
    for column in (crosswalk_label_col, crosswalk_cl_id_col):
        if column not in crosswalk_df.columns:
            raise ValueError(
                f"Column '{column}' not found in crosswalk CSV. Available columns: {list(crosswalk_df.columns)}"
            )
    source_values = crosswalk_df[crosswalk_label_col]
    if source_values.isna().any() or (source_values.astype(str).str.strip() == "").any():
        raise ValueError(f"Crosswalk column '{crosswalk_label_col}' contains missing or blank values.")
    duplicated = crosswalk_df.loc[crosswalk_df[crosswalk_label_col].duplicated(), crosswalk_label_col]
    if not duplicated.empty:
        raise ValueError(
            f"Crosswalk source labels must be unique; duplicated: {sorted(duplicated.astype(str).unique())[:20]}"
        )


def _validate_barcodes(*, predictions_csv_path: str, h5ad_path: str) -> None:
    """Reject duplicate prediction barcodes and duplicate H5AD observation names."""
    barcodes = pd.read_csv(predictions_csv_path, usecols=[0]).iloc[:, 0]
    if barcodes.duplicated().any():
        raise ValueError("Predictions CSV contains duplicate barcodes.")
    adata = anndata.read_h5ad(h5ad_path, backed="r")
    try:
        if not adata.obs_names.is_unique:
            raise ValueError("H5AD observation names must be unique.")
    finally:
        adata.file.close()


def map_onclass_to_cas_labels(
    *,
    predictions_csv_path: str,
    h5ad_path: str,
    output_dir: str,
    crosswalk_csv_path: str,
    crosswalk_label_col: str,
    crosswalk_cl_id_col: str,
    ontology_resource_path: str,
    model_name: str,
    crosswalk_cl_label_col: str | None = None,
    top_k: int = 4,
) -> dict[str, str]:
    """Convert OnClass predictions into CAS labels and metadata.

    :param predictions_csv_path: Read ranked prediction CSV from this path.
    :param h5ad_path: Read source observations and their order from this H5AD.
    :param output_dir: Write CAS labels and metadata into this directory.
    :param crosswalk_csv_path: Read OnClass-ID to benchmark Cell Ontology mappings from this CSV.
    :param crosswalk_label_col: Read OnClass source Cell Ontology IDs from this crosswalk column.
    :param crosswalk_cl_id_col: Read benchmark Cell Ontology IDs from this crosswalk column.
    :param ontology_resource_path: Validate Cell Ontology IDs against this resource.
    :param model_name: Write this benchmark group name (``onclass_stats.json["model_name"]``) into metadata.
    :param crosswalk_cl_label_col: Read display labels from this optional crosswalk column.
    :param top_k: Read and write this many prediction ranks.

    :raises ValueError: If barcodes, crosswalk rows, labels, or Cell Ontology IDs are invalid.
    :returns: Return paths to inferred labels and metadata.
    """
    _validate_crosswalk(
        crosswalk_csv_path=crosswalk_csv_path,
        crosswalk_label_col=crosswalk_label_col,
        crosswalk_cl_id_col=crosswalk_cl_id_col,
    )
    _validate_barcodes(predictions_csv_path=predictions_csv_path, h5ad_path=h5ad_path)
    return map_ranked_predictions_to_cas_labels(
        predictions_csv_path=predictions_csv_path,
        h5ad_path=h5ad_path,
        output_dir=output_dir,
        crosswalk_csv_path=crosswalk_csv_path,
        crosswalk_label_col=crosswalk_label_col,
        crosswalk_cl_id_col=crosswalk_cl_id_col,
        ontology_resource_path=ontology_resource_path,
        model_name=model_name,
        comparator_name="OnClass",
        crosswalk_cl_label_col=crosswalk_cl_label_col,
        top_k=top_k,
    )
