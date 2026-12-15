"""
CSV manifest loading and validation for benchmark samples.

The manifest is the authoritative list of benchmark samples. Each row names the annotate output directory, the
labelled ground-truth ``.h5ad``, the model, and optional grouping metadata. Relative paths resolve against the
manifest file's directory.
"""

import typing as t
from pathlib import Path

import pandas as pd
from cellarium.cas.cli._io import validate_annotate_output_dir

from cellarium.cas_benchmark.io.annotations import BENCHMARK_REQUIRED_FILES
from cellarium.cas_benchmark.io.paths import safe_dirname

MANIFEST_REQUIRED_COLUMNS = ("annotate_dir", "test_file_path", "model_name")
MANIFEST_PATH_COLUMNS = ("annotate_dir", "test_file_path")
MANIFEST_NON_GROUPABLE_COLUMNS = frozenset({"sample_id", "annotate_dir", "test_file_path"})

__all__ = [
    "MANIFEST_REQUIRED_COLUMNS",
    "MANIFEST_PATH_COLUMNS",
    "MANIFEST_NON_GROUPABLE_COLUMNS",
    "load_manifest",
    "validate_group_by",
    "iter_manifest_groups",
]


def _resolve_path(base_dir: Path, value: t.Any) -> Path:
    """Resolve *value* against *base_dir* unless it is absolute."""
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def load_manifest(manifest_path: t.Union[str, Path]) -> pd.DataFrame:
    """
    Load and validate a benchmark manifest CSV.

    Required columns are ``annotate_dir``, ``test_file_path``, and ``model_name``. A ``sample_id`` column is
    optional; when absent it defaults to the annotate directory's basename. Relative paths resolve against the
    manifest file's directory. ``suspension type`` is accepted as an alias for ``suspension_type``.

    :param manifest_path: Path to the manifest CSV.

    :raises FileNotFoundError: If the manifest, an annotate directory, or a ground-truth ``.h5ad`` is absent.
    :raises ValueError: If required columns or values are missing, or sample identities are duplicated.

    :returns: Validated manifest DataFrame with resolved paths.
    """
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")

    manifest = pd.read_csv(path)
    manifest.columns = [str(column).strip() for column in manifest.columns]
    if "suspension type" in manifest.columns and "suspension_type" not in manifest.columns:
        manifest = manifest.rename(columns={"suspension type": "suspension_type"})

    if manifest.empty:
        raise ValueError(f"Manifest is empty: {path}")

    missing = [column for column in MANIFEST_REQUIRED_COLUMNS if column not in manifest.columns]
    if missing:
        raise ValueError(
            f"Manifest is missing required columns: {missing}. Required: {list(MANIFEST_REQUIRED_COLUMNS)}."
        )

    for column in MANIFEST_REQUIRED_COLUMNS:
        values = manifest[column]
        if values.isna().any():
            raise ValueError(f"Manifest column '{column}' contains missing values.")
        if values.astype(str).str.strip().eq("").any():
            raise ValueError(f"Manifest column '{column}' contains empty values.")

    base_dir = path.parent
    for column in MANIFEST_PATH_COLUMNS:
        manifest[column] = manifest[column].map(lambda value: str(_resolve_path(base_dir, value)))

    if "sample_id" not in manifest.columns:
        manifest["sample_id"] = manifest["annotate_dir"].map(lambda value: Path(value).name)
    else:
        if manifest["sample_id"].isna().any():
            raise ValueError("Manifest column 'sample_id' contains missing values.")
        if manifest["sample_id"].astype(str).str.strip().eq("").any():
            raise ValueError("Manifest column 'sample_id' contains empty values.")
        manifest["sample_id"] = manifest["sample_id"].astype(str)

    if manifest["sample_id"].duplicated().any():
        duplicates = sorted(manifest.loc[manifest["sample_id"].duplicated(), "sample_id"].astype(str))
        raise ValueError(f"Manifest contains duplicate sample_id values: {duplicates}")

    sample_dir_names = manifest["sample_id"].map(safe_dirname)
    if sample_dir_names.isin({"", ".", ".."}).any():
        raise ValueError("Manifest sample_id values must produce safe filesystem directory names.")
    if sample_dir_names.duplicated().any():
        raise ValueError("Manifest sample_id values collide after filesystem sanitization.")

    if manifest["annotate_dir"].duplicated().any():
        duplicates = sorted(manifest.loc[manifest["annotate_dir"].duplicated(), "annotate_dir"].astype(str))
        raise ValueError(
            f"Manifest contains duplicate annotate_dir values: {duplicates}. "
            "The same predictions would be counted more than once."
        )

    for record in manifest.to_dict("records"):
        annotate_dir = Path(record["annotate_dir"])
        if not annotate_dir.is_dir():
            raise FileNotFoundError(f"Annotate output directory not found: {annotate_dir}")
        validate_annotate_output_dir(
            annotate_dir,
            required_files=BENCHMARK_REQUIRED_FILES,
            missing_hint="Ensure 'cellarium-cas annotate' was run with --infer-labels.",
        )
        test_file_path = Path(record["test_file_path"])
        if not test_file_path.is_file():
            raise FileNotFoundError(f"Ground-truth .h5ad not found: {test_file_path}")

    return manifest.reset_index(drop=True)


def validate_group_by(
    manifest: pd.DataFrame,
    group_by: t.Sequence[str],
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    """
    Validate grouping columns against the manifest.

    Grouping by path columns or ``sample_id`` is rejected. Grouping columns must exist, be unique, and contain no
    missing or empty values. An empty grouping spec is allowed only when *allow_empty* is true; reports use it to
    mean per-sample metrics.

    :param manifest: Validated manifest DataFrame.
    :param group_by: Ordered grouping columns.
    :param allow_empty: Permit an empty grouping spec.

    :raises ValueError: If any grouping column is absent, forbidden, duplicated, or has missing values.

    :returns: Validated grouping columns as a tuple.
    """
    columns = tuple(group_by)
    if not columns:
        if allow_empty:
            return ()
        raise ValueError("group_by must contain at least one column.")
    if len(set(columns)) != len(columns):
        raise ValueError("group_by columns must be unique.")
    if any(safe_dirname(column) in {"", ".", ".."} for column in columns):
        raise ValueError("group_by columns must produce safe filesystem directory names.")

    missing = [column for column in columns if column not in manifest.columns]
    if missing:
        raise ValueError(
            f"group_by columns not found in manifest: {missing}. Available columns: {list(manifest.columns)}."
        )

    forbidden = [column for column in columns if column in MANIFEST_NON_GROUPABLE_COLUMNS]
    if forbidden:
        raise ValueError(
            f"group_by columns cannot include path or sample identity columns: {forbidden}. "
            "Use the per-sample metrics CSV for those."
        )

    for column in columns:
        values = manifest[column]
        if values.isna().any():
            raise ValueError(f"group_by column '{column}' contains missing values.")
        if values.astype(str).str.strip().eq("").any():
            raise ValueError(f"group_by column '{column}' contains empty values.")

    return columns


def iter_manifest_groups(
    manifest: pd.DataFrame,
    group_by: t.Sequence[str],
) -> t.Iterator[tuple[tuple[t.Any, ...], pd.DataFrame]]:
    """Yield manifest row groups in sorted key order."""
    for key, rows in manifest.groupby(list(group_by), sort=True, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        yield key_tuple, rows
