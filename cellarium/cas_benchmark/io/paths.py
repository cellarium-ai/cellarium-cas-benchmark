"""
Path conventions and directory discovery for benchmark artifact trees.

All benchmark artifacts live under a workspace ``output_dir``:

- ``cm_raw_k{n}/<sample>/``         -- per-sample confusion matrices (one dir per top-k value)
- ``cm_aggregate_k{n}/<group>/``    -- aggregated confusion matrices per model group
"""

import typing as t
from pathlib import Path


def cm_raw_k_dir(output_dir: Path, k: int) -> Path:
    """Return the per-sample confusion-matrix directory for top-k value *k*."""
    return output_dir / f"cm_raw_k{k}"


def cm_aggregate_k_dir(output_dir: Path, k: int) -> Path:
    """Return the aggregated confusion-matrix directory for top-k value *k*."""
    return output_dir / f"cm_aggregate_k{k}"


def discover_k_dirs(output_dir: Path, prefix: str) -> t.Dict[int, Path]:
    """Return a sorted dict mapping k -> Path for directories named {prefix}{k}/ in output_dir."""
    result: t.Dict[int, Path] = {}
    if not output_dir.exists():
        return result
    for p in output_dir.iterdir():
        if p.is_dir() and p.name.startswith(prefix):
            try:
                k = int(p.name[len(prefix) :])
                result[k] = p
            except ValueError:
                continue
    return dict(sorted(result.items()))


def safe_dirname(name: str) -> str:
    """Replace characters that are problematic on common filesystems."""
    return name.replace("/", "_").replace("\\", "_").replace(":", "_")


def group_by_slug(group_by: t.Sequence[str]) -> str:
    """Return a filesystem-safe slug for an ordered list of grouping columns."""
    return safe_dirname("__".join(group_by))


def group_slug(values: t.Sequence[t.Any]) -> str:
    """Return a filesystem-safe slug for one group's column values."""
    slug = safe_dirname("__".join(str(value) for value in values))
    return slug if slug not in {"", ".", ".."} else "_"


def cm_aggregate_group_dir(output_dir: Path, k: int, group_by_name: str, group_name: str) -> Path:
    """Return the aggregated confusion-matrix directory for one group at top-k value *k*."""
    return cm_aggregate_k_dir(output_dir, k) / group_by_name / group_name


def iter_cm_dirs(parent: Path) -> t.Iterator[Path]:
    """Yield subdirectories of *parent* in sorted order."""
    for p in sorted(parent.iterdir()):
        if p.is_dir():
            yield p
