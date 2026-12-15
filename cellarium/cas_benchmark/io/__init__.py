"""File I/O for CAS benchmarking: manifests, artifact persistence, paths, and annotate-input loading.

Public API — import from here, not from submodules:

- ``load_manifest`` / ``validate_group_by`` / ``iter_manifest_groups`` — validated CSV sample manifest
- ``load_ontology_cache_from_resource`` — build a ``CellOntologyCache`` from an ``ontology_resource.json`` path
- ``load_sample_data`` — read annotate-output inputs into plain Python structures
- ``save_confusion_matrix`` / ``load_confusion_matrix`` / ``plain_value``
- ``cm_raw_k_dir`` / ``cm_aggregate_k_dir`` / ``cm_aggregate_group_dir`` / ``discover_k_dirs`` / ``iter_cm_dirs``
- ``group_by_slug`` / ``group_slug`` / ``safe_dirname``
"""

from cellarium.cas_benchmark.io.annotations import (
    BENCHMARK_REQUIRED_FILES,
    load_ontology_cache_from_resource,
    load_sample_data,
)
from cellarium.cas_benchmark.io.artifacts import (
    CM_MATRIX_FILENAME,
    CM_META_FILENAME,
    MISSING_PREDICTIONS_FILENAME,
    load_confusion_matrix,
    plain_value,
    save_confusion_matrix,
)
from cellarium.cas_benchmark.io.manifest import (
    MANIFEST_NON_GROUPABLE_COLUMNS,
    MANIFEST_PATH_COLUMNS,
    MANIFEST_REQUIRED_COLUMNS,
    iter_manifest_groups,
    load_manifest,
    validate_group_by,
)
from cellarium.cas_benchmark.io.paths import (
    cm_aggregate_group_dir,
    cm_aggregate_k_dir,
    cm_raw_k_dir,
    discover_k_dirs,
    group_by_slug,
    group_slug,
    iter_cm_dirs,
    safe_dirname,
)

__all__ = [
    "BENCHMARK_REQUIRED_FILES",
    "MISSING_PREDICTIONS_FILENAME",
    "CM_MATRIX_FILENAME",
    "CM_META_FILENAME",
    "MANIFEST_REQUIRED_COLUMNS",
    "MANIFEST_PATH_COLUMNS",
    "MANIFEST_NON_GROUPABLE_COLUMNS",
    "load_manifest",
    "validate_group_by",
    "iter_manifest_groups",
    "load_ontology_cache_from_resource",
    "load_sample_data",
    "save_confusion_matrix",
    "load_confusion_matrix",
    "plain_value",
    "cm_raw_k_dir",
    "cm_aggregate_k_dir",
    "cm_aggregate_group_dir",
    "discover_k_dirs",
    "group_by_slug",
    "group_slug",
    "safe_dirname",
    "iter_cm_dirs",
]
