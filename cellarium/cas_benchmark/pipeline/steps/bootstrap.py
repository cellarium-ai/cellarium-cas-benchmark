"""Bootstrap existing grouped confusion matrices in a local benchmark workspace."""

import csv
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cellarium.cas_benchmark import io
from cellarium.cas_benchmark.metrics import bootstrap
from cellarium.cas_benchmark.metrics.counts.flat import flat_counts
from cellarium.cas_benchmark.metrics.counts.hierarchical import hierarchical_counts

DEFAULT_GROUP = ("model_name", "dataset_id", "donor_id")
DEFAULT_UNIT = ("dataset_id", "donor_id")


def validate_bootstrap(*, group_by, resample_by, n_resamples, confidence_level, seed):
    if (
        group_by.count("model_name") != 1
        or not resample_by
        or "model_name" in resample_by
        or len(set(group_by)) != len(group_by)
        or len(set(resample_by)) != len(resample_by)
        or not set(resample_by).issubset(group_by)
    ):
        raise ValueError("Bootstrap grouping must contain model_name and distinct resampling columns")
    if n_resamples < 2 or not 0 < confidence_level < 1 or seed < 0:
        raise ValueError("Require at least two resamples, 0 < confidence_level < 1 and nonnegative seed")


def _cohort(*, workspace, metadata):
    paths = metadata["source_test_file_paths"]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate evaluation sample within group")
    missing = {}
    if metadata["n_cells_missing"]:
        for path, sample in zip(paths, metadata["source_sample_ids"], strict=True):
            file = io.cm_raw_k_dir(workspace, 1) / io.safe_dirname(sample) / io.MISSING_PREDICTIONS_FILENAME
            if file.exists():
                ids = pd.read_csv(file, dtype=str, keep_default_na=False)["cell_id"]
                missing[path] = sorted(ids)
        if sum(map(len, missing.values())) != metadata["n_cells_missing"]:
            raise ValueError("Cannot verify paired cohort without raw missing_predictions.csv files")
    return sorted(paths), metadata["n_cells_total"], missing


def _score_model(*, roots, directories, samples, cache):
    scores = {}
    labels = list(cache.cl_names)
    for k, root in roots.items():
        flat = np.empty(shape=(len(directories), 3, len(labels)), dtype=np.float64)
        nodes = []
        for i, (directory, expected) in enumerate(directories):
            cm, meta = io.load_confusion_matrix(source_dir=root / directory)
            if (
                meta["label_order"] != labels
                or cm.shape != (len(labels), len(labels))
                or any(meta[key] != value for key, value in expected.items())
            ):
                raise ValueError(f"Inconsistent bootstrap artifact: {root / directory}")
            flat[i] = flat_counts(cm=cm)
            if k == 1:
                nodes.append(hierarchical_counts(cm=cm, label_order=labels, ontology_cache=cache))
        values = bootstrap.compute_bootstrap_metrics(samples=samples, counts=flat, hierarchical=False)
        scores.update({f"{key}_k{k}": value for key, value in values.items()})
        if nodes:
            index = {node: j for j, node in enumerate(sorted(set().union(*nodes)))}
            counts = np.zeros(shape=(len(nodes), 3, len(index)))
            for i, row in enumerate(nodes):
                for node, triple in row.items():
                    counts[i, :, index[node]] = triple
            scores.update(bootstrap.compute_bootstrap_metrics(samples=samples, counts=counts, hierarchical=True))
    return scores


def run_bootstrap_step(
    *,
    output_dir: str | Path,
    ontology_resource_path: str | Path,
    group_by: tuple[str, ...] = DEFAULT_GROUP,
    resample_by: tuple[str, ...] = DEFAULT_UNIT,
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> None:
    """Write shared draws, replicate scores, individual intervals and paired intervals per stratum."""
    validate_bootstrap(
        group_by=group_by,
        resample_by=resample_by,
        n_resamples=n_resamples,
        confidence_level=confidence_level,
        seed=seed,
    )
    workspace = Path(output_dir)
    slug = io.group_by_slug(group_by)
    roots = {
        k: path / slug for k, path in io.discover_k_dirs(workspace, "cm_aggregate_k").items() if (path / slug).is_dir()
    }
    if 1 not in roots:
        raise FileNotFoundError(f"Missing cm_aggregate_k1/{slug}")
    strata = [key for key in group_by if key != "model_name" and key not in resample_by]
    groups = defaultdict(lambda: defaultdict(dict))
    keys = ("group_values", "source_sample_ids", "source_test_file_paths", "n_cells_total", "n_cells_missing")
    for directory in io.iter_cm_dirs(roots[1]):
        meta = json.loads((directory / io.CM_META_FILENAME).read_text())
        values = meta["group_values"]
        if meta["group_by"] != list(group_by):
            raise ValueError(f"Unexpected grouping in {directory}")
        stratum = tuple(values[key] for key in strata)
        unit = tuple(values[key] for key in resample_by)
        model = groups[stratum][values["model_name"]]
        if unit in model:
            raise ValueError(f"Duplicate bootstrap unit: {unit}")
        model[unit] = directory.name, {key: meta[key] for key in keys}
    if not groups:
        raise ValueError("No bootstrap groups found")
    cache = io.load_ontology_cache_from_resource(resource_path=Path(ontology_resource_path))
    with TemporaryDirectory(dir=workspace) as staging, ExitStack() as stack:
        files = {
            name: stack.enter_context((Path(staging) / f"bootstrap_{name}.csv").open("w", newline=""))
            for name in ("samples", "metrics", "confidence_intervals", "pairwise_comparisons")
        }
        writer = csv.writer(files["samples"])
        writer.writerow([*strata, "bootstrap_id", *resample_by, "multiplicity"])
        for position, (stratum, models) in enumerate(sorted(groups.items())):
            dimensions = dict(zip(strata, stratum, strict=True))
            names = sorted(models)
            units = sorted(models[names[0]])
            if any(sorted(model) != units for model in models.values()):
                raise ValueError(f"Mismatched resampling units in {dimensions}")
            if len(names) > 1:
                for unit in units:
                    cohorts = [_cohort(workspace=workspace, metadata=model[unit][1]) for model in models.values()]
                    if any(cohort != cohorts[0] for cohort in cohorts[1:]):
                        raise ValueError(f"Mismatched evaluation cohorts for {unit}")
            samples = bootstrap.generate_bootstrap_samples(n_groups=len(units), n_resamples=n_resamples, seed=seed)
            for b, row in enumerate(samples, start=1):
                writer.writerows((*stratum, b, *units[i], row[i]) for i in np.flatnonzero(row))
            results = []
            for i, name in enumerate(names):
                scores = _score_model(
                    roots=roots, directories=[models[name][u] for u in units], samples=samples, cache=cache
                )
                results.append(scores)
                frame = pd.DataFrame(
                    {**dimensions, "bootstrap_id": np.arange(n_resamples + 1), "model_name": name, **scores}
                )
                frame.to_csv(files["metrics"], index=False, header=position == 0 and i == 0)
            for j, metric in enumerate(results[0]):
                matrix = np.column_stack([result[metric] for result in results])
                common = dict(
                    **dimensions,
                    metric=metric,
                    n_groups=len(units),
                    n_resamples=n_resamples,
                    confidence_level=confidence_level,
                    seed=seed,
                )
                individual = bootstrap.compute_confidence_intervals(scores=matrix, confidence_level=confidence_level)
                pairs = bootstrap.compute_pairwise_comparisons(scores=matrix, confidence_level=confidence_level)
                for key in ("model_a", "model_b"):
                    pairs[key] = np.asarray(names)[pairs[key]]
                individual["model_name"] = names
                for file, data in [("confidence_intervals", individual), ("pairwise_comparisons", pairs)]:
                    report = pd.DataFrame({**common, **data})
                    if len(units) == 1:
                        report.loc[
                            :, [c for c in report if c.startswith(("ci_", "simultaneous_ci_", "bootstrap_se"))]
                        ] = np.nan
                    report.to_csv(files[file], index=False, header=position == 0 and j == 0)
        stack.close()
        for path in Path(staging).iterdir():
            path.replace(workspace / path.name)
