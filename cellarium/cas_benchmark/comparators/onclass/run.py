#!/usr/bin/env python3
"""Run pretrained OnClass inference and write ranked predictions."""

from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Sequence

import anndata
import click
import numpy as np
import pandas as pd
from scipy import sparse

ONCLASS_VERSION = "1.3"
_CL_ID_PATTERN = re.compile(r"CL:\d{7}")


def _counts_source(*, adata: anndata.AnnData) -> str:
    """Name the matrix holding raw counts: the counts layer when present, otherwise ``X``."""
    return "layers['counts']" if "counts" in adata.layers else "X"


def _gene_symbols(*, adata: anndata.AnnData, model_genes: list[str]) -> tuple[list[str], str]:
    """Return gene identifiers from the source with the greatest checkpoint overlap.

    Candidates are tried in documented precedence order; ties stay with the earlier
    source. Identifier-based checkpoints (such as popV) select ``feature_id`` when
    its Ensembl IDs overlap more than the symbol columns.
    """
    first: tuple[list[str], str] | None = None
    best: tuple[int, list[str], str] | None = None
    model_genes_set = set(model_genes)
    for source in ("feature_name", "gene_symbol", "var_names", "feature_id"):
        if source != "var_names" and source not in adata.var.columns:
            continue
        raw = adata.var_names if source == "var_names" else adata.var[source]
        if pd.isna(raw).any() or (pd.Index(raw).astype(str).str.strip() == "").any():
            raise ValueError(f"Gene identifier source '{source}' contains missing or empty values.")
        identifiers = pd.Index(raw).astype(str).str.strip().str.upper().tolist()
        if first is None:
            first = (identifiers, source)
        overlap = len(set(identifiers) & model_genes_set)
        if best is None or overlap > best[0]:
            best = (overlap, identifiers, source)
    if first is None:
        raise ValueError("No gene identifier source is available in the input H5AD.")
    if best is None or best[0] == 0:
        return first
    return best[1], best[2]


def _raw_counts(*, adata: anndata.AnnData) -> sparse.csr_matrix:
    """Return validated raw counts as float64 CSR."""
    counts = adata.layers["counts"] if "counts" in adata.layers else adata.X
    if counts is None or np.ndim(counts) != 2:
        raise ValueError("Raw counts are required in layers['counts'] or X.")
    counts = sparse.csr_matrix(counts, dtype=np.float64)
    if counts.data.size and not np.isfinite(counts.data).all():
        raise ValueError("Raw counts must be finite.")
    if counts.data.size and counts.data.min() < 0:
        raise ValueError("Raw counts must not contain negative values.")
    return counts


def _prepare_counts(*, adata: anndata.AnnData, model_genes: list[str]) -> tuple[np.ndarray, list[str], str]:
    """Sum duplicate gene identifiers and keep only checkpoint genes.

    :param adata: Read raw counts and gene identifiers from this AnnData object.
    :param model_genes: Keep these checkpoint gene identifiers, in checkpoint order.

    :raises ValueError: If the input is empty, has duplicate barcodes, invalid counts or identifiers, or no gene overlap.
    :returns: Return dense matched counts, unique matched identifiers in checkpoint order, and the selected source.
    """
    if adata.n_obs == 0 or adata.n_vars == 0:
        raise ValueError("Input H5AD must contain at least one cell and one gene.")
    if not adata.obs_names.is_unique:
        raise ValueError("Input H5AD observation names must be unique.")
    counts = _raw_counts(adata=adata)
    identifiers, source = _gene_symbols(adata=adata, model_genes=model_genes)

    present = set(identifiers)
    matched = [gene for gene in dict.fromkeys(model_genes) if gene in present]
    if not matched:
        raise ValueError("Input genes do not overlap the checkpoint genes.")
    column_of = {gene: column for column, gene in enumerate(matched)}
    rows = [row for row, identifier in enumerate(identifiers) if identifier in column_of]
    projection = sparse.csr_matrix(
        (np.ones(len(rows)), (rows, [column_of[identifiers[row]] for row in rows])),
        shape=(len(identifiers), len(matched)),
    )
    return (counts @ projection).toarray(), matched, source


def _predictions_dataframe(
    *,
    obs_names: list[str],
    all_scores: np.ndarray,
    class_ids: list[str],
    top_k: int,
) -> pd.DataFrame:
    """Rank native all-type scores descending, breaking ties by original class index.

    :param obs_names: Label rows with these observation names.
    :param all_scores: Read cells-by-classes OnClass propagation scores.
    :param class_ids: Name score columns with these Cell Ontology IDs.
    :param top_k: Keep this many ranks per cell.

    :raises ValueError: If scores are malformed.
    :returns: Return interleaved ``predicted_label_k`` / ``predicted_score_k`` columns.
    """
    scores = np.asarray(all_scores)
    if scores.shape != (len(obs_names), len(class_ids)):
        raise ValueError(f"OnClass scores have shape {scores.shape}, expected {(len(obs_names), len(class_ids))}.")
    if not np.isfinite(scores).all():
        raise ValueError("OnClass scores must be finite.")
    if (scores < 0).any():
        raise ValueError("OnClass scores must be nonnegative.")
    if (scores.sum(axis=1) <= 0).any():
        raise ValueError("OnClass scores must have a positive total for every cell.")

    order = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    ranked_scores = np.take_along_axis(scores, order, axis=1)
    labels = np.asarray(class_ids, dtype=object)[order]
    columns = [
        column for rank in range(1, top_k + 1) for column in (f"predicted_label_{rank}", f"predicted_score_{rank}")
    ]
    data = np.empty((len(obs_names), 2 * top_k), dtype=object)
    data[:, 0::2] = labels
    data[:, 1::2] = ranked_scores
    return pd.DataFrame(data, index=pd.Index(obs_names, name=None), columns=columns)


def _validate_options(*, input_h5ad: Sequence[str], output_dir_template: str, top_k: int) -> None:
    """Reject invalid runner options before loading the model."""
    if not input_h5ad:
        raise ValueError("At least one input H5AD is required.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if "{stem}" not in output_dir_template:
        raise ValueError("--output-dir-template must contain '{stem}'.")
    output_dirs = [Path(output_dir_template.format(stem=Path(path).stem)).resolve() for path in input_h5ad]
    if len(set(output_dirs)) != len(output_dirs):
        raise ValueError("Input H5AD files must map to distinct output directories.")


def _checkpoint_files(*, model_path: str) -> list[Path]:
    """Return the checkpoint files OnClass restores, rejecting an incomplete checkpoint."""
    required = [Path(f"{model_path}.npz"), Path(f"{model_path}.index")]
    shards = sorted(Path(path) for path in glob.glob(glob.escape(model_path) + ".data-*"))
    missing = [str(path) for path in required if not path.is_file()]
    if missing or not shards:
        raise FileNotFoundError(
            f"Incomplete OnClass checkpoint '{model_path}': missing {missing or ['.data-* shard']}."
        )
    return required + shards


def _sha256(*, path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_model(*, model: Any) -> tuple[list[str], list[str], int, int]:
    """Validate a loaded checkpoint and return its genes and class labels in model order.

    Checkpoints may emit Cell Ontology IDs (for example the Krasnow model) or
    reference-specific labels (for example the popV Tabula Sapiens model). CL
    labels are checked against the supplied ontology; non-CL labels are passed
    through unchanged for the crosswalk to resolve.

    :raises ValueError: If the checkpoint genes, classes, or ontology are invalid.
    :returns: Return checkpoint genes, class labels in model order, ``nco``, and ``nseen``.
    """
    genes = [str(gene) for gene in model.genes]
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("Checkpoint gene list must be nonempty and unique.")
    nco, nseen = int(model.nco), int(model.nseen)
    if not 0 < nseen < nco:
        raise ValueError(f"Checkpoint must have 0 < nseen < nco; got nseen={nseen}, nco={nco}.")
    if set(model.i2co) != set(range(nco)):
        raise ValueError("Checkpoint i2co must cover exactly indices 0..nco-1.")
    class_labels = [str(model.i2co[index]) for index in range(nco)]
    if len(set(class_labels)) != nco or any(not label.strip() for label in class_labels):
        raise ValueError("Checkpoint classes must be unique nonempty labels.")
    is_cl = [_CL_ID_PATTERN.fullmatch(label) is not None for label in class_labels]
    if any(is_cl) and not all(is_cl):
        raise ValueError("Checkpoint classes must be either all Cell Ontology IDs or no Cell Ontology IDs.")
    if all(is_cl):
        absent = sorted(set(class_labels) - set(model.cell_ontology_ids))
        if absent:
            raise ValueError(f"Checkpoint classes missing from the supplied ontology: {absent[:20]}.")
    return genes, class_labels, nco, nseen


def run_onclass(
    *,
    model_path: str,
    cell_type_network_file: str,
    cell_type_nlp_emb_file: str,
    input_h5ad: list[str],
    output_dir_template: str,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Run pretrained, ontology-refined, quota-free OnClass inference over H5AD inputs.

    :param model_path: Load the checkpoint with this TensorFlow prefix (no extension).
    :param cell_type_network_file: Read the ontology network (``cl.ontology``) from this path.
    :param cell_type_nlp_emb_file: Read the ontology text embeddings (``cl.ontology.nlp.emb``) from this path.
    :param input_h5ad: Process these H5AD files with one loaded model.
    :param output_dir_template: Write each result under this template containing ``{stem}``.
    :param top_k: Write this many ranked source CL IDs per cell.

    :raises ValueError: If options, checkpoint, inputs, or scores are invalid.
    :raises FileNotFoundError: If checkpoint files are missing.
    :returns: Return per-input inference statistics.
    """
    _validate_options(input_h5ad=input_h5ad, output_dir_template=output_dir_template, top_k=top_k)
    artifacts = _checkpoint_files(model_path=model_path) + [
        Path(cell_type_network_file),
        Path(cell_type_nlp_emb_file),
    ]
    for artifact in artifacts:
        if not artifact.is_file():
            raise FileNotFoundError(f"Missing OnClass artifact: {artifact}")

    from OnClass.OnClassModel import OnClassModel

    model = OnClassModel(
        cell_type_network_file=cell_type_network_file,
        cell_type_nlp_emb_file=cell_type_nlp_emb_file,
    )
    model.BuildModel(ngene=None, use_pretrain=model_path)
    try:
        genes, class_ids, nco, nseen = _validate_model(model=model)
        if top_k > nco:
            raise ValueError(f"top_k {top_k} exceeds the model's {nco} classes.")
        artifact_sha256 = {path.name: _sha256(path=path) for path in artifacts}
        model_name = f"onclass_{ONCLASS_VERSION}_{Path(model_path).name}_refined_noquota"

        stats_list: list[dict[str, Any]] = []
        for input_path in input_h5ad:
            adata = anndata.read_h5ad(filename=input_path)
            obs_names = adata.obs_names.astype(str).tolist()
            counts, matched_genes, gene_source = _prepare_counts(adata=adata, model_genes=genes)
            features = model.ProcessTestFeature(
                test_feature=counts,
                test_genes=matched_genes,
                use_pretrain=model_path,
                log_transform=True,
                batch_correct=False,
            )
            if features.shape != (len(obs_names), len(genes)) or not np.isfinite(features).all():
                raise ValueError("OnClass preprocessing produced a malformed feature matrix.")

            # ponytail: whole-H5AD Predict builds 16 dense diffusion matrices per call (dense-memory ceiling).
            # Chunking cells must cache those matrices and prove equivalence with whole-input output first.
            _, all_scores, predicted_indices = model.Predict(
                test_feature=features,
                test_genes=None,
                use_normalize=False,
                refine=True,
                unseen_ratio=-1,
                batch_correct=False,
            )
            predictions_df = _predictions_dataframe(
                obs_names=obs_names,
                all_scores=all_scores,
                class_ids=class_ids,
                top_k=top_k,
            )
            expected_top1 = [class_ids[index] for index in predicted_indices]
            if predictions_df["predicted_label_1"].tolist() != expected_top1:
                raise ValueError("Ranked top-1 disagrees with OnClass argmax prediction.")

            output_dir = Path(output_dir_template.format(stem=Path(input_path).stem))
            output_dir.mkdir(parents=True, exist_ok=True)
            predictions_df.to_csv(output_dir / "onclass_predictions.csv")
            stats = {
                "input_h5ad": str(Path(input_path).resolve()),
                "n_cells": len(obs_names),
                "n_input_genes": int(adata.n_vars),
                "n_model_genes": len(genes),
                "n_matched_genes": len(matched_genes),
                "overlap_ratio": float(len(matched_genes) / len(genes)),
                "n_seen_classes": nseen,
                "n_unseen_classes": nco - nseen,
                "api_version": ONCLASS_VERSION,
                "model_path": model_path,
                "model_name": model_name,
                "top_k": top_k,
                "refine": True,
                "unseen_ratio": -1,
                "use_normalize": False,
                "batch_correct": False,
                "log_transform": True,
                "counts_source": _counts_source(adata=adata),
                "gene_symbol_source": gene_source,
                "artifact_sha256": artifact_sha256,
            }
            with open(output_dir / "onclass_stats.json", "w") as file:
                json.dump(stats, file, indent=2)
            stats_list.append({"stem": Path(input_path).stem, **stats})
    finally:
        model.model.sess.close()
    return stats_list


@click.command("run-onclass")
@click.option("--model-path", required=True, help="TensorFlow checkpoint prefix, without extension.")
@click.option(
    "--cell-type-network-file", required=True, type=click.Path(exists=True, dir_okay=False, resolve_path=True)
)
@click.option(
    "--cell-type-nlp-emb-file", required=True, type=click.Path(exists=True, dir_okay=False, resolve_path=True)
)
@click.option(
    "--input-h5ad", required=True, multiple=True, type=click.Path(exists=True, dir_okay=False, resolve_path=True)
)
@click.option("--output-dir-template", required=True)
@click.option("--top-k", default=4, show_default=True, type=click.IntRange(min=1))
def run_onclass_command(
    model_path: str,
    cell_type_network_file: str,
    cell_type_nlp_emb_file: str,
    input_h5ad: Sequence[str],
    output_dir_template: str,
    top_k: int,
) -> None:
    """Run pretrained OnClass inference over one or more H5AD inputs."""
    stats_list = run_onclass(
        model_path=model_path,
        cell_type_network_file=cell_type_network_file,
        cell_type_nlp_emb_file=cell_type_nlp_emb_file,
        input_h5ad=list(input_h5ad),
        output_dir_template=output_dir_template,
        top_k=top_k,
    )
    for stats in stats_list:
        click.echo(
            f"[onclass] {stats['stem']}: cells={stats['n_cells']} "
            f"matched_genes={stats['n_matched_genes']}/{stats['n_model_genes']}"
        )


if __name__ == "__main__":
    run_onclass_command()
