OnClass Benchmarking
====================

This comparator runs pretrained OnClass ``1.3`` (TensorFlow implementation) and
produces the same four-file annotate directory used by
``cellarium-cas-benchmark all``. Checkpoints and ontology assets are mounted at
runtime, not baked into the image. Training is out of scope.

Directory structure::

    Dockerfile
    run.py                            # H5AD to ranked OnClass predictions
    helpers/
        map_onclass_to_cas_labels.py
        onclass_to_cas_annotation.py

Protocol
--------

There is no universal pretrained OnClass reference. Choose one Cell Ontology
checkpoint explicitly (official prefixes look like ``OnClass_full_<reference>``,
for example ``OnClass_full_krasnow_10x``). Non-CL checkpoints, such as ``allen``,
are rejected. Species and tissue of the reference decide whether coverage matches
your data; mouse or lung references are not universal human models. The published
"full" models are trained on all of their reference data, so benchmark only on
datasets disjoint from the chosen reference.

Inference follows the upstream pretrained-generation and cross-dataset scripts:
ontology refinement on, ``unseen_ratio=-1`` (no unseen-cell quota; unseen types
are still predicted through ontology propagation), no score centering, no batch
correction. Scores are native all-type propagation scores, ranked descending
(ties by model class index); they are not calibrated probabilities. Labels are
the checkpoint's own Cell Ontology IDs.

Inputs: raw counts from ``layers["counts"]``, or, only when that layer is absent,
``X``, so fallback ``X`` must be raw counts. Genes are matched by exact uppercased
symbol from ``feature_name``, then ``gene_symbol``, then ``var_names``; duplicate
symbols are summed before ``log1p``. No library-size normalization is applied,
matching how the published checkpoints were generated. Inputs with zero gene
overlap fail. The checkpoint ``.npz`` is unpickled by upstream; load trusted
checkpoints only. Whole H5ADs are predicted at once; large inputs can exhaust
memory and then fail rather than being subsampled.

Build and run
-------------

Build on an amd64 Docker host::

    docker build --platform linux/amd64 \
        -t run-onclass:local \
        cellarium/cas_benchmark/comparators/onclass

Download the official pretrained-model and ontology archives from
https://onclass.readthedocs.io/en/latest/datasets.html and unpack them. Then::

    docker run --rm --platform linux/amd64 \
        -v /path/to/Pretrained_model:/models:ro \
        -v /path/to/Ontology_data:/ontology:ro \
        -v /path/to/data:/data \
        run-onclass:local \
        --model-path /models/OnClass_full_krasnow_10x \
        --cell-type-network-file /ontology/cl.ontology \
        --cell-type-nlp-emb-file /ontology/cl.ontology.nlp.emb \
        --input-h5ad /data/my_dataset.h5ad \
        --output-dir-template /data/onclass_{stem} \
        --top-k 5

``--model-path`` is a checkpoint prefix (without extension); ``<prefix>.npz``,
``.index`` and ``.data-*`` must exist. Repeat ``--input-h5ad`` to reuse the loaded
model. Each output directory contains ``onclass_predictions.csv`` (barcode index,
interleaved ``predicted_label_k`` / ``predicted_score_k``) and
``onclass_stats.json`` (gene overlap, fixed protocol flags, artifact SHA-256
hashes, and ``model_name``). The model name is
``onclass_1.3_<checkpoint basename>_refined_noquota``.

Crosswalk
---------

Supply a CSV mapping each OnClass source CL ID to a term in the exact benchmark
``ontology_resource.json`` (identity rows where valid), for example columns
``onclass_cl_id``, ``cl_id``, ``cl_label``. There is no implicit identity
fallback, fuzzy matching, or obsolete-ID repair. Source IDs must be unique and
every source and target value must be nonblank.

Convert and benchmark
---------------------

Run conversion from project root::

    from cellarium.cas_benchmark.comparators.onclass.helpers.onclass_to_cas_annotation import (
        onclass_to_cas_annotation,
    )

    onclass_to_cas_annotation(
        predictions_csv_path="/data/onclass_my_dataset/onclass_predictions.csv",
        h5ad_path="/data/my_dataset.h5ad",
        output_dir="/data/onclass_annotate_dir",
        crosswalk_csv_path="/data/onclass_crosswalk.csv",
        crosswalk_label_col="onclass_cl_id",
        crosswalk_cl_id_col="cl_id",
        crosswalk_cl_label_col="cl_label",
        ontology_resource_path="/data/ontology_resource.json",
        model_name="<model_name from onclass_stats.json>",
        top_k=5,
    )

Use the host-visible H5AD path: benchmarks reopen it. The helper writes
``inferred_labels.csv``, ``metadata.json``, ``ontology_response.json`` and
``ontology_resource.json``. Multiple source IDs mapping to one target ID have
their scores summed and reranked over the saved top-k, so trailing ranks can be
empty. Then run::

    cellarium-cas-benchmark all \
        --annotate-dirs /data \
        --output-dir /data/benchmark_results \
        --gt-label <ground_truth_obs_column> \
        --inferred-label cas_cell_type_name_1 \
        --f-measure-top-k 5
