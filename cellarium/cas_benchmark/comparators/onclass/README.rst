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

There is no universal pretrained OnClass reference. Choose one checkpoint
explicitly (official prefixes look like ``OnClass_full_<reference>``, for example
``OnClass_full_krasnow_10x``). Checkpoints may emit Cell Ontology IDs (the Krasnow
model) or reference-specific labels (the popV Tabula Sapiens model). CL labels are
checked against the supplied ontology; non-CL labels are passed through unchanged
for the crosswalk. Species and tissue of the reference decide whether coverage
matches your data; mouse or lung references are not universal human models. The published
"full" models are trained on all of their reference data, so benchmark only on
datasets disjoint from the chosen reference.

Inference follows the upstream pretrained-generation and cross-dataset scripts:
ontology refinement on, ``unseen_ratio=-1`` (no unseen-cell quota; unseen types
are still predicted through ontology propagation), no score centering, no batch
correction. Scores are native all-type propagation scores, ranked descending
(ties by model class index); they are not calibrated probabilities. Labels are
the checkpoint's own class labels (CL IDs or reference-specific names).

Inputs: raw counts from ``layers["counts"]``, or, only when that layer is absent,
``X``, so fallback ``X`` must be raw counts. Gene identifiers are matched by exact
uppercased value from ``feature_name``, then ``gene_symbol``, then ``var_names``,
then ``feature_id``; the source with the greatest checkpoint overlap wins, with
earlier sources breaking ties. The ``feature_id``
fallback supports identifier-based checkpoints such as popV (Ensembl IDs), while
symbol-based checkpoints keep their documented precedence. Duplicate identifiers
are summed before ``log1p``. No library-size normalization is applied, matching how
the published checkpoints were generated. Inputs with zero gene overlap fail. The checkpoint ``.npz`` is unpickled by upstream; load trusted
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
        --top-k 4

``--model-path`` is a checkpoint prefix (without extension); ``<prefix>.npz``,
``.index`` and ``.data-*`` must exist. Repeat ``--input-h5ad`` to reuse the loaded
model. Each output directory contains ``onclass_predictions.csv`` (barcode index,
interleaved ``predicted_label_k`` / ``predicted_score_k``) and
``onclass_stats.json`` (gene overlap, fixed protocol flags, artifact SHA-256
hashes, and ``model_name``). The model name is
``onclass_1.3_<checkpoint basename>_refined_noquota``.

Crosswalk
---------

Supply a CSV mapping each OnClass source label to a term in the exact benchmark
``ontology_resource.json`` (identity rows where valid), for example columns
``Annotation_Label``, ``CL_ID``, ``CL_Label``. The source column holds CL IDs for
Krasnow predictions and reference-specific names for popV predictions. There is no
implicit identity fallback, fuzzy matching, or obsolete-ID repair. Source labels
must be unique. A blank target marks an explicitly unmappable label. At rank 1,
it leaves the cell's row in place but blanks all CAS labels, IDs, and scores.
At lower ranks, it blanks only that rank without shifting others. Predicted
labels absent from the crosswalk and predicted nonblank target IDs absent from
the benchmark ontology still fail conversion.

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
        crosswalk_label_col="Annotation_Label",
        crosswalk_cl_id_col="CL_ID",
        crosswalk_cl_label_col="CL_Label",
        ontology_resource_path="/data/ontology_resource.json",
        model_name="<model_name from onclass_stats.json>",
        top_k=4,
    )

Use the host-visible H5AD path in the manifest ``test_file_path`` column; benchmarks reopen it.
The helper writes ``inferred_labels.csv``, ``metadata.json``, ``ontology_response.json`` and
``ontology_resource.json``. Each rank keeps its own target ID and score; repeated target IDs
are not merged. Then run::

    # manifest.csv row
    # onclass_1,/data/onclass_annotate_dir,/data/labelled.h5ad,<model_name>,dataset_1,donor_1,10x,cell,tissue_1

    cellarium-cas-benchmark all \
        --manifest /data/manifest.csv \
        --output-dir /data/benchmark_results \
        --gt-label <ground_truth_obs_column> \
        --inferred-label cas_cell_type_name_1 \
        --ontology-resource /data/ontology_resource.json \
        --group-by model_name \
        --f-measure-top-k 4
