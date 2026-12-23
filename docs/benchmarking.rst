:tocdepth: 3

Benchmarking
############

The ``cellarium-cas`` package ships benchmarking modules that let you evaluate
annotation quality against a labelled reference dataset.  Two metric families are
supported:

* **F-measure** — standard precision, recall, and F1 computed from a flat confusion
  matrix.  Micro metrics treat the problem globally; macro metrics average F1 across
  classes with nonzero support.
* **Hierarchical F-measure** — hierarchical precision, recall, and F1 following the
  Kiritchenko et al. approach.  Predictions are evaluated using ontology ancestor sets
  rather than exact label matches, so partial credit is awarded for predictions that
  are close in the Cell Ontology tree.

The CLI writes one ``cm_raw_k{n}/`` directory per k value (1 … ``--f-measure-top-k``).
Hierarchical F-measure always uses ``cm_raw_k1/`` (top-1 predictions).  Flat F-measure
computes metrics for every k and stores them in a single wide-format CSV with columns
suffixed ``_k{n}`` (e.g. ``f1_micro_k1``, ``f1_micro_k2``).

Prerequisites
+++++++++++++

Clone the repository and install it from source (pulls in ``cellarium-cas``)::

    pip install -e .

Preparing annotate outputs and a manifest
+++++++++++++++++++++++++++++++++++++++++

Run ``cellarium-cas annotate`` with ``--infer-labels`` and ``--save-ontology-resource``
to produce the predictions required for benchmarking::

    cellarium-cas annotate \
        --input-path labelled_dataset.h5ad \
        --output-dir ./run_model_a_sample_1 \
        --cas-api-token $CAS_API_TOKEN \
        --infer-labels \
        --save-ontology-resource

Each annotate output directory must contain ``inferred_labels.csv`` (``cas_cell_type_name_1``
holds the most granular CL term ID). The benchmark reads ground truth from an explicit
``.h5ad`` path in the manifest; it does not read ``metadata.json``.

Write a CSV manifest listing every sample. Required columns are ``annotate_dir``,
``test_file_path``, and ``model_name``. ``sample_id`` is optional and defaults to the
annotate directory's basename. Relative paths resolve against the manifest's directory::

    sample_id,annotate_dir,test_file_path,model_name,dataset_id,donor_id,assay,suspension_type,tissue
    run_a_1,./run_model_a_sample_1,./labelled_dataset.h5ad,model_a,dataset_1,donor_1,10x,cell,tissue_1
    run_b_1,./run_model_b_sample_1,./labelled_dataset.h5ad,model_b,dataset_1,donor_1,10x,cell,tissue_1

Extra manifest columns are preserved as sample metadata and may be used for grouping.
``suspension type`` is accepted as an alias for ``suspension_type``.

The ground-truth ``test_file_path`` column must contain CL ontology term IDs
(e.g. ``"CL:0000540"``) for hierarchical metrics. Use ``cas_cell_type_name_k`` when the
ground-truth column contains CL term IDs; use ``cas_cell_type_label_k`` only if the
ground-truth column and benchmark label universe are human-readable labels too.


Running the full pipeline via CLI
++++++++++++++++++++++++++++++++++

The ``cellarium-cas-benchmark all`` command runs all four pipeline steps in one
call::

    cellarium-cas-benchmark all \
        --manifest      samples.csv \
        --output-dir    ./benchmark_results \
        --gt-label      cell_type_ontology_term_id \
        --inferred-label cas_cell_type_name_1 \
        --ontology-resource ./ontology_resource.json \
        --group-by      model_name \
        --group-by      dataset_id \
        --f-measure-top-k 3

``--group-by`` selects the manifest columns used for grouped metrics. Repeat it to
group by several columns; default is ``model_name``. Grouped output filenames encode the
grouping columns, not their values: ``f_measure_by_model_name_dataset_id.csv``.

``--f-measure-top-k`` computes flat F-measure for every k from 1 to the given value.
All k results appear as separate column sets (suffixed ``_k{n}``) in a single wide-format
CSV — no separate output files per k.


After the command completes, ``benchmark_results/`` contains::

    cm_raw_k1/<sample_id>/           # per-sample sparse confusion matrices (top-1)
    cm_raw_k2/<sample_id>/           # per-sample sparse confusion matrices (top-2)
    ...                              # one directory per k up to --f-measure-top-k
    cm_aggregate_k1/<group_by>/<group>/  # grouped sparse confusion matrices (top-1)
    ...                              # one directory per k and grouping
    cm_raw_k1/<sample_id>/missing_predictions.csv  # only if cells had no prediction
    f_measure_per_sample.csv         # F-measure per manifest sample (wide format)
    f_measure_by_<group_by>.csv      # F-measure per group
    hierarchical_f_measure_per_sample.csv
    hierarchical_f_measure_by_<group_by>.csv

Paired donor bootstrap
++++++++++++++++++++++

Add ``--group-by-list model_name,dataset_id,donor_id --bootstrap`` to ``all``.
Alternatively, extract ``confusion_matrices.tar`` into the workspace and run::

    cellarium-cas-benchmark bootstrap --output-dir ./benchmark_results \
        --ontology-resource ./ontology_resource.json

Use ``--bootstrap-group-by`` to select an existing comma-separated grouping and
``--bootstrap-resample-by`` to identify independent units (default ``dataset_id,donor_id``).
Remaining columns except ``model_name`` define separate reporting strata.
All models in a stratum must cover the same units and test files. Cells without a prediction are
scored as ``__unassigned__``, so every model evaluates every cell and coverage only describes how
often a model abstained.

* ``bootstrap_samples.csv`` lists nonzero unit multiplicities shared across models.
* ``bootstrap_metrics.csv`` contains pooled scores per draw. Row ID zero is the
  original estimate, excluded from inference. Hierarchical scores use top-1 only.
  ``n_cells_total``, ``n_cells_missing`` and ``coverage`` are pooled with the same
  draws, so models that drop cells exhibit lower coverage and are comparable on it.
* ``bootstrap_confidence_intervals.csv`` reports individual percentile intervals.
* ``bootstrap_pairwise_comparisons.csv`` reports model A minus B, paired percentile
  intervals and simultaneous centered max-|t| intervals across all pairs within
  each metric and stratum. One unit yields no uncertainty bounds.

Defaults: ``--bootstrap-n-resamples 10000``, ``--bootstrap-seed 42``,
``--bootstrap-confidence-level 0.95``. Dataset IDs distinguish donors, not strata;
use harmonized IDs instead when the same person appears in multiple datasets.

Running steps individually
+++++++++++++++++++++++++++

The pipeline can also be run step by step, which is useful when you want to
re-compute only the metric CSVs after adding new runs::

    # Step 1 — build per-sample confusion matrices
    cellarium-cas-benchmark confusion-matrix \
        --manifest      samples.csv \
        --output-dir    ./benchmark_results \
        --gt-label      cell_type_ontology_term_id \
        --inferred-label cas_cell_type_name_1 \
        --ontology-resource ./ontology_resource.json \
        --f-measure-top-k 3

    # Step 2 — aggregate by selected columns
    cellarium-cas-benchmark aggregate \
        --manifest samples.csv \
        --output-dir ./benchmark_results \
        --group-by model_name

    # Step 3 — F-measure CSVs
    cellarium-cas-benchmark f-measure \
        --manifest samples.csv \
        --output-dir ./benchmark_results \
        --group-by model_name

    # Step 4 — hierarchical F-measure CSVs
    cellarium-cas-benchmark hierarchical \
        --manifest samples.csv \
        --output-dir ./benchmark_results \
        --ontology-resource ./ontology_resource.json \
        --group-by model_name

Omit ``--group-by`` on ``f-measure`` or ``hierarchical`` to compute per-sample metrics only.
Provide ``--group-by`` to compute grouped metrics only. Run both commands to get both outputs.

Output columns
++++++++++++++

**f_measure_per_sample.csv** and **f_measure_by_<group_by>.csv**:

Metric columns are repeated for each k value and suffixed with ``_k{n}`` (e.g.
``tp_k1``, ``f1_micro_k2``). Identity columns have no suffix: per-sample rows carry
the manifest's non-path columns; grouped rows carry the selected grouping columns and
``n_samples``.

.. list-table::
   :header-rows: 1

   * - Column
     - Description
   * - Manifest identity columns
     - Per-sample rows carry ``sample_id``, ``model_name``, and any other non-path manifest columns.
       Grouped rows carry the columns named in ``--group-by``.
   * - ``n_samples``
     - Number of manifest samples aggregated into a group (grouped rows only).
   * - ``n_cells_total`` / ``n_cells_missing`` / ``coverage``
     - Cells in the sample or group, cells whose ``--inferred-label`` was empty and were scored as
       ``__unassigned__``, and the share that got a real prediction. Present in per-sample, grouped,
       hierarchical and bootstrap reports.
   * - ``tp_k{n}``
     - Global true positives (trace of the confusion matrix) for top-k hit predictions.
   * - ``fp_k{n}``
     - Global false positives (total − trace).
   * - ``fn_k{n}``
     - Global false negatives (total − trace).
   * - ``precision_micro_k{n}``
     - Micro precision (= accuracy for single-label multiclass).
   * - ``recall_micro_k{n}``
     - Micro recall.
   * - ``f1_micro_k{n}``
     - Micro F1.
   * - ``f1_macro_k{n}``
     - Macro F1 averaged over classes with nonzero support.
   * - ``precision_macro_k{n}``
     - Macro precision averaged over classes with nonzero support.
   * - ``recall_macro_k{n}``
     - Macro recall averaged over classes with nonzero support.
   * - ``precision_weighted_k{n}``
     - Support-weighted precision (weighted by per-class true support).
   * - ``recall_weighted_k{n}``
     - Support-weighted recall.
   * - ``f1_weighted_k{n}``
     - Support-weighted F1.

**hierarchical_f_measure_per_sample.csv** and **hierarchical_f_measure_by_<group_by>.csv**:

.. list-table::
   :header-rows: 1

   * - Column
     - Description
   * - ``n_cells_total`` / ``n_cells_missing`` / ``coverage``
     - Same coverage columns as the standard reports.
   * - ``h_tp``
     - Global hierarchical true positives.
   * - ``h_fp``
     - Global hierarchical false positives.
   * - ``h_fn``
     - Global hierarchical false negatives.
   * - ``h_precision_micro``
     - Micro hierarchical precision.
   * - ``h_recall_micro``
     - Micro hierarchical recall.
   * - ``h_f1_micro``
     - Micro hierarchical F1.
   * - ``h_f1_macro``
     - Macro hierarchical F1 (per-class, averaged over true classes with nonzero support).
   * - ``h_precision_macro``
     - Macro hierarchical precision (per-node, averaged over nodes with nonzero true support).
   * - ``h_recall_macro``
     - Macro hierarchical recall (per-node, averaged over nodes with nonzero true support).
   * - ``h_precision_weighted``
     - Support-weighted hierarchical precision (weighted by per-node hierarchical true support).
   * - ``h_recall_weighted``
     - Support-weighted hierarchical recall.
   * - ``h_f1_weighted``
     - Support-weighted hierarchical F1.

Using the Python API directly
++++++++++++++++++++++++++++++

Low-level functions operate on arrays and confusion matrices::

    import scipy.sparse
    from cellarium.cas_benchmark import (
        build_confusion_matrix,
        compute_f_measure_from_cm,
        compute_hierarchical_f_measure_from_cm,
    )
    from cellarium.cas.postprocessing.cell_ontology.cell_ontology_cache import CellOntologyCache

    # Load ontology cache (provides ancestor mapping)
    import json
    with open("ontology_resource.json") as f:
        resource = json.load(f)
    cache = CellOntologyCache(resource)

    # Build a confusion matrix from label lists
    label_order = resource["cl_names"]
    cm = build_confusion_matrix(y_true, y_pred, label_order)

    # Standard F-measure
    f_metrics = compute_f_measure_from_cm(cm)

    # Hierarchical F-measure
    h_metrics = compute_hierarchical_f_measure_from_cm(
        cm, label_order, cache
    )

The high-level pipeline functions mirror the CLI steps and take a validated manifest::

    from cellarium.cas_benchmark.io import load_manifest
    from cellarium.cas_benchmark.pipeline import (
        run_confusion_matrix_step,
        run_aggregate_step,
        run_f_measure_step,
        run_hierarchical_f_measure_step,
    )

    manifest = load_manifest("samples.csv")

    run_confusion_matrix_step(
        manifest=manifest,
        output_dir="./bench",
        ontology_resource_path="./ontology_resource.json",
        gt_label="cell_type_ontology_term_id",
        inferred_label="cas_cell_type_name_1",
    )
    run_aggregate_step(manifest=manifest, output_dir="./bench", group_by=("model_name", "dataset_id"))
    run_f_measure_step(manifest=manifest, output_dir="./bench", group_by=())
    run_f_measure_step(manifest=manifest, output_dir="./bench", group_by=("model_name", "dataset_id"))
    run_hierarchical_f_measure_step(
        manifest=manifest,
        output_dir="./bench",
        ontology_resource_path="./ontology_resource.json",
        group_by=(),
    )
    run_hierarchical_f_measure_step(
        manifest=manifest,
        output_dir="./bench",
        ontology_resource_path="./ontology_resource.json",
        group_by=("model_name", "dataset_id"),
    )

For parallel workers, call the manager entry points with a manifest path. ``run_aggregate`` computes all groups for
one grouping criterion. ``run_report_metrics`` computes all metric types for per-sample rows when ``group_by`` is
empty, or for groups otherwise. Flat and hierarchical metrics are always written::

    from cellarium.cas_benchmark.pipeline import (
        run_aggregate,
        run_build_cms,
        run_report_metrics,
    )

    run_build_cms(
        "samples.csv",
        "./bench",
        "./ontology_resource.json",
        gt_label="cell_type_ontology_term_id",
        inferred_label="cas_cell_type_name_1",
    )
    run_aggregate("samples.csv", "./bench", group_by=("model_name",))
    run_report_metrics(
        "samples.csv",
        "./bench",
        group_by=(),
        ontology_resource_path="./ontology_resource.json",
    )
    run_report_metrics(
        "samples.csv",
        "./bench",
        group_by=("model_name",),
        ontology_resource_path="./ontology_resource.json",
    )

``run_build_cms`` and ``run_confusion_matrix_step`` process samples in parallel with
``ProcessPoolExecutor``. By default they use one process per available CPU core, capped at
the number of samples. Pass ``max_workers=...`` to override the default.

Aggregating custom groups
+++++++++++++++++++++++++

Grouping is a manifest query, not a separate filesystem convention. Pass any non-path manifest
columns to ``--group-by`` or ``group_by=``. Each grouping recomputes aggregates from the raw
per-sample matrices::

    run_aggregate_step(manifest=manifest, output_dir="./bench", group_by=("assay", "tissue"))
    run_f_measure_step(manifest=manifest, output_dir="./bench", group_by=("assay", "tissue"))
    run_hierarchical_f_measure_step(
        manifest=manifest,
        output_dir="./bench",
        ontology_resource_path="./ontology_resource.json",
        group_by=("assay", "tissue"),
    )

This writes ``f_measure_by_assay__tissue.csv`` and
``hierarchical_f_measure_by_assay__tissue.csv``, with one row per observed assay/tissue
combination. Grouping by ``sample_id`` or path columns is rejected; use the per-sample CSV
for that.

Comparator integrations
+++++++++++++++++++++++

Third-party cell-type annotation tools are integrated as **comparators** under
``cellarium.cas_benchmark.comparators``.  Each comparator ships a Docker image that
annotates ``.h5ad`` inputs and host helpers that convert the annotations into the four
files ``cellarium-cas-benchmark`` expects.  Both comparators share the
``ontology_response.json`` builder in
``cellarium.cas_benchmark.comparators.shared.cas_labels``.

Azimuth
~~~~~~~

The ``cellarium.cas_benchmark.comparators.azimuth`` helpers convert Azimuth
annotation outputs into CAS-compatible annotate directories so they can be evaluated
with the same pipeline.  See
``cellarium.cas_benchmark.comparators.azimuth.helpers.azimuth_to_cas_annotation``
for usage.

**Important:** when ``level_specs`` is auto-detected, Azimuth levels are ordered
**most granular first** (rank 1 = finest level), matching CAS convention.  If you
pass explicit ``level_specs``, list them most-granular first.

scTab
~~~~~

The ``cellarium.cas_benchmark.comparators.sctab`` helpers convert scTab top-k
predictions (a 164-class cross-tissue classifier) into CAS-compatible annotate
directories.  See
``cellarium.cas_benchmark.comparators.sctab.helpers.sctab_to_cas_annotation`` for
usage.  Each scTab model type forms its own benchmark group via ``model_name``:
``sctab_tabnet``, ``sctab_mlp``, or ``sctab_linear``.
