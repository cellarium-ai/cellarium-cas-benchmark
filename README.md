# cellarium-cas-benchmark

Benchmarking of [Cellarium CAS](https://github.com/cellarium-ai/cellarium-cas) and comparator
cell-type annotation tools (Azimuth, Pan-Human Azimuth, CellTypist, scTab, SCimilarity, OnClass) against a
labelled reference. Metrics: flat and hierarchical (Cell Ontology-aware) F-measure.

This package depends on `cellarium-cas` (annotate output format, Cell Ontology cache).

## Install

```bash
git clone https://github.com/cellarium-ai/cellarium-cas-benchmark
cd cellarium-cas-benchmark
pip install -e .   # also installs cellarium-cas
```

## Use

Run `cellarium-cas annotate` for each sample, then write a CSV manifest:

```csv
sample_id,annotate_dir,test_file_path,model_name,dataset_id,donor_id,assay,suspension_type,tissue
run_a_1,./run_a,./labelled.h5ad,model_a,dataset_1,donor_1,10x,cell,tissue_1
```

```bash
cellarium-cas-benchmark all \
    --manifest samples.csv \
    --output-dir ./benchmark_results \
    --gt-label cell_type_ontology_term_id \
    --inferred-label cas_cell_type_name_1 \
    --ontology-resource ./ontology_resource.json \
    --group-by model_name \
    --group-by dataset_id
```

`--group-by` accepts any non-path manifest column. See [`docs/benchmarking.rst`](docs/benchmarking.rst) for the
full pipeline and output columns, and `cellarium/cas_benchmark/comparators/<tool>/README.rst` for how to run each
comparator (each has a `Dockerfile`; build with the comparator directory as context).

## Develop

```bash
pip install -e ".[test]"
pytest tests
```
