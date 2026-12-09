# cellarium-cas-benchmark

Benchmarking of [Cellarium CAS](https://github.com/cellarium-ai/cellarium-cas) and comparator
cell-type annotation tools (Azimuth, Pan-Human Azimuth, scTab, SCimilarity, OnClass) against a
labelled reference. Metrics: flat and hierarchical (Cell Ontology-aware) F-measure.

This package depends on `cellarium-cas` (annotate output format, Cell Ontology cache).

## Install

```bash
pip install cellarium-cas-benchmark
```

## Use

```bash
cellarium-cas annotate --input-path labelled.h5ad --output-dir ./run_a \
    --cas-api-token $CAS_API_TOKEN --infer-labels --save-ontology-resource

cellarium-cas-benchmark all --annotate-dirs ./runs --output-dir ./benchmark_results ...
```

See [`docs/benchmarking.rst`](docs/benchmarking.rst) for the full pipeline and output columns, and
`cellarium/cas_benchmark/comparators/<tool>/README.rst` for how to run each comparator
(each has a `Dockerfile`; build with the comparator directory as context).

## Develop

```bash
pip install -e ".[test]"
pytest tests
```
