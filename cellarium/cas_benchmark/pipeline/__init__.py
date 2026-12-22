"""Manifest-driven benchmark pipeline: composition root and ordered steps.

Public entry points:

- ``run_all_steps`` — full pipeline
- ``run_build_cms`` — one confusion-matrix build worker
- ``run_aggregate`` — one aggregate worker for one grouping criterion
- ``run_report_metrics`` — one report worker for all metric types; empty grouping means per-sample
- ``run_confusion_matrix_step`` — build per-sample confusion matrices
- ``run_aggregate_step`` — aggregate by manifest columns
- ``run_f_measure_step`` — flat F-measure CSV
- ``run_hierarchical_f_measure_step`` — hierarchical F-measure CSV
"""

from cellarium.cas_benchmark.pipeline.manager import (
    run_aggregate,
    run_all_steps,
    run_build_cms,
    run_report_metrics,
)
from cellarium.cas_benchmark.pipeline.steps.aggregate_cms import run_aggregate_step
from cellarium.cas_benchmark.pipeline.steps.bootstrap import run_bootstrap_step
from cellarium.cas_benchmark.pipeline.steps.build_cms import run_confusion_matrix_step
from cellarium.cas_benchmark.pipeline.steps.report_metrics import (
    run_f_measure_step,
    run_hierarchical_f_measure_step,
)

__all__ = [
    "run_all_steps",
    "run_build_cms",
    "run_aggregate",
    "run_report_metrics",
    "run_confusion_matrix_step",
    "run_aggregate_step",
    "run_bootstrap_step",
    "run_f_measure_step",
    "run_hierarchical_f_measure_step",
]
