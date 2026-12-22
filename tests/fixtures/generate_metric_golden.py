"""Capture metric goldens from the current tree's implementation.

Run this from a checkout of the refactor baseline, with this repository on ``PYTHONPATH`` so that ``tests``
resolves, and write the output over ``tests/fixtures/metric_golden.json``::

    PYTHONPATH=. python tests/fixtures/generate_metric_golden.py

The fixture is optional to regenerate; it exists so the metric contract survives file moves and rewrites.
"""

import json
import math
import subprocess
import typing as t
from pathlib import Path

from cellarium.cas_benchmark.metrics.f_measure import (
    compute_f_measure_from_cm,
    compute_hierarchical_f_measure_from_cm,
)
from tests._fixtures import LABELS, ONTOLOGY_CACHE
from tests.metric_cases import build_cases, parse_zero_division, serialize_matrix

FIXTURE_PATH = Path(__file__).with_name("metric_golden.json")


def generate() -> dict[str, t.Any]:
    """Return the fixture payload for every case in :func:`tests.metric_cases.build_cases`."""
    cases = []
    for name, cm, token, hierarchical in build_cases():
        zero_division = parse_zero_division(token)
        if hierarchical:
            metrics = compute_hierarchical_f_measure_from_cm(
                cm=cm, label_order=LABELS, ontology_cache=ONTOLOGY_CACHE, zero_division=zero_division
            )
        else:
            metrics = compute_f_measure_from_cm(cm=cm, zero_division=zero_division)
        cases.append(
            {
                "name": name,
                "hierarchical": hierarchical,
                "zero_division": token,
                "matrix": serialize_matrix(cm),
                # NaN is encoded as a string so the fixture stays strict JSON.
                "expected": {
                    key: "NaN" if math.isnan(float(value)) else float(value) for key, value in metrics.items()
                },
            }
        )
    return {
        "generated_from": {
            "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "generator": "tests/fixtures/generate_metric_golden.py",
        },
        "cases": cases,
    }


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps(generate(), indent=1, sort_keys=True))
