"""Assert the metric contract captured before the count/scoring refactor."""

import json
from pathlib import Path

import numpy as np
import pytest

from cellarium.cas_benchmark.metrics.counts.flat import flat_counts
from cellarium.cas_benchmark.metrics.f_measure import (
    compute_f_measure_from_cm,
    compute_hierarchical_f_measure_from_cm,
)
from tests._fixtures import LABELS, ONTOLOGY_CACHE
from tests.metric_cases import deserialize_matrix, parse_zero_division

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "metric_golden.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text())
CASES = FIXTURE["cases"]
CASE_IDS = [case["name"] for case in CASES]


def _compute(case: dict) -> dict[str, float]:
    cm = deserialize_matrix(case["matrix"])
    zero_division = parse_zero_division(case["zero_division"])
    if case["hierarchical"]:
        return compute_hierarchical_f_measure_from_cm(
            cm=cm, label_order=LABELS, ontology_cache=ONTOLOGY_CACHE, zero_division=zero_division
        )
    return compute_f_measure_from_cm(cm=cm, zero_division=zero_division)


@pytest.mark.parametrize(argvalues=CASES, argnames="case", ids=CASE_IDS)
def test_metric_matches_golden(case: dict) -> None:
    """Recompute one case and compare every key and value against the frozen contract."""
    actual = _compute(case)
    assert set(actual) == set(case["expected"]), "Metric keys changed"
    np.testing.assert_allclose(
        actual=[float(actual[key]) for key in case["expected"]],
        desired=[float(value) for value in case["expected"].values()],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_fixture_covers_predicted_only_classes() -> None:
    """Guard the only branch that distinguishes the two macro conventions."""
    cases = {case["name"]: case for case in CASES}
    for suffix in ("flat", "hierarchical"):
        counts = flat_counts(cm=deserialize_matrix(cases[f"predicted_only_label__{suffix}__zd_0.0"]["matrix"]))
        assert ((counts[0] + counts[2] == 0) & (counts[1] > 0)).any(), "No label is predicted but never observed"
