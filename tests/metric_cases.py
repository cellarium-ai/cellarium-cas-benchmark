"""Confusion-matrix cases shared by the metric golden generator and regression test.

Cases are plain matrices plus a category flag, so this module imports only NumPy and SciPy and can run against
either the current tree or a pre-refactor checkout.
"""

import typing as t

import numpy as np
import scipy.sparse

__all__ = ["build_cases", "deserialize_matrix", "parse_zero_division", "serialize_matrix", "ZERO_DIVISION_TOKENS"]

ZERO_DIVISION_TOKENS = {"0.0": 0.0, "1.0": 1.0, "nan": np.nan}

Case = t.Tuple[str, scipy.sparse.csr_matrix, str, bool]


def serialize_matrix(cm: scipy.sparse.csr_matrix) -> dict[str, t.Any]:
    """Return a JSON-safe COO representation of *cm*."""
    coo = cm.tocoo()
    return {
        "shape": [int(value) for value in cm.shape],
        "rows": [int(value) for value in coo.row],
        "cols": [int(value) for value in coo.col],
        "data": [float(value) for value in coo.data],
    }


def deserialize_matrix(record: dict[str, t.Any]) -> scipy.sparse.csr_matrix:
    """Rebuild a CSR matrix from a serialized record."""
    n_rows, n_cols = record["shape"]
    return scipy.sparse.csr_matrix(
        (np.asarray(record["data"], dtype=float), (record["rows"], record["cols"])),
        shape=(n_rows, n_cols),
    )


def parse_zero_division(token: str) -> float:
    """Map a fixture token back to its ``zero_division`` value."""
    return ZERO_DIVISION_TOKENS[token]


def _matrix(*, entries: t.Sequence[tuple[int, int, float]], n_labels: int = 4) -> scipy.sparse.csr_matrix:
    rows, cols, data = zip(*entries)
    return scipy.sparse.csr_matrix((data, (rows, cols)), shape=(n_labels, n_labels))


def build_cases() -> list[Case]:
    """Return deterministic numeric and fractional cases covering every scoring branch."""
    rng = np.random.default_rng(seed=2026)
    integer = np.zeros((4, 4), dtype=np.int64)
    for row, count in enumerate((40, 25, 15, 5)):
        integer[row, row] += count
    integer[0, 1] += 7
    integer[2, 1] += 4
    integer[1, 3] += 2
    fractional = np.zeros((4, 4), dtype=float)
    for row, count in enumerate((2.5, 1.75, 0.5, 0.25)):
        fractional[row, row] += count
    fractional[0, 1] += 0.75
    fractional[3, 2] += 0.125
    random_integer = rng.integers(low=0, high=25, size=(4, 4))
    random_fractional = rng.random(size=(4, 4)) * 3
    bases: list[tuple[str, scipy.sparse.csr_matrix]] = [
        ("perfect", _matrix(entries=((1, 1, 3), (2, 2, 3), (3, 3, 3)))),
        ("all_wrong", _matrix(entries=((1, 2, 2), (2, 1, 2)))),
        # A label predicted but never observed: the only flat-macro branch that distinguishes conventions.
        ("predicted_only_label", _matrix(entries=((1, 1, 2), (1, 3, 1)))),
        ("truth_only_label", _matrix(entries=((1, 1, 2), (2, 1, 1)))),
        ("empty", scipy.sparse.csr_matrix((4, 4), dtype=np.int64)),
        ("single_cell", _matrix(entries=((3, 2, 1),))),
        ("integer_mixed", _matrix(entries=tuple(zip(*np.nonzero(integer), integer[np.nonzero(integer)])))),
        ("fractional_diagonal", _matrix(entries=((1, 1, 1.5), (2, 2, 0.5)))),
        ("fractional_mixed", _matrix(entries=tuple(zip(*np.nonzero(fractional), fractional[np.nonzero(fractional)])))),
        (
            "random_integer",
            _matrix(entries=tuple(zip(*np.nonzero(random_integer), random_integer[np.nonzero(random_integer)]))),
        ),
        (
            "random_fractional",
            _matrix(
                entries=tuple(zip(*np.nonzero(random_fractional), random_fractional[np.nonzero(random_fractional)]))
            ),
        ),
    ]
    cases: list[Case] = []
    for name, cm in bases:
        tokens = ("0.0", "1.0")
        if name in {"predicted_only_label", "fractional_mixed"}:
            tokens = ("0.0", "1.0", "nan")
        for hierarchical in (False, True):
            for token in tokens:
                cases.append(
                    (f"{name}__{'hierarchical' if hierarchical else 'flat'}__zd_{token}", cm, token, hierarchical)
                )
    return cases
