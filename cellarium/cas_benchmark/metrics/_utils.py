"""Shared arithmetic helpers for F-measure and hierarchical F-measure modules."""


def safe_div(*, numerator: float, denominator: float, zero_division: float) -> float:
    """Divide by a positive denominator or return the fallback.

    :param numerator: Value to divide.
    :param denominator: Divisor.
    :param zero_division: Fallback when the denominator is nonpositive.

    :returns: Quotient or fallback.
    """
    return numerator / denominator if denominator > 0 else zero_division


def safe_f1(*, precision: float, recall: float, zero_division: float) -> float:
    """Compute F1 or return the fallback.

    :param precision: Precision score.
    :param recall: Recall score.
    :param zero_division: Fallback when precision plus recall is nonpositive.

    :returns: F1 score or fallback.
    """
    denom = precision + recall
    return 2.0 * precision * recall / denom if denom > 0 else zero_division
