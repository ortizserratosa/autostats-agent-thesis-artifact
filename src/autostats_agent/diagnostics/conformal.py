"""Split conformal prediction helpers."""

from __future__ import annotations


def finite_sample_quantile(scores, alpha: float) -> float:
    """Return the split-conformal finite-sample residual quantile."""

    import math
    import numpy as np

    sorted_scores = np.sort(np.asarray(scores, dtype=float))
    n = len(sorted_scores)
    if n == 0:
        raise ValueError("Calibration scores cannot be empty.")
    rank = min(math.ceil((n + 1) * (1 - alpha)), n)
    return float(sorted_scores[rank - 1])


def interval_metrics(y_true, lower, upper) -> dict[str, float]:
    import numpy as np

    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower
    return {
        "empirical_coverage": float(covered.mean()),
        "average_interval_width": float(widths.mean()),
        "median_interval_width": float(np.median(widths)),
        "min_interval_width": float(widths.min()),
        "max_interval_width": float(widths.max()),
    }
