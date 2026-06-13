"""Classification diagnostics placeholder for future MVP expansion."""

from __future__ import annotations


def probability_calibration_required(context: dict) -> bool:
    """Return True when probabilities are used for decisions or reporting."""

    return bool(context.get("uses_probabilities") or context.get("requires_risk_scores"))
