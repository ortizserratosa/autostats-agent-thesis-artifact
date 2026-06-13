from __future__ import annotations

import json
from pathlib import Path

from scripts.demo_conformal_prediction import run_demo


def test_conformal_demo_generates_valid_artifacts() -> None:
    result = run_demo(n_samples=500, random_seed=42, target_coverage=0.9, artifact_prefix="test_conformal_demo")
    for key in ["metrics_path", "intervals_path", "summary_path", "validator_report_path"]:
        assert Path(result[key]).exists()

    metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
    validator = json.loads(Path(result["validator_report_path"]).read_text(encoding="utf-8"))

    assert metrics["calibration_split_exists"] is True
    assert metrics["calibration_disjoint_from_training"] is True
    assert metrics["empirical_coverage_reported"] is True
    assert metrics["exchangeability_assumption_stated"] is True
    assert metrics["average_interval_width"] > 0
    assert 0 <= metrics["empirical_coverage"] <= 1
    assert validator["approved"] is True
    for key in ["metrics_path", "intervals_path", "summary_path", "validator_report_path"]:
        Path(result[key]).unlink(missing_ok=True)
