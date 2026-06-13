from __future__ import annotations

import json
from pathlib import Path

import pytest


pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")

from autostats_agent.orchestration.graph import run_synthetic_workflow


def test_synthetic_workflow_generates_artifacts() -> None:
    result = run_synthetic_workflow(n_samples=520, random_seed=42, timeout_seconds=180)
    for key in ["metrics_path", "validator_report_path", "summary_path"]:
        assert Path(result[key]).exists()

    metrics = json.loads(Path(result["metrics_path"]).read_text(encoding="utf-8"))
    validator = json.loads(Path(result["validator_report_path"]).read_text(encoding="utf-8"))

    assert metrics["diagnostics"]["max_vif"] > 10
    assert metrics["diagnostics"]["breusch_pagan_pvalue"] < 0.05
    assert "leakage_proxy" in metrics["diagnostics"]["leakage_features_detected"]
    assert validator["approved"] is True
    assert validator["blocked_recommendations"]
