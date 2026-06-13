from __future__ import annotations

import pytest


pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")

import numpy as np
import pandas as pd

from autostats_agent.contracts import LibrarianClaim
from autostats_agent.orchestration.generalized_workflow import run_generalized_regression_workflow


def _librarian_claim() -> LibrarianClaim:
    return LibrarianClaim(
        claim="Bounded linear and tree baselines are admissible for tabular regression when diagnostics and conformal coverage are reported.",
        decision_rule="Compare regularized linear and nonlinear ensembles deterministically and report diagnostics.",
        source_ids=[
            "islr",
            "ridge_hoerl_kennard",
            "elastic_net_zou_hastie",
            "random_forests_breiman",
            "gbdt_vs_dl_tabular",
            "applied_predictive_modeling",
            "statsmodels_regression_diagnostics",
            "white_hc_covariance",
            "sklearn_lassocv_docs",
            "sklearn_hist_gradient_boosting_docs",
        ],
        method_scope="tabular_regression",
        known_limitations="Predictive comparisons are not causal evidence.",
        confidence_level="high",
        evidence=[],
        rules=[],
    )


def _write_regression_fixture(path) -> None:
    rng = np.random.default_rng(42)
    rows = 180
    x1 = rng.normal(0.0, 1.0, rows)
    x2 = 0.94 * x1 + rng.normal(0.0, 0.12, rows)
    categories = rng.choice(["a", "b", "c"], size=rows, p=[0.45, 0.35, 0.20])
    dates = pd.date_range("2025-01-01", periods=rows, freq="D").astype(str)
    noise_scale = np.where(x1 > 0, 2.8, 0.2)
    y = 4.0 + 2.4 * x1 - 1.8 * x2 + 0.6 * (categories == "b") + rng.normal(0.0, noise_scale)
    frame = pd.DataFrame(
        {
            "row_id": [f"row-{index}" for index in range(rows)],
            "event_date": dates,
            "x_signal": x1,
            "x_collinear": x2,
            "segment": categories,
            "target": y,
        }
    )
    frame.to_csv(path, index=False)


def test_generalized_regression_workflow_evaluates_required_models(tmp_path) -> None:
    dataset_path = tmp_path / "regression_fixture.csv"
    _write_regression_fixture(dataset_path)

    result = run_generalized_regression_workflow(
        dataset_path=str(dataset_path),
        target="target",
        problem_type="regression",
        objectives=["prediction", "conformal_prediction"],
        target_coverage=0.9,
        random_seed=42,
        timeout_seconds=180,
        librarian_claim=_librarian_claim(),
    )

    assert result["workflow_ready"] is True
    models = result["metrics"]["models"]
    assert {"ols", "ridge", "lasso", "random_forest", "hist_gradient_boosting"} <= set(models)
    assert all(0.0 <= metrics["empirical_coverage"] <= 1.0 for metrics in models.values())
    assert all(metrics["average_interval_width"] > 0 for metrics in models.values())
    assert result["metrics"]["diagnostics"]["max_vif"] > 1.0
    assert "breusch_pagan_pvalue" in result["metrics"]["diagnostics"]
    assert result["metrics"]["diagnostics"]["leakage_features_detected"] == []
    assert any(row["selected"] for row in result["metrics"]["leaderboard"])
    assert result["validator_report"] is not None


def test_generalized_regression_workflow_uses_hc3_when_heteroscedasticity_detected(tmp_path) -> None:
    dataset_path = tmp_path / "heteroscedastic_fixture.csv"
    _write_regression_fixture(dataset_path)

    result = run_generalized_regression_workflow(
        dataset_path=str(dataset_path),
        target="target",
        problem_type="regression",
        objectives=["prediction"],
        target_coverage=0.9,
        random_seed=7,
        timeout_seconds=180,
        librarian_claim=_librarian_claim(),
    )

    diagnostics = result["metrics"]["diagnostics"]
    assert diagnostics["breusch_pagan_pvalue"] < 0.05
    assert result["metrics"]["models"]["ols"]["hc3_required"] is True
    assert result["metrics"]["models"]["ols"]["inference_covariance"] == "HC3"


def test_generalized_regression_workflow_halts_for_missing_target(tmp_path) -> None:
    dataset_path = tmp_path / "missing_target.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}).to_csv(dataset_path, index=False)

    result = run_generalized_regression_workflow(
        dataset_path=str(dataset_path),
        target="target",
        problem_type="regression",
        objectives=["prediction"],
        timeout_seconds=180,
        librarian_claim=_librarian_claim(),
    )

    assert result["workflow_ready"] is False
    assert result["metrics"] is None
    assert result["clarifications"][0]["field"] == "target"