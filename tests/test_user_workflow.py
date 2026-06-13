from __future__ import annotations

import io
import json
from pathlib import Path

import pytest


pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("rich")
pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")

import numpy as np
import pandas as pd
from rich.console import Console

from autostats_agent.config import Settings, get_settings as real_get_settings
from autostats_agent.contracts import LibrarianClaim
from scripts import demo_user_workflow


def _stub_claim() -> LibrarianClaim:
    return LibrarianClaim(
        claim="Bounded deterministic model comparison is supported.",
        decision_rule="Compare regularized linear and nonlinear baselines with conformal intervals.",
        source_ids=[
            "sklearn_ridge_docs",
            "r_glmnet_docs",
            "ridge_hoerl_kennard",
            "mapie_docs",
            "r_conformal_inference_docs",
            "angelopoulos_bates_conformal",
            "statsmodels_regression_diagnostics",
            "white_hc_covariance",
            "r_sandwich_docs",
            "r_lmtest_docs",
        ],
        method_scope="tabular_regression",
        known_limitations="Predictive validation is not causal evidence.",
        confidence_level="high",
        evidence=[],
        rules=[],
    )


class _StubLibrarianAgent:
    def investigate(self, *_args, **_kwargs) -> LibrarianClaim:
        return _stub_claim()


def _custom_settings(tmp_path: Path) -> Settings:
    base = real_get_settings()
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        project_root=base.project_root,
        data_dir=base.data_dir,
        rag_sources_dir=base.rag_sources_dir,
        registry_path=base.registry_path,
        vectorstore_dir=base.vectorstore_dir,
        fallback_index_path=base.fallback_index_path,
        reports_dir=reports_dir,
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        retrieval_top_k=base.retrieval_top_k,
        random_seed=base.random_seed,
    )


def _write_dataset(path: Path) -> None:
    rng = np.random.default_rng(24)
    rows = 140
    x1 = rng.normal(size=rows)
    x2 = 0.93 * x1 + rng.normal(scale=0.15, size=rows)
    category = rng.choice(["a", "b", "c"], size=rows)
    noise_scale = np.where(x1 > 0, 2.4, 0.2)
    target = 5.0 + 2.1 * x1 - 1.6 * x2 + 0.4 * (category == "b") + rng.normal(scale=noise_scale)
    frame = pd.DataFrame(
        {
            "row_id": [f"row-{index}" for index in range(rows)],
            "event_date": pd.date_range("2026-01-01", periods=rows, freq="D").astype(str),
            "x_signal": x1,
            "x_collinear": x2,
            "segment": category,
            "target": target,
        }
    )
    frame.to_csv(path, index=False)


def test_user_workflow_writes_strict_markdown_summary(tmp_path, monkeypatch) -> None:
    dataset_path = tmp_path / "workflow_dataset.csv"
    _write_dataset(dataset_path)
    monkeypatch.setattr(demo_user_workflow, "get_settings", lambda: _custom_settings(tmp_path))
    monkeypatch.setattr(demo_user_workflow, "LibrarianAgent", _StubLibrarianAgent)

    result = demo_user_workflow.run_user_workflow(
        request="Compare regression models and generate 90 percent prediction intervals for target.",
        dataset_path=str(dataset_path),
        target="target",
        llm_provider="deterministic",
        retrieval_backend="chroma",
    )

    summary_text = Path(result["paths"]["summary"]).read_text(encoding="utf-8")
    diagnostics = json.loads(Path(result["paths"]["diagnostics"]).read_text(encoding="utf-8"))
    evidence = json.loads(Path(result["paths"]["evidence"]).read_text(encoding="utf-8"))

    assert result["workflow_ready"] is True
    assert summary_text.startswith("# AutoStats-Agent User Workflow Summary")
    assert "## 1. Methodological Recommendation" in summary_text
    assert "## 2. Binary Software Mapping: Python vs R" in summary_text
    assert "## 3. Limitations & Forbidden Claims" in summary_text
    assert "### Evidence Cards" in summary_text
    assert "Provenance summary:" in summary_text
    assert "mapie.regression.MapieRegressor" in summary_text
    assert "Do not treat predictive performance as causal evidence." in summary_text
    assert diagnostics["workflow_path"] == "generalized_regression_dataset"
    assert evidence["evidence_cards"]
    assert evidence["evidence_cards"][0]["provenance_summary"]


def test_user_workflow_blocks_missing_target_with_structured_clarifications(tmp_path, monkeypatch) -> None:
    dataset_path = tmp_path / "missing_target.csv"
    pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}).to_csv(dataset_path, index=False)
    monkeypatch.setattr(demo_user_workflow, "get_settings", lambda: _custom_settings(tmp_path))
    monkeypatch.setattr(demo_user_workflow, "LibrarianAgent", _StubLibrarianAgent)

    result = demo_user_workflow.run_user_workflow(
        request="Predict target with 90 percent prediction intervals.",
        dataset_path=str(dataset_path),
        target="target",
        llm_provider="deterministic",
        retrieval_backend="chroma",
    )

    clarification_payload = json.loads(Path(result["paths"]["clarification_questions"]).read_text(encoding="utf-8"))
    assert result["workflow_ready"] is False
    assert clarification_payload["clarification_items"][0]["field"] == "target"
    assert clarification_payload["workflow_ready"] is False


def test_user_workflow_accepts_custom_reports_dir(tmp_path, monkeypatch) -> None:
    dataset_path = tmp_path / "missing_target.csv"
    reports_dir = tmp_path / "isolated_reports"
    pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [4.0, 5.0, 6.0]}).to_csv(dataset_path, index=False)
    monkeypatch.setattr(demo_user_workflow, "get_settings", lambda: _custom_settings(tmp_path))
    monkeypatch.setattr(demo_user_workflow, "LibrarianAgent", _StubLibrarianAgent)

    result = demo_user_workflow.run_user_workflow(
        request="Predict target with 90 percent prediction intervals.",
        dataset_path=str(dataset_path),
        target="target",
        llm_provider="deterministic",
        retrieval_backend="chroma",
        reports_dir=reports_dir,
    )

    assert result["workflow_ready"] is False
    assert Path(result["paths"]["workflow_spec"]).parent == reports_dir
    assert (reports_dir / "user_workflow_clarification_questions.json").exists()


def test_render_workflow_console_outputs_schema_and_leaderboard(tmp_path, monkeypatch) -> None:
    dataset_path = tmp_path / "render_dataset.csv"
    _write_dataset(dataset_path)
    monkeypatch.setattr(demo_user_workflow, "get_settings", lambda: _custom_settings(tmp_path))
    monkeypatch.setattr(demo_user_workflow, "LibrarianAgent", _StubLibrarianAgent)

    result = demo_user_workflow.run_user_workflow(
        request="Compare regression models and generate 90 percent prediction intervals for target.",
        dataset_path=str(dataset_path),
        target="target",
        llm_provider="deterministic",
        retrieval_backend="chroma",
    )

    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=160, color_system=None)
    demo_user_workflow.render_workflow_console(result, console=console)
    output = buffer.getvalue()

    assert "AutoStats-Agent Workflow" in output
    assert "Dataset Schema" in output
    assert "Model Leaderboard" in output


def test_workflow_ollama_timeout_defaults_to_local_override() -> None:
    default_timeout = demo_user_workflow._effective_provider_timeout_seconds("ollama", None)
    explicit_timeout = demo_user_workflow._effective_provider_timeout_seconds("ollama", 42.0)
    hosted_default = demo_user_workflow._effective_provider_timeout_seconds("anthropic", None)
    client = demo_user_workflow._llm_client_for("ollama", model="gemma3:12b", timeout_seconds=None)

    assert default_timeout == demo_user_workflow.DEFAULT_WORKFLOW_OLLAMA_TIMEOUT_SECONDS
    assert explicit_timeout == 42.0
    assert hosted_default is None
    assert client is not None
    assert client.timeout_seconds == demo_user_workflow.DEFAULT_WORKFLOW_OLLAMA_TIMEOUT_SECONDS
