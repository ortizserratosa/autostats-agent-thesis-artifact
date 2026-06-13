from __future__ import annotations

from pathlib import Path

import pytest


pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("statsmodels")

from autostats_agent.config import Settings, get_settings as real_get_settings
from autostats_agent.contracts import LibrarianClaim
from scripts import demo_user_workflow


ROOT = Path(__file__).resolve().parents[1]


def _stub_claim() -> LibrarianClaim:
    return LibrarianClaim(
        claim="Bounded deterministic model comparison is supported.",
        decision_rule="Compare regularized linear and nonlinear baselines with conformal intervals.",
        source_ids=[
            "sklearn_ridge_docs",
            "r_glmnet_docs",
            "mapie_docs",
            "r_conformal_inference_docs",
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
        default_llm_provider=base.default_llm_provider,
        default_retrieval_backend=base.default_retrieval_backend,
        default_target_coverage=base.default_target_coverage,
    )


def test_frontend_handler_accepts_demo_fixture_target_and_writes_artifacts(tmp_path, monkeypatch) -> None:
    import app

    dataset_path = ROOT / "data" / "processed" / "frontend_demo_regression.csv"
    monkeypatch.setattr(demo_user_workflow, "get_settings", lambda: _custom_settings(tmp_path))
    monkeypatch.setattr(demo_user_workflow, "LibrarianAgent", _StubLibrarianAgent)

    result = app.run_frontend_workflow(
        uploaded_file=None,
        dataset_path=str(dataset_path),
        question="Recommend a model and software workflow for predicting target with 90 percent prediction intervals.",
        target="target",
        chat_history=[],
        llm_provider="deterministic",
        retrieval_backend="chroma",
        target_coverage=0.9,
    )

    chat, technical, recommendation, diagnostics, evidence, validator, metadata, paths, json_download, md_download, cleared = result

    assert chat
    assert chat[-1][0].startswith("Recommend a model and software workflow")
    assert "Which column should be used as the prediction target?" not in chat[-1][1]
    assert "workflow_not_ready" not in chat[-1][1]
    assert diagnostics["target"] == "target"
    assert diagnostics["workflow_ready"] is True
    assert diagnostics["retrieval_backend"]["requested_backend"] == "chroma"
    assert recommendation["primary_model_family"] == "regularized_linear_models"
    assert metadata["generation_mode"] == "deterministic"
    assert "### Technical details" in technical
    assert Path(paths["final_natural_language_answer"]).exists()
    assert Path(paths["model_recommendation_report_json"]).exists()
    assert Path(paths["model_recommendation_report_md"]).exists()
    assert json_download is not None and Path(json_download).exists()
    assert md_download is not None and Path(md_download).exists()
    assert evidence["source_ids"]
    assert "approved" in validator
    assert cleared == ""