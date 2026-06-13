from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from autostats_agent.api import server
from autostats_agent.config import Settings, get_settings as real_get_settings


def _custom_settings(tmp_path: Path) -> Settings:
    base = real_get_settings()
    project_root = tmp_path
    data_dir = project_root / "data"
    reports_dir = project_root / "reports"
    vectorstore_dir = project_root / "vectorstore"
    rag_sources_dir = project_root / "rag_sources"
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    vectorstore_dir.mkdir(parents=True, exist_ok=True)
    rag_sources_dir.mkdir(parents=True, exist_ok=True)
    return Settings(
        project_root=project_root,
        data_dir=data_dir,
        rag_sources_dir=rag_sources_dir,
        registry_path=project_root / "registry.jsonl",
        vectorstore_dir=vectorstore_dir,
        fallback_index_path=project_root / "fallback_index.jsonl",
        reports_dir=reports_dir,
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        retrieval_top_k=base.retrieval_top_k,
        random_seed=base.random_seed,
        default_llm_provider=base.default_llm_provider,
        default_retrieval_backend=base.default_retrieval_backend,
        default_target_coverage=base.default_target_coverage,
    )


def _write_artifact(path: Path, content: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return str(path)


def _workflow_result(settings: Settings, *, answer_text: str, workflow_ready: bool = True) -> dict:
    reports_dir = settings.reports_dir
    final_answer_source = "llm_validated" if workflow_ready else "workflow_not_ready"
    answer_validation_status = "llm_draft_accepted" if workflow_ready else "workflow_not_ready"
    return {
        "paths": {
            "model_recommendation_report_json": _write_artifact(
                reports_dir / "model_recommendation_report.json",
                json.dumps({"family": "regularized_linear_models"}),
            ),
            "model_recommendation_report_md": _write_artifact(
                reports_dir / "model_recommendation_report.md",
                "# Recommendation\n\nUse ridge regression.",
            ),
            "final_natural_language_answer": _write_artifact(
                reports_dir / "final_natural_language_answer.md",
                answer_text,
            ),
            "final_natural_language_answer_metadata": _write_artifact(
                reports_dir / "final_natural_language_answer_metadata.json",
                json.dumps({"provider": "ollama", "requested_model": "gemma3:12b", "used_model": "gemma3:12b"}),
            ),
            "validator_report": _write_artifact(
                reports_dir / "user_workflow_validator_report.json",
                json.dumps({"approved": workflow_ready}),
            ),
            "evidence": _write_artifact(
                reports_dir / "user_workflow_evidence.json",
                json.dumps({"source_ids": ["ridge_docs"]}),
            ),
            "diagnostics": _write_artifact(
                reports_dir / "user_workflow_diagnostics.json",
                json.dumps({"workflow_ready": workflow_ready}),
            ),
        },
        "workflow_spec": {
            "missing_information": [] if workflow_ready else ["target"],
            "clarification_questions": [] if workflow_ready else ["Which column should be predicted?"],
        },
        "model_recommendation": {
            "primary_model_family": "regularized_linear_models",
            "primary_methods": ["ridge_regression"],
            "missing_information": [] if workflow_ready else ["target"],
            "clarification_questions": [] if workflow_ready else ["Which column should be predicted?"],
        },
        "diagnostics": {
            "workflow_ready": workflow_ready,
            "target": "target" if workflow_ready else None,
            "recommendation": "ridge" if workflow_ready else None,
            "recommendation_reason": "Ridge won the held-out comparison under severe multicollinearity." if workflow_ready else None,
            "models": {
                "ridge": {
                    "test_rmse": 4.782,
                    "test_r2": 0.859,
                    "target_coverage": 0.9,
                    "empirical_coverage": 0.91,
                    "average_interval_width": 5.23,
                }
            }
            if workflow_ready
            else {},
            "retrieval_backend": {
                "requested_backend": "chroma",
                "used_backend": "chroma",
                "fallback_used": False,
                "fallback_reason": None,
            },
        },
        "validator_report": {"approved": workflow_ready},
        "evidence": {
            "top_evidence": [
                {
                    "source_id": "ridge_docs",
                    "title": "Ridge regression documentation",
                    "score": 0.98,
                    "evidence_status": "grounded",
                }
            ]
        },
        "final_answer_metadata": {
            "generation_mode": "ollama",
            "provider": "ollama",
            "requested_model": "gemma3:12b",
            "used_model": "gemma3:12b",
            "final_answer_source": final_answer_source,
            "final_answer_presented": workflow_ready,
            "answer_validation_status": answer_validation_status,
            "llm_repair_loop_used": False,
            "llm_attempt_count": 1 if workflow_ready else 0,
            "llm_attempts": [
                {
                    "attempt": 1,
                    "status": "accepted",
                    "unsupported_claims_detected": [],
                    "validator_feedback": [],
                }
            ]
            if workflow_ready
            else [],
            "user_visible_message": None,
        },
    }


def test_api_recommend_returns_natural_language_answer_and_artifacts(tmp_path, monkeypatch) -> None:
    settings = _custom_settings(tmp_path)
    captured: dict[str, str | float] = {}

    def fake_run_api_workflow(**kwargs):
        captured.update(kwargs)
        return _workflow_result(settings, answer_text="Use ridge regression with conformal intervals for this dataset.")

    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server, "run_api_workflow", fake_run_api_workflow)

    client = TestClient(server.app)
    response = client.post(
        "/api/recommend",
        data={
            "target": "target",
            "question": "Recommend a predictive workflow for this dataset.",
            "target_coverage": "0.9",
            "llm_provider": "ollama",
            "retrieval_backend": "chroma",
        },
        files={"dataset_file": ("demo.csv", b"target,x\n1,2\n", "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()

    assert captured["target"] == "target"
    assert captured["llm_provider"] == "ollama"
    assert captured["retrieval_backend"] == "chroma"
    assert Path(captured["dataset_path"]).exists()
    assert payload["answer_markdown"] == "Use ridge regression with conformal intervals for this dataset."
    assert payload["metadata"]["llm_model_used"] == "gemma3:12b"
    assert payload["metadata"]["retrieval_backend_used"] == "chroma"
    assert payload["metadata"]["final_answer_source"] == "llm_validated"
    assert payload["diagnostics_summary"]["workflow_ready"] is True
    assert payload["execution"]["mode"] == "executed_regression"
    assert payload["execution"]["metrics_available"] is True
    assert payload["execution"]["selected_executor_model"] == "ridge"
    assert payload["execution"]["test_rmse"] == 4.782
    assert payload["execution"]["test_r2"] == 0.859
    assert payload["execution"]["average_interval_width"] == 5.23
    assert payload["artifact_paths"]["recommendation_json"] == "reports/model_recommendation_report.json"
    assert payload["artifact_downloads"]["recommendation_json"] == "/api/artifact?path=reports/model_recommendation_report.json"
    assert payload["evidence_sources"][0]["source_id"] == "ridge_docs"


def test_api_recommend_rewrites_internal_blocker_codes_to_plain_language(tmp_path, monkeypatch) -> None:
    settings = _custom_settings(tmp_path)

    def fake_run_api_workflow(**_kwargs):
        return _workflow_result(
            settings,
            answer_text="workflow_not_ready: target missing",
            workflow_ready=False,
        )

    monkeypatch.setattr(server, "get_settings", lambda: settings)
    monkeypatch.setattr(server, "run_api_workflow", fake_run_api_workflow)

    client = TestClient(server.app)
    response = client.post(
        "/api/recommend",
        data={
            "target": "target",
            "question": "Recommend a predictive workflow for this dataset.",
        },
        files={"dataset_file": ("demo.csv", b"target,x\n1,2\n", "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert "workflow_not_ready" not in payload["answer_markdown"]
    assert "target column" in payload["answer_markdown"]
    assert "Which column should be predicted?" in payload["answer_markdown"]
    assert payload["metadata"]["final_answer_source"] == "workflow_not_ready"
    assert payload["execution"]["mode"] == "recommendation_only"
    assert payload["execution"]["metrics_available"] is False
    assert "clarification" in payload["execution"]["metrics_reason"].lower()


def test_artifact_endpoint_only_serves_report_files(tmp_path, monkeypatch) -> None:
    settings = _custom_settings(tmp_path)
    allowed_path = settings.reports_dir / "example.json"
    allowed_path.write_text("{}", encoding="utf-8")
    outside_path = settings.project_root / "secret.txt"
    outside_path.write_text("nope", encoding="utf-8")

    monkeypatch.setattr(server, "get_settings", lambda: settings)

    client = TestClient(server.app)
    allowed_response = client.get("/api/artifact", params={"path": "reports/example.json"})
    denied_response = client.get("/api/artifact", params={"path": "secret.txt"})

    assert allowed_response.status_code == 200
    assert allowed_response.text == "{}"
    assert denied_response.status_code == 403