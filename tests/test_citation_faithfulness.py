from __future__ import annotations

import json
from pathlib import Path

from scripts.evaluate_citation_faithfulness import (
    check_metric_consistency,
    check_provider_backend_transparency,
    check_required_caveats,
    check_unsupported_claims,
    evaluate_faithfulness,
)


def test_metric_consistency_accepts_matching_row_and_artifacts() -> None:
    row = {
        "selected_executor_model": "ridge",
        "test_rmse": 1.2,
        "test_r2": 0.8,
        "target_coverage": 0.9,
        "empirical_conformal_coverage": 0.91,
        "average_interval_width": 4.2,
        "retrieval_backend_requested": "chroma",
        "retrieval_backend_used": "chroma",
        "llm_provider_used": "ollama",
        "final_answer_source": "llm_validated",
        "answer_validation_status": "llm_draft_accepted",
    }
    loaded = {
        "diagnostics": {
            "recommendation": "ridge",
            "models": {
                "ridge": {
                    "test_rmse": 1.2,
                    "test_r2": 0.8,
                    "target_coverage": 0.9,
                    "empirical_coverage": 0.91,
                    "average_interval_width": 4.2,
                }
            },
            "retrieval_backend": {"requested_backend": "chroma", "used_backend": "chroma"},
        },
        "final_natural_language_answer_metadata": {
            "provider": "ollama",
            "final_answer_source": "llm_validated",
            "answer_validation_status": "llm_draft_accepted",
        },
    }

    assert check_metric_consistency(row, loaded, "demo / A") == []


def test_caveat_and_overclaim_checks_flag_clear_issues() -> None:
    loaded = {
        "diagnostics": {
            "diagnostics": {
                "max_vif": 25.0,
                "breusch_pagan_pvalue": 0.01,
                "calibration_size": 20,
            }
        },
        "final_natural_language_answer": "This is the best model and it guarantees conditional coverage.",
    }

    caveats = check_required_caveats(loaded, "demo / A")
    unsupported = check_unsupported_claims(loaded, "demo / A")

    assert any(item["required_caveat"] == "multicollinearity" for item in caveats)
    assert any(item["claim"] == "best_model" for item in unsupported)
    assert any(item["claim"] == "guaranteed" for item in unsupported)


def test_provider_backend_transparency_requires_requested_and_used_fields() -> None:
    row = {
        "llm_provider_requested": "anthropic",
        "llm_provider_used": "anthropic",
        "retrieval_backend_requested": "chroma",
        "retrieval_backend_used": "chroma",
        "retrieval_fallback_used": False,
        "provider_status": "provider_success",
        "advisor_provider_requested": "ollama",
        "advisor_model_requested": "deepseek-r1:32b",
        "writer_provider_requested": "anthropic",
        "writer_model_requested": "claude-sonnet-4-5",
    }

    result = check_provider_backend_transparency({}, {"diagnostics": {}}, "demo / B")
    assert result["passed"] is False

    result = check_provider_backend_transparency(row, {"diagnostics": {}}, "demo / B")
    assert result["passed"] is True


def test_evaluate_faithfulness_reads_matrix_and_artifacts(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "user_workflow_evidence.json").write_text(
        json.dumps({"source_ids": ["sklearn_ridge_docs"], "top_evidence": [{"source_id": "sklearn_ridge_docs"}]}),
        encoding="utf-8",
    )
    (run_dir / "user_workflow_diagnostics.json").write_text(
        json.dumps(
            {
                "recommendation": "ridge",
                "models": {
                    "ridge": {
                        "test_rmse": 1.0,
                        "test_r2": 0.9,
                        "target_coverage": 0.9,
                        "empirical_coverage": 0.92,
                        "average_interval_width": 4.0,
                    }
                },
                "retrieval_backend": {"requested_backend": "chroma", "used_backend": "chroma", "fallback_used": False},
                "diagnostics": {"max_vif": 1.0, "breusch_pagan_pvalue": 0.5, "calibration_size": 20},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "model_recommendation_report.json").write_text(
        json.dumps(
                {
                    "user_intent_profile": {
                        "free_text_intent_summary": "Needs interpretable prediction.",
                        "performance_priority": "medium",
                        "interpretability_priority": "high",
                        "robustness_priority": "medium",
                        "uncertainty_priority": "high",
                        "software_preference": "no_preference",
                        "audience": "mixed",
                        "risk_tolerance": "medium",
                        "requested_outputs": ["model_recommendation", "prediction_intervals"],
                        "constraints_preferences": [],
                        "negative_preferences": [],
                        "ambiguities": [],
                        "extraction_method": "heuristic_fallback",
                    },
                    "recommendation_decision": {
                        "executor_selected_model": "ridge",
                        "advisor_recommended_model": "regularized_linear_models",
                        "executor_leaderboard_summary": [{"model": "ridge", "test_rmse": 1.0}],
                        "rag_evidence_used_for_recommendation": ["sklearn_ridge_docs"],
                        "trade_offs": ["Executor metrics and interpretability point to Ridge."],
                        "why_recommendation_may_differ_from_executor": "The advisor reports the regularized family while the executor selected the Ridge member.",
                        "decision_method": "heuristic_fallback",
                    },
                    "recommendation": {
                        "evidence_source_ids": ["sklearn_ridge_docs"],
                        "python_workflow": {"evidence_source_ids": ["sklearn_ridge_docs"]},
                        "r_workflow": {},
                        "alternatives_considered": [],
                        "user_intent_profile": {
                            "free_text_intent_summary": "Needs interpretable prediction.",
                            "performance_priority": "medium",
                            "interpretability_priority": "high",
                            "robustness_priority": "medium",
                            "uncertainty_priority": "high",
                            "software_preference": "no_preference",
                            "audience": "mixed",
                            "risk_tolerance": "medium",
                            "requested_outputs": ["model_recommendation", "prediction_intervals"],
                            "constraints_preferences": [],
                            "negative_preferences": [],
                            "ambiguities": [],
                        },
                        "recommendation_decision": {
                            "executor_selected_model": "ridge",
                            "advisor_recommended_model": "regularized_linear_models",
                            "executor_leaderboard_summary": [{"model": "ridge", "test_rmse": 1.0}],
                            "rag_evidence_used_for_recommendation": ["sklearn_ridge_docs"],
                            "trade_offs": ["Executor metrics and interpretability point to Ridge."],
                            "why_recommendation_may_differ_from_executor": "The advisor reports the regularized family while the executor selected the Ridge member.",
                            "decision_method": "heuristic_fallback",
                        },
                    },
                    "evidence": {"source_ids": ["sklearn_ridge_docs"]},
                }
        ),
        encoding="utf-8",
    )
    (run_dir / "model_recommendation_report.md").write_text("Evidence: `sklearn_ridge_docs`.", encoding="utf-8")
    (run_dir / "final_natural_language_answer.md").write_text(
        "Use Ridge with split conformal marginal coverage caveats. Evidence used: `sklearn_ridge_docs`.",
        encoding="utf-8",
    )
    (run_dir / "final_natural_language_answer_metadata.json").write_text(
        json.dumps(
            {
                "provider": "ollama",
                "provider_status": "provider_success",
                "final_answer_source": "llm_validated",
                "answer_validation_status": "llm_draft_accepted",
                "advisor_provider_requested": "ollama",
                "advisor_model_requested": "deepseek-r1:32b",
                "writer_provider_requested": "ollama",
                "writer_model_requested": "gemma3:12b",
                "intent_extraction_method": "heuristic_fallback",
                "recommendation_decision_method": "heuristic_fallback",
            }
        ),
        encoding="utf-8",
    )
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "dataset_id": "demo",
                        "config_id": "A",
                        "run_dir": str(run_dir),
                        "selected_executor_model": "ridge",
                        "test_rmse": 1.0,
                        "test_r2": 0.9,
                        "target_coverage": 0.9,
                        "empirical_conformal_coverage": 0.92,
                        "average_interval_width": 4.0,
                        "llm_provider_requested": "ollama",
                        "llm_provider_used": "ollama",
                        "provider_status": "provider_success",
                        "retrieval_backend_requested": "chroma",
                        "retrieval_backend_used": "chroma",
                        "retrieval_fallback_used": False,
                        "advisor_provider_requested": "ollama",
                        "advisor_model_requested": "deepseek-r1:32b",
                        "writer_provider_requested": "ollama",
                        "writer_model_requested": "gemma3:12b",
                        "final_answer_source": "llm_validated",
                        "answer_validation_status": "llm_draft_accepted",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    payload = evaluate_faithfulness([matrix_path])

    assert payload["missing_evidence"] == []
    assert payload["metric_mismatches"] == []
    assert payload["provider_backend_transparency"][0]["passed"] is True
