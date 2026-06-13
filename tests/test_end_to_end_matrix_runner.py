from __future__ import annotations

import json
from pathlib import Path

from scripts.run_end_to_end_workflow_matrix import (
    build_arg_parser,
    build_matrix_payload,
    render_matrix_markdown,
    render_quality_review,
    row_result_labels,
    select_configs,
    select_datasets,
    summarize_workflow_result,
    write_partial_matrix_payload,
)


def test_matrix_row_summarization_extracts_provider_backend_and_artifacts(tmp_path: Path) -> None:
    answer_path = tmp_path / "final_natural_language_answer.md"
    answer_path.write_text(
        "Use RidgeCV with split conformal intervals. The choice is grounded in source evidence and can be implemented in Python or R.",
        encoding="utf-8",
    )
    result = {
        "workflow_ready": True,
        "paths": {"final_natural_language_answer": str(answer_path), "diagnostics": str(tmp_path / "diagnostics.json")},
        "diagnostics": {
            "recommendation": "ridge",
            "recommendation_reason": "Ridge was stable and competitive.",
            "models": {
                "ridge": {
                    "test_rmse": 1.23,
                    "test_r2": 0.91,
                    "target_coverage": 0.9,
                    "empirical_coverage": 0.92,
                    "average_interval_width": 4.5,
                }
            },
            "retrieval_backend": {
                "requested_backend": "chroma",
                "used_backend": "chroma",
                "fallback_used": False,
                "fallback_reason": None,
            },
            "diagnostics": {"high_cardinality_categorical_columns": ["school_name"]},
        },
        "model_recommendation": {
            "primary_model_family": "regularized_linear_models",
            "primary_methods": ["RidgeCV", "ElasticNetCV"],
        },
        "validator_report": {"non_blocking_warnings": ["Review high-cardinality categorical predictors."]},
        "final_answer_metadata": {
            "provider": "ollama",
            "requested_model": "gemma3:12b",
            "used_model": "gemma3:12b",
            "final_answer_source": "llm_validated",
            "answer_validation_status": "llm_draft_accepted",
            "llm_repair_loop_used": False,
            "llm_attempt_count": 1,
            "latency_seconds": 2.5,
            "token_usage": {"total_tokens": 100},
        },
    }

    row = summarize_workflow_result(
        result,
        dataset={"dataset_id": "demo", "path": "data/demo/demo.csv", "target": "target"},
        config={"config_id": "A", "llm_provider": "ollama", "retrieval_backend": "chroma", "role": "test"},
        run_dir=tmp_path,
        elapsed_seconds=3.0,
    )

    assert row["selected_executor_model"] == "ridge"
    assert row["retrieval_backend_used"] == "chroma"
    assert row["final_answer_source"] == "llm_validated"
    assert row["provider_status"] == "provider_success"
    assert row["test_rmse"] == 1.23
    assert row["token_usage"]["total_tokens"] == 100
    assert any("High-cardinality" in warning for warning in row["warnings"])
    assert row["quality_review"]["checks"]["avoids_raw_codes"] is True


def test_matrix_renderers_include_failure_modes_and_quality_rows() -> None:
    rows = [
        {
            "dataset_id": "demo",
            "config_id": "B",
            "status": "completed",
            "llm_provider_requested": "anthropic",
            "selected_executor_model": "ridge",
            "model_advisor_primary_family": "regularized_linear_models",
            "test_rmse": 1.0,
            "test_r2": 0.9,
            "empirical_conformal_coverage": 0.91,
            "average_interval_width": 4.0,
            "retrieval_backend_used": "chroma",
            "provider_status": "key_missing",
            "final_answer_source": "key_missing",
            "latency_seconds": 2.0,
            "provider_unavailable": True,
            "provider_setup_instruction": "Set ANTHROPIC_API_KEY and rerun this matrix cell.",
            "quality_review": {
                "passed": False,
                "checks": {"validated_answer": False},
                "weak_wording_examples": ["Provider unavailable."],
                "improved_wording_examples": ["Set up the provider or use the local product path."],
            },
        }
    ]
    markdown = render_matrix_markdown(
        {
            "generated_at": "2026-05-21T00:00:00",
            "default_ollama_model": "gemma3:12b",
            "anthropic_available": False,
            "rows": rows,
        }
    )
    quality = render_quality_review(rows)

    assert "End-to-End Workflow Matrix" in markdown
    assert "key-missing" in markdown.lower()
    assert "Final Answer Quality Review" in quality
    assert "Provider unavailable" in quality
    assert json.dumps(rows)


def test_matrix_cli_filters_limit_dataset_provider_and_backend() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--datasets",
            "clean_energy",
            "messy_education",
            "--providers",
            "anthropic",
            "--retrieval-backends",
            "jsonl",
            "--provider-timeout-seconds",
            "60",
        ]
    )

    selected_datasets = select_datasets(args.datasets)
    selected_configs = select_configs(
        config_ids=args.configs,
        providers=args.providers,
        retrieval_backends=args.retrieval_backends,
    )

    assert [item["dataset_id"] for item in selected_datasets] == ["clean_energy", "messy_education"]
    assert [item["config_id"] for item in selected_configs] == ["D_jsonl_anthropic"]
    assert args.provider_timeout_seconds == 60.0


def test_partial_matrix_payload_writes_completed_rows(tmp_path: Path) -> None:
    rows = [
        {
            "dataset_id": "clean_energy",
            "config_id": "B_chroma_anthropic",
            "status": "completed",
            "provider_status": "provider_timeout",
            "final_answer_source": "provider_timeout",
            "latency_seconds": 60.0,
        }
    ]
    payload = build_matrix_payload(
        selected_datasets=[{"dataset_id": "clean_energy"}],
        selected_configs=[{"config_id": "B_chroma_anthropic", "llm_provider": "anthropic", "retrieval_backend": "chroma"}],
        rows=rows,
        total_rows=4,
        provider_timeout_seconds=60.0,
        run_complete=False,
    )

    path = write_partial_matrix_payload(tmp_path, payload)
    stored = json.loads(path.read_text(encoding="utf-8"))

    assert path.name == "end_to_end_workflow_matrix.partial.json"
    assert stored["run_complete"] is False
    assert stored["row_count_completed"] == 1
    assert stored["row_count_total"] == 4
    assert stored["rows"][0]["provider_status"] == "provider_timeout"


def test_row_result_labels_mark_provider_timeout_as_failure() -> None:
    result_label, status_label = row_result_labels(
        {
            "status": "completed",
            "provider_status": "provider_timeout",
            "final_answer_source": "provider_timeout",
        }
    )

    assert result_label == "failure"
    assert status_label == "provider_timeout"


def test_matrix_row_summarization_preserves_provider_failure_reason(tmp_path: Path) -> None:
    answer_path = tmp_path / "final_natural_language_answer.md"
    answer_path.write_text(
        "I could not produce a validated natural-language answer because the configured ollama provider timed out before returning a response.",
        encoding="utf-8",
    )
    result = {
        "workflow_ready": True,
        "paths": {"final_natural_language_answer": str(answer_path)},
        "diagnostics": {
            "retrieval_backend": {
                "requested_backend": "chroma",
                "used_backend": "chroma",
                "fallback_used": False,
                "fallback_reason": None,
            }
        },
        "model_recommendation": {},
        "validator_report": {"non_blocking_warnings": []},
        "final_answer_metadata": {
            "provider": "ollama",
            "requested_model": "gemma3:12b",
            "used_model": None,
            "provider_status": "provider_timeout",
            "final_answer_source": "provider_timeout",
            "answer_validation_status": "provider_timeout",
            "error": "Ollama call failed: timed out",
        },
    }

    row = summarize_workflow_result(
        result,
        dataset={"dataset_id": "demo", "path": "data/demo/demo.csv", "target": "target"},
        config={"config_id": "A", "llm_provider": "ollama", "retrieval_backend": "chroma", "role": "test"},
        run_dir=tmp_path,
        elapsed_seconds=3.0,
    )

    assert row["provider_status"] == "provider_timeout"
    assert row["provider_failure_reason"] == "Ollama call failed: timed out"
