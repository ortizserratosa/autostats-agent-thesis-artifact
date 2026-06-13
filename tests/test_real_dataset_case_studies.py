from __future__ import annotations

from scripts.run_real_dataset_case_studies import (
    build_real_case_studies_payload,
    provider_comparison,
    render_case_studies_markdown,
    retrieval_comparison,
    select_real_datasets,
)


def test_select_real_datasets_filters_by_id() -> None:
    datasets = [
        {"dataset_id": "california_housing"},
        {"dataset_id": "bike_sharing_day"},
    ]

    selected = select_real_datasets(datasets, ["bike_sharing_day"])

    assert selected == [{"dataset_id": "bike_sharing_day"}]


def test_real_case_study_markdown_includes_required_sections() -> None:
    payload = build_real_case_studies_payload(
        datasets=[
            {
                "dataset_id": "california_housing",
                "source": "scikit-learn",
                "source_url": "https://example.test",
                "license_or_usage_note": "usage note",
                "target": "med_house_value_100k",
                "rows": 20640,
                "columns": 9,
                "usefulness": "clean real benchmark",
            }
        ],
        configs=[{"config_id": "A_chroma_ollama", "llm_provider": "ollama", "retrieval_backend": "chroma"}],
        rows=[
            {
                "dataset_id": "california_housing",
                "config_id": "A_chroma_ollama",
                "llm_provider_requested": "ollama",
                "retrieval_backend_requested": "chroma",
                "retrieval_backend_used": "chroma",
                "retrieval_fallback_used": False,
                "provider_status": "provider_success",
                "final_answer_source": "llm_validated",
                "repair_loop_used": False,
                "latency_seconds": 12.3,
                "selected_executor_model": "hist_gradient_boosting",
                "model_advisor_primary_family": "regularized_linear_models",
                "test_rmse": 0.42,
                "test_r2": 0.81,
                "empirical_conformal_coverage": 0.91,
                "average_interval_width": 1.2,
                "warnings": [],
                "qualitative_assessment": "Validated answer produced.",
            }
        ],
        total_rows=1,
        provider_timeout_seconds=60.0,
        run_complete=True,
    )

    markdown = render_case_studies_markdown(payload)

    assert "Real Dataset Case Studies" in markdown
    assert "Dataset Summaries" in markdown
    assert "Predictive Results" in markdown
    assert "california_housing" in markdown
    assert "hist_gradient_boosting" in markdown


def test_provider_and_retrieval_comparisons_count_statuses() -> None:
    rows = [
        {
            "llm_provider_requested": "ollama",
            "provider_status": "provider_success",
            "retrieval_backend_used": "chroma",
            "retrieval_fallback_used": False,
        },
        {
            "llm_provider_requested": "anthropic",
            "provider_status": "provider_timeout",
            "retrieval_backend_requested": "jsonl",
            "retrieval_backend_used": "jsonl_lexical",
            "retrieval_fallback_used": False,
        },
    ]

    assert "provider_success=1" in provider_comparison(rows)
    assert "provider_timeout=1" in provider_comparison(rows)
    assert "direct=1" in retrieval_comparison(rows)
