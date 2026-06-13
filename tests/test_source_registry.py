from __future__ import annotations

from autostats_agent.evidence.source_registry import SourceRegistry


def test_source_registry_schema_and_ingestion_statuses() -> None:
    registry = SourceRegistry()
    summary = registry.summary()
    assert summary["total_sources"] >= 220
    assert summary["validation_errors"] == []
    assert summary["status_counts"]["ingested_text"] >= 35
    assert summary["status_counts"]["official_docs_pending_ingestion"] >= 15
    assert summary["text_representation_counts"]["full_text"] >= 65
    assert summary["text_representation_counts"].get("summary_note", 0) <= 37
    assert summary["provenance_type_counts"].get("official_full_text", 0) >= 1
    assert summary["provenance_type_counts"].get("official_doc_derived_excerpt", 0) >= 1
    assert "sklearn_ridge_docs" in summary["ingested_text_source_ids"]
    assert "angelopoulos_bates_conformal" in summary["ingested_text_source_ids"]
    assert "r_survival_docs" in summary["ingested_text_source_ids"]
    assert "sklearn_pipeline_docs" in summary["ingested_text_source_ids"]
    assert "cawley_talbot_selection_bias" in summary["ingested_text_source_ids"]
    assert "islp_python_edition" in summary["ingested_text_source_ids"]
    assert "sklearn_docs_repo" in summary["ingested_text_source_ids"]
    assert "journal_statistical_software" in summary["ingested_text_source_ids"]
    assert registry.provenance_profile("sklearn_ridge_docs")["text_representation"] in {"full_text", "derived_excerpt"}
    assert registry.provenance_profile("sklearn_ridge_docs")["provenance_type"] in {"official_full_text", "official_doc_derived_excerpt"}
    assert registry.provenance_profile("mapie_docs")["text_representation"] in {"full_text", "derived_excerpt"}
    assert registry.provenance_profile("sklearn_docs")["text_representation"] in {"metadata_only", "full_text"}


def test_source_records_include_software_ecosystem() -> None:
    registry = SourceRegistry()
    assert registry.get("sklearn_ridge_docs").software_ecosystem == "python"
    assert registry.get("r_survival_docs").software_ecosystem == "r"
