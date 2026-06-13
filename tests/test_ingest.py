from __future__ import annotations

from pathlib import Path

from autostats_agent.config import Settings, get_settings, get_settings as real_get_settings
from autostats_agent.contracts import SourceRecord
from autostats_agent.evidence.provenance import assess_source_text
from autostats_agent.ingest import _load_source_text_with_report, build_index, build_index_report
from autostats_agent.rag.loader import load_registry


def test_registry_loads_required_source_metadata() -> None:
    sources = load_registry()
    source_ids = {source.source_id for source in sources}
    assert len(sources) >= 170
    assert {"islr", "statsmodels_regression_diagnostics", "ridge_hoerl_kennard"} <= source_ids
    assert all(source.methodology_tags for source in sources)


def test_build_index_creates_fallback_jsonl() -> None:
    settings = get_settings()
    chunks = build_index()
    assert len(chunks) >= 170
    assert settings.fallback_index_path.exists()
    assert Path(settings.fallback_index_path).read_text(encoding="utf-8").count("\n") >= 170


def test_build_index_report_records_chunk_counts_by_source() -> None:
    report = build_index_report()
    by_source = {item["source_id"]: item for item in report["sources"]}
    assert report["indexed_chunk_count"] >= 170
    assert Path(report["report_path"]).exists()
    assert by_source["sklearn_ridge_docs"]["chunk_count"] > 0
    assert report["full_text_source_count"] >= 7
    assert report["substantial_source_count"] >= 1
    assert report["substantial_chunk_count"] >= 1
    assert "metadata_only_count" in report
    assert "skipped_reason_counts" in report
    assert by_source["sklearn_ridge_docs"]["text_representation"] in {"full_text", "derived_excerpt"}
    assert by_source["sklearn_docs"]["text_representation"] in {"metadata_only", "full_text"}
    assert report["chroma"]["collection"] == "autostats_sources"
    assert report["chroma"]["embedding_family"] == "sentence_transformer"
    assert report["chroma"]["embedding_model_name"] == "all-MiniLM-L6-v2"
    assert report["chroma"]["embedding_device"] == "cpu"
    assert "embedding_normalization" in report["chroma"]


def test_source_text_loader_prefers_remote_full_text_over_local_derived_excerpt(monkeypatch, tmp_path) -> None:
    local_path = tmp_path / "official_note.md"
    local_path.write_text(" ".join(["derived"] * 90), encoding="utf-8")
    source = SourceRecord(
        source_id="official_docs_example",
        title="Official Docs Example",
        authors_or_organization="Example maintainers",
        year=2026,
        url="https://example.org/docs/page.html",
        source_type="official_docs",
        methodology_tags=["software_documentation"],
        objective_tags=["prediction"],
        software_ecosystem="python",
        reliability_tier="official",
        license_or_access_notes="Official documentation with lawful open text.",
        ingestion_status="ingested_text",
        local_path=str(local_path),
        ingestion_method="local_curated_text",
        notes="Official source.",
    )
    remote_text = " ".join(["official"] * 260)

    monkeypatch.setattr(
        "autostats_agent.ingest._download_remote_text",
        lambda _source: (
            remote_text,
            {
                "text_origin": "remote_html_text",
                "selected_url": source.url,
                "remote_strategy": "html_content",
                "remote_word_count": 260,
                "skip_reason": None,
                "error": None,
            },
        ),
    )

    text, report = _load_source_text_with_report(tmp_path, source)

    assert text == remote_text
    assert report["text_origin"] == "remote_html_text"
    assert report["remote_strategy"] == "html_content"


def test_source_text_loader_falls_back_to_local_when_remote_is_only_summary(monkeypatch, tmp_path) -> None:
    local_path = tmp_path / "open_note.md"
    local_text = " ".join(["curated"] * 110)
    local_path.write_text(local_text, encoding="utf-8")
    source = SourceRecord(
        source_id="open_paper_example",
        title="Open Paper Example",
        authors_or_organization="Example authors",
        year=2026,
        url="https://arxiv.org/abs/1234.56789",
        source_type="paper",
        methodology_tags=["uncertainty"],
        objective_tags=["prediction"],
        software_ecosystem="general",
        reliability_tier="peer_reviewed",
        license_or_access_notes="Open-access arXiv version.",
        ingestion_status="ingested_text",
        local_path=str(local_path),
        ingestion_method="local_curated_text",
        notes="Open-access paper.",
    )
    remote_text = " ".join(["abstract"] * 120)

    monkeypatch.setattr(
        "autostats_agent.ingest._download_remote_text",
        lambda _source: (
            remote_text,
            {
                "text_origin": "remote_summary",
                "selected_url": source.url,
                "remote_strategy": "html_summary",
                "remote_word_count": 120,
                "skip_reason": None,
                "error": None,
            },
        ),
    )

    text, report = _load_source_text_with_report(tmp_path, source)

    assert text == local_text
    assert report["text_origin"] == "local_curated_text"


def test_source_text_loader_falls_back_to_metadata_on_unavailable_remote(monkeypatch, tmp_path) -> None:
    source = SourceRecord(
        source_id="open_text_example",
        title="Open Text Example",
        authors_or_organization="Example maintainers",
        year=2026,
        url="https://example.org/open-text-source",
        source_type="official_docs",
        methodology_tags=["software_documentation"],
        objective_tags=["prediction"],
        software_ecosystem="python",
        reliability_tier="official",
        license_or_access_notes="Official documentation with lawful open text.",
        ingestion_status="official_docs_pending_ingestion",
        local_path="",
        ingestion_method="metadata_registry",
        notes="Official source.",
    )
    monkeypatch.setattr(
        "autostats_agent.ingest._download_remote_text",
        lambda _source: (
            None,
            {
                "text_origin": "metadata_only",
                "selected_url": None,
                "remote_strategy": None,
                "skip_reason": "network unavailable",
                "error": "network unavailable",
            },
        ),
    )

    text, report = _load_source_text_with_report(tmp_path, source)

    assert text is None
    assert report["text_origin"] == "metadata_only"
    assert report["error"] == "network unavailable"


def test_local_derived_docs_are_not_classified_as_full_text() -> None:
    source = SourceRecord(
        source_id="derived_official_note",
        title="Derived Official Note",
        authors_or_organization="Example maintainers",
        year=2026,
        url="https://example.org/docs/page.html",
        source_type="official_docs",
        methodology_tags=["software_documentation"],
        objective_tags=["prediction"],
        software_ecosystem="python",
        reliability_tier="official",
        license_or_access_notes="Official documentation.",
        ingestion_status="ingested_text",
        local_path="",
        ingestion_method="local_curated_text",
        notes="Official source.",
    )

    assessment = assess_source_text(source, " ".join(["derived"] * 260), text_origin="local_curated_text")

    assert assessment.text_representation == "derived_excerpt"
    assert assessment.provenance_type == "official_doc_derived_excerpt"
    assert assessment.retrieval_ready is False


def test_source_text_loader_respects_policy_blocks(tmp_path) -> None:
    source = SourceRecord(
        source_id="blocked_text_example",
        title="Blocked Text Example",
        authors_or_organization="Example",
        year=2026,
        url="https://example.org/bad.pdf",
        source_type="book",
        methodology_tags=["regression"],
        objective_tags=["prediction"],
        software_ecosystem="general",
        reliability_tier="unknown",
        license_or_access_notes="Pirated PDF mirror.",
        ingestion_status="metadata_only",
        local_path="",
        ingestion_method="metadata_registry",
        notes="Unauthorized copyrighted material.",
    )

    text, report = _load_source_text_with_report(tmp_path, source)

    assert text is None
    assert report["text_origin"] == "policy_blocked"


def test_build_index_report_tracks_substantial_counts(monkeypatch, tmp_path) -> None:
    long_source = SourceRecord(
        source_id="long_text_source",
        title="Long Text Source",
        authors_or_organization="Example maintainers",
        year=2026,
        url="https://example.org/docs/long.html",
        source_type="official_docs",
        methodology_tags=["software_documentation"],
        objective_tags=["prediction"],
        software_ecosystem="python",
        reliability_tier="official",
        license_or_access_notes="Official documentation.",
        ingestion_status="official_docs_pending_ingestion",
        local_path="",
        ingestion_method="metadata_registry",
        notes="Official source.",
    )
    metadata_source = SourceRecord(
        source_id="metadata_only_source",
        title="Metadata Only Source",
        authors_or_organization="Example maintainers",
        year=2026,
        url="https://example.org/docs/meta.html",
        source_type="official_docs",
        methodology_tags=["software_documentation"],
        objective_tags=["prediction"],
        software_ecosystem="python",
        reliability_tier="official",
        license_or_access_notes="Official documentation.",
        ingestion_status="official_docs_pending_ingestion",
        local_path="",
        ingestion_method="metadata_registry",
        notes="Official source.",
    )

    base = real_get_settings()
    custom_settings = Settings(
        project_root=base.project_root,
        data_dir=base.data_dir,
        rag_sources_dir=base.rag_sources_dir,
        registry_path=base.registry_path,
        vectorstore_dir=tmp_path / "vectorstore",
        fallback_index_path=tmp_path / "vectorstore" / "fallback_index.jsonl",
        reports_dir=tmp_path / "reports",
        chunk_size=base.chunk_size,
        chunk_overlap=base.chunk_overlap,
        retrieval_top_k=base.retrieval_top_k,
        random_seed=base.random_seed,
    )
    custom_settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    custom_settings.reports_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("autostats_agent.ingest.get_settings", lambda: custom_settings)
    monkeypatch.setattr("autostats_agent.ingest.load_registry", lambda _path: [long_source, metadata_source])

    def fake_loader(_root, source: SourceRecord):
        if source.source_id == "long_text_source":
            return (
                "## Long section\n\n" + " ".join(["evidence"] * 420),
                {
                    "source_id": source.source_id,
                    "title": source.title,
                    "ingestion_status": source.ingestion_status,
                    "policy_allowed": True,
                    "policy_reason": "Allowed",
                    "text_origin": "remote_html_text",
                    "selected_url": source.url,
                    "remote_strategy": "html_content",
                    "skip_reason": None,
                    "error": None,
                },
            )
        return (
            None,
            {
                "source_id": source.source_id,
                "title": source.title,
                "ingestion_status": source.ingestion_status,
                "policy_allowed": True,
                "policy_reason": "Allowed",
                "text_origin": "metadata_only",
                "selected_url": None,
                "remote_strategy": None,
                "skip_reason": "no text",
                "error": "no text",
            },
        )

    monkeypatch.setattr("autostats_agent.ingest._load_source_text_with_report", fake_loader)

    report = build_index_report()

    assert report["full_text_source_count"] == 1
    assert report["substantial_source_count"] == 1
    assert report["substantial_chunk_count"] >= 1
    assert report["metadata_only_count"] == 1
    assert report["skipped_reason_counts"]["no text"] == 1
