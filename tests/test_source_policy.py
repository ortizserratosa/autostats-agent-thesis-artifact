from __future__ import annotations

from autostats_agent.evidence.source_policy import evaluate_source_policy


def test_source_policy_allows_official_docs_with_lawful_notes() -> None:
    decision = evaluate_source_policy(
        {
            "source_id": "example_docs",
            "title": "Example Official Documentation",
            "authors_or_organization": "Example maintainers",
            "year": 2026,
            "url": "https://example.org/docs",
            "source_type": "official_docs",
            "methodology_tags": ["software_documentation"],
            "objective_tags": ["prediction"],
            "software_ecosystem": "python",
            "reliability_tier": "official",
            "license_or_access_notes": "Official documentation; local curated note is lawful.",
            "ingestion_status": "ingested_text",
            "local_path": "data/rag_sources/text/example_docs.md",
            "ingestion_method": "local_curated_text",
            "notes": "Official source.",
        }
    )
    assert decision.text_ingestion_allowed is True


def test_source_policy_blocks_pirated_or_unauthorized_text() -> None:
    decision = evaluate_source_policy(
        {
            "source_id": "bad_pdf",
            "title": "Unauthorized Book PDF",
            "authors_or_organization": "Unknown",
            "year": 2010,
            "url": "https://example.org/bad.pdf",
            "source_type": "book",
            "methodology_tags": ["regression"],
            "objective_tags": ["prediction"],
            "software_ecosystem": "general",
            "reliability_tier": "unknown",
            "license_or_access_notes": "Pirated PDF mirror.",
            "ingestion_status": "ingested_text",
            "local_path": "data/rag_sources/text/bad_pdf.md",
            "ingestion_method": "url_snapshot",
            "notes": "Unauthorized copyrighted material.",
        }
    )
    assert decision.text_ingestion_allowed is False
    assert decision.recommended_status == "skipped_copyright"


def test_source_policy_keeps_unclear_copyright_metadata_only() -> None:
    decision = evaluate_source_policy(
        {
            "source_id": "copyrighted_book",
            "title": "Canonical Copyrighted Book",
            "authors_or_organization": "Author",
            "year": 2000,
            "url": "https://example.org/book",
            "source_type": "book",
            "methodology_tags": ["statistics"],
            "objective_tags": ["prediction"],
            "software_ecosystem": "general",
            "reliability_tier": "seminal",
            "license_or_access_notes": "Metadata only unless lawful excerpts are provided.",
            "ingestion_status": "metadata_only",
            "local_path": "",
            "ingestion_method": "metadata_registry",
            "notes": "Copyrighted book.",
        }
    )
    assert decision.text_ingestion_allowed is False
    assert decision.recommended_status == "metadata_only"


def test_source_policy_allows_arxiv_when_open_basis_is_explicit() -> None:
    decision = evaluate_source_policy(
        {
            "source_id": "arxiv_open_paper",
            "title": "Open arXiv Paper",
            "authors_or_organization": "Example",
            "year": 2026,
            "url": "https://arxiv.org/abs/2107.07511",
            "source_type": "paper",
            "methodology_tags": ["uncertainty"],
            "objective_tags": ["prediction"],
            "software_ecosystem": "general",
            "reliability_tier": "peer_reviewed",
            "license_or_access_notes": "Open-access arXiv version; ingest only lawful open text.",
            "ingestion_status": "open_access_pending_ingestion",
            "local_path": "",
            "ingestion_method": "metadata_registry",
            "notes": "Open-access arXiv paper.",
        }
    )
    assert decision.text_ingestion_allowed is True
