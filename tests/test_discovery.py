from __future__ import annotations

from autostats_agent.evidence import discovery


def test_discover_sources_skips_missing_credentials(monkeypatch) -> None:
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.delenv("CROSSREF_MAILTO", raising=False)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)

    result = discovery.discover_sources("ridge regression", limit=3)
    providers = {item.provider: item for item in result.providers}

    assert providers["openalex"].skipped is True
    assert "OPENALEX_API_KEY" in providers["openalex"].skip_reason
    assert providers["crossref"].skipped is True
    assert "CROSSREF_MAILTO" in providers["crossref"].skip_reason
    assert providers["semantic_scholar"].skipped is True
    assert "SEMANTIC_SCHOLAR_API_KEY" in providers["semantic_scholar"].skip_reason
    assert result.unpaywall.skipped is True
    assert "UNPAYWALL_EMAIL" in result.unpaywall.skip_reason


def test_discover_sources_parses_provider_payloads(monkeypatch) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "openalex-token")
    monkeypatch.setenv("CROSSREF_MAILTO", "test@example.com")
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", "semantic-token")
    monkeypatch.delenv("UNPAYWALL_EMAIL", raising=False)

    def fake_request_json(url: str, *, params=None, headers=None):
        if url == discovery.OPENALEX_API_URL:
            return {
                "results": [
                    {
                        "id": "https://openalex.org/W1",
                        "display_name": "Ridge regression with shrinkage",
                        "publication_year": 2024,
                        "doi": "https://doi.org/10.1000/openalex-ridge",
                        "type": "article",
                        "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                        "open_access": {"is_oa": True, "oa_status": "gold"},
                        "best_oa_location": {
                            "landing_page_url": "https://example.org/openalex-ridge",
                            "pdf_url": "https://example.org/openalex-ridge.pdf",
                        },
                        "primary_location": {"source": {"display_name": "Journal of Ridge"}},
                        "abstract_inverted_index": {"ridge": [0], "stabilizes": [1], "estimates": [2]},
                    }
                ]
            }
        if url == discovery.CROSSREF_API_URL:
            return {
                "message": {
                    "items": [
                        {
                            "DOI": "10.1000/crossref-ridge",
                            "URL": "https://doi.org/10.1000/crossref-ridge",
                            "title": ["Crossref ridge reference"],
                            "author": [{"given": "Grace", "family": "Hopper"}],
                            "published-print": {"date-parts": [[2021, 5, 1]]},
                            "container-title": ["Crossref Methods"],
                            "abstract": "<jats:p>Crossref abstract.</jats:p>",
                            "type": "journal-article",
                        }
                    ]
                }
            }
        if url == discovery.SEMANTIC_SCHOLAR_API_URL:
            return {
                "data": [
                    {
                        "paperId": "semantic-1",
                        "title": "Semantic Scholar ridge paper",
                        "year": 2020,
                        "url": "https://semanticscholar.org/paper/semantic-1",
                        "abstract": "A semantic scholar abstract.",
                        "authors": [{"name": "John Tukey"}],
                        "externalIds": {"DOI": "10.1000/semantic-ridge"},
                        "openAccessPdf": {"url": "https://example.org/semantic-ridge.pdf"},
                        "isOpenAccess": True,
                        "venue": "Semantic Venue",
                    }
                ]
            }
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(discovery, "_request_json", fake_request_json)

    result = discovery.discover_sources("ridge regression", limit=2, include_unpaywall=False)
    providers = {item.provider: item for item in result.providers}

    openalex_candidate = providers["openalex"].candidates[0]
    crossref_candidate = providers["crossref"].candidates[0]
    semantic_candidate = providers["semantic_scholar"].candidates[0]

    assert openalex_candidate.title == "Ridge regression with shrinkage"
    assert openalex_candidate.doi == "10.1000/openalex-ridge"
    assert openalex_candidate.authors == ["Ada Lovelace"]
    assert openalex_candidate.abstract == "ridge stabilizes estimates"
    assert crossref_candidate.abstract == "Crossref abstract."
    assert crossref_candidate.year == 2021
    assert crossref_candidate.authors == ["Grace Hopper"]
    assert semantic_candidate.doi == "10.1000/semantic-ridge"
    assert semantic_candidate.open_access_url == "https://example.org/semantic-ridge.pdf"
    assert semantic_candidate.is_open_access is True
    assert result.unpaywall.skipped is True


def test_discover_sources_enriches_with_unpaywall(monkeypatch) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "openalex-token")
    monkeypatch.setenv("UNPAYWALL_EMAIL", "test@example.com")
    monkeypatch.delenv("CROSSREF_MAILTO", raising=False)
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)

    def fake_request_json(url: str, *, params=None, headers=None):
        if url == discovery.OPENALEX_API_URL:
            return {
                "results": [
                    {
                        "id": "https://openalex.org/W2",
                        "display_name": "Conformal uncertainty paper",
                        "publication_year": 2023,
                        "doi": "https://doi.org/10.5555/conformal-paper",
                        "type": "article",
                        "authorships": [{"author": {"display_name": "Rina Barber"}}],
                        "open_access": {},
                        "best_oa_location": {},
                        "primary_location": {"source": {"display_name": "Conformal Journal"}},
                        "abstract_inverted_index": {},
                    }
                ]
            }
        if url.startswith(discovery.UNPAYWALL_API_URL):
            return {
                "doi": "10.5555/conformal-paper",
                "is_oa": True,
                "oa_status": "gold",
                "best_oa_location": {
                    "url_for_pdf": "https://oa.example.org/conformal.pdf",
                    "url": "https://oa.example.org/conformal",
                    "license": "cc-by",
                },
            }
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(discovery, "_request_json", fake_request_json)

    result = discovery.discover_sources("conformal prediction", limit=1)
    providers = {item.provider: item for item in result.providers}
    candidate = providers["openalex"].candidates[0]

    assert result.unpaywall.enabled is True
    assert result.unpaywall.attempted == 1
    assert result.unpaywall.matched == 1
    assert candidate.is_open_access is True
    assert candidate.open_access_url == "https://oa.example.org/conformal.pdf"
    assert candidate.license_note == "gold; cc-by"