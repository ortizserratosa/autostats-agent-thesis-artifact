"""Controlled metadata discovery clients for candidate evidence sources."""

from __future__ import annotations

import json
import os
import re
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from autostats_agent.contracts import BaseModel, Field


OPENALEX_API_URL = "https://api.openalex.org/works"
CROSSREF_API_URL = "https://api.crossref.org/works"
SEMANTIC_SCHOLAR_API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
UNPAYWALL_API_URL = "https://api.unpaywall.org/v2"
USER_AGENT = "AutoStats-Agent/0.2"
SEMANTIC_SCHOLAR_FIELDS = ",".join(
    [
        "paperId",
        "title",
        "year",
        "url",
        "abstract",
        "authors",
        "externalIds",
        "openAccessPdf",
        "isOpenAccess",
        "venue",
    ]
)


class DiscoveryCandidate(BaseModel):
    provider: str
    title: str
    url: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    doi: str = ""
    abstract: str = ""
    venue: str = ""
    external_id: str = ""
    source_type_hint: str = "paper"
    is_open_access: bool | None = None
    open_access_url: str = ""
    license_note: str = ""


class ProviderDiscoveryResult(BaseModel):
    provider: str
    skipped: bool = False
    skip_reason: str = ""
    error: str = ""
    candidates: list[DiscoveryCandidate] = Field(default_factory=list)


class UnpaywallEnrichmentResult(BaseModel):
    enabled: bool = False
    skipped: bool = False
    skip_reason: str = ""
    attempted: int = 0
    matched: int = 0


class DiscoverySearchResult(BaseModel):
    query: str
    limit: int
    providers: list[ProviderDiscoveryResult] = Field(default_factory=list)
    unpaywall: UnpaywallEnrichmentResult = Field(default_factory=UnpaywallEnrichmentResult)


def discover_sources(query: str, limit: int = 5, *, include_unpaywall: bool = True) -> DiscoverySearchResult:
    bounded_limit = max(1, limit)
    providers = [
        discover_openalex(query, limit=bounded_limit),
        discover_crossref(query, limit=bounded_limit),
        discover_semantic_scholar(query, limit=bounded_limit),
    ]
    unpaywall = (
        enrich_with_unpaywall(providers)
        if include_unpaywall
        else UnpaywallEnrichmentResult(enabled=False, skipped=True, skip_reason="Unpaywall enrichment disabled.")
    )
    return DiscoverySearchResult(query=query, limit=bounded_limit, providers=providers, unpaywall=unpaywall)


def discover_openalex(query: str, *, limit: int = 5) -> ProviderDiscoveryResult:
    api_key = os.getenv("OPENALEX_API_KEY", "").strip()
    if not api_key:
        return ProviderDiscoveryResult(provider="openalex", skipped=True, skip_reason="OPENALEX_API_KEY is not set.")
    try:
        payload = _request_json(
            OPENALEX_API_URL,
            params={"search": query, "per-page": limit, "api_key": api_key},
        )
    except Exception as exc:
        return ProviderDiscoveryResult(provider="openalex", error=f"{type(exc).__name__}: {exc}")
    return ProviderDiscoveryResult(
        provider="openalex",
        candidates=[_parse_openalex_item(item) for item in payload.get("results", []) if item.get("display_name")],
    )


def discover_crossref(query: str, *, limit: int = 5) -> ProviderDiscoveryResult:
    mailto = os.getenv("CROSSREF_MAILTO", "").strip()
    if not mailto:
        return ProviderDiscoveryResult(provider="crossref", skipped=True, skip_reason="CROSSREF_MAILTO is not set.")
    try:
        payload = _request_json(
            CROSSREF_API_URL,
            params={"query.bibliographic": query, "rows": limit, "mailto": mailto},
        )
    except Exception as exc:
        return ProviderDiscoveryResult(provider="crossref", error=f"{type(exc).__name__}: {exc}")
    items = ((payload.get("message") or {}).get("items") or [])
    return ProviderDiscoveryResult(
        provider="crossref",
        candidates=[_parse_crossref_item(item) for item in items if item.get("title")],
    )


def discover_semantic_scholar(query: str, *, limit: int = 5) -> ProviderDiscoveryResult:
    api_key = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()
    if not api_key:
        return ProviderDiscoveryResult(
            provider="semantic_scholar",
            skipped=True,
            skip_reason="SEMANTIC_SCHOLAR_API_KEY is not set.",
        )
    try:
        payload = _request_json(
            SEMANTIC_SCHOLAR_API_URL,
            params={"query": query, "limit": limit, "fields": SEMANTIC_SCHOLAR_FIELDS},
            headers={"x-api-key": api_key},
        )
    except Exception as exc:
        return ProviderDiscoveryResult(provider="semantic_scholar", error=f"{type(exc).__name__}: {exc}")
    return ProviderDiscoveryResult(
        provider="semantic_scholar",
        candidates=[_parse_semantic_scholar_item(item) for item in payload.get("data", []) if item.get("title")],
    )


def enrich_with_unpaywall(provider_results: list[ProviderDiscoveryResult]) -> UnpaywallEnrichmentResult:
    email = os.getenv("UNPAYWALL_EMAIL", "").strip()
    if not email:
        return UnpaywallEnrichmentResult(enabled=False, skipped=True, skip_reason="UNPAYWALL_EMAIL is not set.")

    doi_to_candidates: dict[str, list[DiscoveryCandidate]] = {}
    for provider_result in provider_results:
        for candidate in provider_result.candidates:
            doi = _normalize_doi(candidate.doi)
            if doi:
                doi_to_candidates.setdefault(doi, []).append(candidate)

    attempted = 0
    matched = 0
    for doi, candidates in doi_to_candidates.items():
        attempted += 1
        try:
            payload = _request_json(f"{UNPAYWALL_API_URL}/{quote(doi, safe='')}", params={"email": email})
        except Exception:
            continue
        updates = _extract_unpaywall_updates(payload)
        if not updates["matched"]:
            continue
        matched += 1
        for candidate in candidates:
            if candidate.is_open_access is None:
                candidate.is_open_access = bool(updates["is_open_access"])
            if not candidate.open_access_url and updates["open_access_url"]:
                candidate.open_access_url = str(updates["open_access_url"])
            if not candidate.url and updates["landing_page_url"]:
                candidate.url = str(updates["landing_page_url"])
            if updates["license_note"]:
                candidate.license_note = _merge_notes(candidate.license_note, str(updates["license_note"]))

    return UnpaywallEnrichmentResult(
        enabled=True,
        attempted=attempted,
        matched=matched,
    )


def _parse_openalex_item(item: dict) -> DiscoveryCandidate:
    best_location = item.get("best_oa_location") or {}
    primary_location = item.get("primary_location") or {}
    open_access = item.get("open_access") or {}
    return DiscoveryCandidate(
        provider="openalex",
        external_id=str(item.get("id", "")),
        title=str(item.get("display_name", "")),
        url=str(best_location.get("landing_page_url") or primary_location.get("landing_page_url") or item.get("doi") or ""),
        authors=[
            authorship.get("author", {}).get("display_name", "")
            for authorship in item.get("authorships", [])
            if authorship.get("author", {}).get("display_name")
        ],
        year=_to_int(item.get("publication_year")),
        doi=_normalize_doi(item.get("doi", "")),
        abstract=_decode_openalex_abstract(item.get("abstract_inverted_index") or {}),
        venue=str(((primary_location.get("source") or {}).get("display_name")) or ""),
        source_type_hint=str(item.get("type") or "paper"),
        is_open_access=bool(open_access.get("is_oa")) if "is_oa" in open_access else None,
        open_access_url=str(best_location.get("pdf_url") or best_location.get("landing_page_url") or ""),
        license_note=str(open_access.get("oa_status") or ""),
    )


def _parse_crossref_item(item: dict) -> DiscoveryCandidate:
    licenses = item.get("license") or []
    first_license = licenses[0] if licenses else {}
    title_parts = item.get("title") or []
    return DiscoveryCandidate(
        provider="crossref",
        external_id=str(item.get("DOI") or item.get("URL") or ""),
        title=" ".join(part for part in title_parts if part).strip(),
        url=str(item.get("URL") or _doi_url(item.get("DOI", ""))),
        authors=[_format_crossref_author(author) for author in item.get("author", []) if _format_crossref_author(author)],
        year=_crossref_year(item),
        doi=_normalize_doi(item.get("DOI", "")),
        abstract=_strip_html(str(item.get("abstract") or "")),
        venue=str(((item.get("container-title") or [""])[0]) or ""),
        source_type_hint=str(item.get("type") or "paper"),
        is_open_access=True if licenses else None,
        open_access_url="",
        license_note=str(first_license.get("URL") or ""),
    )


def _parse_semantic_scholar_item(item: dict) -> DiscoveryCandidate:
    external_ids = item.get("externalIds") or {}
    open_access_pdf = item.get("openAccessPdf") or {}
    return DiscoveryCandidate(
        provider="semantic_scholar",
        external_id=str(item.get("paperId", "")),
        title=str(item.get("title", "")),
        url=str(item.get("url") or _doi_url(external_ids.get("DOI", ""))),
        authors=[author.get("name", "") for author in item.get("authors", []) if author.get("name")],
        year=_to_int(item.get("year")),
        doi=_normalize_doi(external_ids.get("DOI", "")),
        abstract=str(item.get("abstract") or ""),
        venue=str(item.get("venue") or ""),
        source_type_hint="paper",
        is_open_access=item.get("isOpenAccess"),
        open_access_url=str(open_access_pdf.get("url") or ""),
        license_note="",
    )


def _request_json(url: str, *, params: dict[str, object] | None = None, headers: dict[str, str] | None = None) -> dict:
    full_url = url
    if params:
        full_url = f"{url}?{urlencode(params, doseq=True)}"
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        request_headers.update(headers)
    request = Request(full_url, headers=request_headers)
    with urlopen(request, timeout=20) as response:  # nosec B310 - metadata-only HTTPS discovery
        return json.loads(response.read().decode("utf-8"))


def _decode_openalex_abstract(inverted_index: dict[str, list[int]]) -> str:
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for token, indexes in inverted_index.items():
        for index in indexes:
            positions[int(index)] = token
    return " ".join(token for _, token in sorted(positions.items()))


def _crossref_year(item: dict) -> int | None:
    for field in ("published-print", "published-online", "published", "created"):
        date_parts = ((item.get(field) or {}).get("date-parts") or [])
        if date_parts and date_parts[0]:
            return _to_int(date_parts[0][0])
    return None


def _format_crossref_author(author: dict) -> str:
    parts = [str(author.get("given") or "").strip(), str(author.get("family") or "").strip()]
    return " ".join(part for part in parts if part)


def _extract_unpaywall_updates(payload: dict) -> dict[str, object]:
    best_location = payload.get("best_oa_location") or {}
    license_value = _merge_notes(
        str(payload.get("oa_status") or ""),
        str(best_location.get("license") or ""),
    )
    return {
        "matched": bool(payload.get("doi")),
        "is_open_access": payload.get("is_oa"),
        "open_access_url": best_location.get("url_for_pdf") or best_location.get("url") or "",
        "landing_page_url": best_location.get("url") or "",
        "license_note": str(license_value),
    }


def _normalize_doi(value: str | None) -> str:
    if not value:
        return ""
    doi = str(value).strip()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi, flags=re.IGNORECASE)
    return doi.strip()


def _doi_url(doi: str | None) -> str:
    normalized = _normalize_doi(doi)
    return f"https://doi.org/{normalized}" if normalized else ""


def _strip_html(text: str) -> str:
    normalized = re.sub(r"<[^>]+>", " ", text)
    return " ".join(normalized.split())


def _to_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _merge_notes(existing: str, incoming: str) -> str:
    if not existing:
        return incoming
    if incoming in existing:
        return existing
    return f"{existing}; {incoming}"