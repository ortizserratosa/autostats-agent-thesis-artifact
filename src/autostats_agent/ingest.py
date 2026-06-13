"""Build a local evidence index from the source registry."""

from __future__ import annotations

import html
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from autostats_agent.config import get_settings
from autostats_agent.contracts import EvidenceChunk, SourceRecord
from autostats_agent.evidence.provenance import MIN_RETRIEVAL_WORDS, assess_source_text, resolve_local_source_text
from autostats_agent.evidence.source_policy import evaluate_source_policy
from autostats_agent.rag.chroma_store import build_chroma_index
from autostats_agent.rag.chunker import chunks_for_source, source_metadata_text
from autostats_agent.rag.loader import load_registry


REMOTE_TEXT_EXTENSIONS = {".md", ".txt", ".rst"}
MAIN_CONTENT_TOKENS = {"main", "content", "article", "document", "body", "notebook", "rst", "markdown", "page", "docs"}
SKIP_CONTENT_TOKENS = {"sidebar", "footer", "search", "breadcrumb", "toc", "menu", "pagination", "related", "login", "register", "navbar", "drawer"}
VOID_HTML_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
SOURCE_ID_REMOTE_BUNDLES: dict[str, tuple[str, list[str]]] = {
    "sklearn_docs": (
        "raw_text",
        [
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/linear_model.rst",
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/cross_validation.rst",
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/model_evaluation.rst",
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/compose.rst",
        ],
    ),
    "sklearn_docs_repo": (
        "raw_text",
        [
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/linear_model.rst",
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/cross_validation.rst",
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/model_evaluation.rst",
            "https://raw.githubusercontent.com/scikit-learn/scikit-learn/main/doc/modules/compose.rst",
        ],
    ),
    "statsmodels_docs": (
        "html_content",
        [
            "https://www.statsmodels.org/stable/regression.html",
            "https://www.statsmodels.org/stable/examples/notebooks/generated/regression_diagnostics.html",
            "https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html",
            "https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.html",
        ],
    ),
    "statsmodels_docs_repo": (
        "html_content",
        [
            "https://www.statsmodels.org/stable/regression.html",
            "https://www.statsmodels.org/stable/examples/notebooks/generated/regression_diagnostics.html",
            "https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html",
            "https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.html",
        ],
    ),
}


def build_index() -> list[EvidenceChunk]:
    chunks, _ = _build_index_internal(write_report=True)
    return chunks


def build_index_report() -> dict:
    _, report = _build_index_internal(write_report=True)
    return report


def _build_index_internal(*, write_report: bool) -> tuple[list[EvidenceChunk], dict]:
    settings = get_settings()
    sources = load_registry(settings.registry_path)
    all_chunks: list[EvidenceChunk] = []
    source_reports: list[dict] = []
    for source in sources:
        text, source_report = _load_source_text_with_report(settings.rag_sources_dir, source)
        chunk_text_value = text or source_metadata_text(source)
        source_report["used_metadata_fallback"] = not bool(text)
        if not text and source_report.get("text_origin") not in {"policy_blocked", "metadata_only"}:
            source_report["text_origin"] = "metadata_only"
        assessment = assess_source_text(source, text, text_origin=source_report.get("text_origin"))
        chunks = chunks_for_source(
            source,
            chunk_text_value,
            chunk_size=settings.chunk_size,
            overlap=settings.chunk_overlap,
            provenance_type=assessment.provenance_type,
            text_representation=assessment.text_representation,
            source_word_count=assessment.word_count,
            retrieval_ready=assessment.retrieval_ready,
        )
        source_report["provenance_type"] = assessment.provenance_type
        source_report["text_representation"] = assessment.text_representation
        source_report["word_count"] = assessment.word_count
        source_report["chunk_count"] = len(chunks)
        source_report["substantial_chunk_count"] = sum(1 for chunk in chunks if chunk.retrieval_ready)
        source_report["retrieval_ready"] = source_report["substantial_chunk_count"] > 0
        all_chunks.extend(chunks)
        source_reports.append(source_report)
    _write_fallback_index(all_chunks, settings.fallback_index_path)
    chroma_report = _try_write_chroma(all_chunks)
    report = {
        "source_count": len(sources),
        "indexed_chunk_count": len(all_chunks),
        "fallback_index_path": str(settings.fallback_index_path),
        "report_path": str(settings.reports_dir / "ingestion_build_report.json"),
        "policy_blocked_count": sum(1 for item in source_reports if item["text_origin"] == "policy_blocked"),
        "metadata_fallback_count": sum(1 for item in source_reports if item["used_metadata_fallback"]),
        "metadata_only_count": sum(1 for item in source_reports if item["text_representation"] == "metadata_only"),
        "text_representation_counts": _count_report_values(source_reports, "text_representation"),
        "provenance_type_counts": _count_report_values(source_reports, "provenance_type"),
        "summary_note_count": sum(1 for item in source_reports if item["text_representation"] == "summary_note"),
        "full_text_source_count": sum(1 for item in source_reports if item["text_representation"] == "full_text"),
        "retrieval_ready_source_count": sum(1 for item in source_reports if item["retrieval_ready"]),
        "substantial_source_count": sum(1 for item in source_reports if item["substantial_chunk_count"] > 0),
        "substantial_chunk_count": sum(int(item["substantial_chunk_count"]) for item in source_reports),
        "skipped_reason_counts": _count_skip_reasons(source_reports),
        "sources": source_reports,
        "chroma": chroma_report,
    }
    if write_report:
        _write_build_report(report, settings.reports_dir / "ingestion_build_report.json")
    return all_chunks, report


def _load_source_text_with_report(root: Path, source: SourceRecord) -> tuple[str | None, dict]:
    policy = evaluate_source_policy(source)
    report = {
        "source_id": source.source_id,
        "title": source.title,
        "ingestion_status": source.ingestion_status,
        "policy_allowed": policy.text_ingestion_allowed,
        "policy_reason": policy.reason,
        "text_origin": "metadata_only",
        "selected_url": None,
        "remote_strategy": None,
        "skip_reason": None,
        "error": None,
    }
    if not policy.text_ingestion_allowed:
        report["text_origin"] = "policy_blocked"
        report["skip_reason"] = policy.reason
        return None, report

    local_text = resolve_local_source_text(root, source)
    local_assessment = assess_source_text(source, local_text, text_origin="local_curated_text") if local_text else None
    if local_assessment:
        report["local_word_count"] = local_assessment.word_count
        report["local_text_representation"] = local_assessment.text_representation
        report["local_provenance_type"] = local_assessment.provenance_type

    remote_text: str | None = None
    remote_report: dict = {}
    if _should_attempt_remote_ingestion(source, local_assessment):
        remote_text, remote_report = _download_remote_text(source)
    if remote_text:
        remote_assessment = assess_source_text(source, remote_text, text_origin=remote_report.get("text_origin"))
        if _should_use_remote_text(local_assessment, remote_assessment, remote_report.get("text_origin")):
            report.update(remote_report)
            return remote_text, report

    if local_text:
        report["text_origin"] = "local_curated_text"
        return local_text, report

    if remote_text:
        report.update(remote_report)
        return remote_text, report

    if remote_report:
        report.update({key: value for key, value in remote_report.items() if key in {"selected_url", "remote_strategy", "skip_reason", "error"}})
    report["error"] = report["error"] or "No lawful local text note or remote text endpoint is recorded for this source."
    report["skip_reason"] = report["skip_reason"] or report["error"]
    report["text_origin"] = "metadata_only"
    return None, report


def _download_remote_text(source: SourceRecord) -> tuple[str | None, dict]:
    successes: list[tuple[tuple[int, int], str, dict]] = []
    errors: list[str] = []
    for candidate in _candidate_remote_candidates(source):
        text, error = _fetch_candidate_text(candidate)
        if text:
            normalized = _normalize_source_text(text)
            if not normalized:
                continue
            word_count = len(normalized.split())
            report = {
                "text_origin": _candidate_origin(candidate["kind"]),
                "selected_url": candidate["urls"][0] if len(candidate["urls"]) == 1 else candidate["label"],
                "remote_strategy": candidate["kind"],
                "remote_word_count": word_count,
                "skip_reason": None,
                "error": None,
            }
            successes.append(((_candidate_priority(candidate["kind"]), word_count), normalized, report))
            continue
        if error:
            errors.append(error)
    if not successes:
        error = errors[0] if errors else "No lawful remote text endpoint was resolved for this source."
        return None, {
            "text_origin": "metadata_only",
            "selected_url": None,
            "remote_strategy": None,
            "skip_reason": error,
            "error": error,
        }
    _, text, report = max(successes, key=lambda item: item[0])
    return text, report


def _candidate_remote_candidates(source: SourceRecord) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    bundle = SOURCE_ID_REMOTE_BUNDLES.get(source.source_id)
    if bundle:
        candidates.append({"kind": bundle[0], "urls": bundle[1], "label": source.source_id})

    kind = _default_remote_candidate_kind(source)
    if kind:
        candidates.append({"kind": kind, "urls": [source.url], "label": source.url})

    unique_candidates: list[dict[str, object]] = []
    seen: set[tuple[str, tuple[str, ...]]] = set()
    for candidate in candidates:
        key = (str(candidate["kind"]), tuple(str(url) for url in candidate["urls"]))
        if key in seen:
            continue
        seen.add(key)
        unique_candidates.append(candidate)
    return unique_candidates


def _default_remote_candidate_kind(source: SourceRecord) -> str | None:
    parsed = urlparse(source.url)
    lower_url = source.url.lower()
    lower_path = parsed.path.lower()
    source_type = source.source_type.lower()
    if any(lower_path.endswith(extension) for extension in REMOTE_TEXT_EXTENSIONS) or "raw.githubusercontent.com" in parsed.netloc:
        return "raw_text"
    if "arxiv.org/abs/" in lower_url:
        return "html_summary"
    if lower_path.endswith(".pdf"):
        return "pdf_text"
    if parsed.netloc == "github.com" and "/tree/" in lower_path:
        return None
    if source_type in {"official_docs", "docs", "tutorial", "open_textbook", "vignette", "repo"}:
        return "html_content"
    if source_type == "book" and any(
        marker in lower_url
        for marker in (
            "hastie.su.domains",
            "statlearning.com",
            "mixtape.scunning.com",
            "christophm.github.io",
            "mlr3book.mlr-org.com",
            "otexts.com",
            "avehtari.github.io",
            "bookdown.org",
        )
    ):
        return "html_content"
    if source_type in {"open_access_paper", "preprint"} and any(marker in lower_url for marker in ("jmlr.org", "jstatsoft.org", "openreview.net", "otexts.com", "statlearning.com", "mixtape.scunning.com")):
        return "html_content"
    return None


def _should_attempt_remote_ingestion(source: SourceRecord, local_assessment) -> bool:
    if source.ingestion_status in {"official_docs_pending_ingestion", "open_access_pending_ingestion"}:
        return True
    if local_assessment is None:
        return True
    return local_assessment.text_representation in {"summary_note", "derived_excerpt"}


def _should_use_remote_text(local_assessment, remote_assessment, remote_origin: str | None) -> bool:
    if local_assessment is None:
        return True
    if remote_assessment.text_representation == "full_text":
        return True
    if remote_origin == "remote_summary":
        return False
    return (
        local_assessment.text_representation in {"summary_note", "derived_excerpt"}
        and remote_assessment.word_count > local_assessment.word_count
    )


def _fetch_candidate_text(candidate: dict[str, object]) -> tuple[str | None, str | None]:
    kind = str(candidate["kind"])
    urls = [str(url) for url in candidate["urls"]]
    parts: list[str] = []
    errors: list[str] = []
    for url in urls:
        if kind == "raw_text":
            text, error = _fetch_text_document(url)
        elif kind in {"html_content", "html_summary"}:
            text, error = _fetch_html_document(url)
        elif kind == "pdf_text":
            text, error = _fetch_pdf_document(url)
        else:
            text, error = None, f"Unsupported remote fetch strategy: {kind}."
        if text:
            parts.append(_decorate_remote_fragment(url, text) if len(urls) > 1 else text)
            continue
        if error:
            errors.append(error)
    if parts:
        return "\n\n".join(parts), None
    if not errors:
        return None, "No text could be extracted from the remote candidate URLs."
    return None, "; ".join(errors[:3])


def _fetch_text_document(url: str) -> tuple[str | None, str | None]:
    parsed = urlparse(url)
    lower_path = parsed.path.lower()
    request = Request(url, headers={"User-Agent": "AutoStats-Agent/0.1"})
    try:
        with urlopen(request, timeout=20) as response:  # nosec B310 - constrained open-source text fetch
            content_type = response.headers.get_content_type()
            if content_type not in {"text/plain", "text/markdown", "text/x-rst", "application/octet-stream"} and not any(
                lower_path.endswith(extension) for extension in REMOTE_TEXT_EXTENSIONS
            ):
                return None, f"Unsupported content type for text ingestion: {content_type}."
            payload = response.read().decode("utf-8", errors="ignore")
        return payload, None
    except Exception as exc:  # pragma: no cover - network-dependent path
        return None, f"{type(exc).__name__}: {exc}"


def _fetch_html_document(url: str) -> tuple[str | None, str | None]:
    request = Request(url, headers={"User-Agent": "AutoStats-Agent/0.1"})
    try:
        with urlopen(request, timeout=20) as response:  # nosec B310 - constrained open-source HTML fetch
            content_type = response.headers.get_content_type()
            if content_type not in {"text/html", "application/xhtml+xml"} and not url.lower().endswith(".html"):
                return None, f"Unsupported HTML content type for ingestion: {content_type}."
            payload = response.read().decode("utf-8", errors="ignore")
        parser = _MainContentHTMLParser()
        parser.feed(payload)
        parser.close()
        text = parser.extracted_text()
        if not text:
            return None, "Failed to extract meaningful main-content text from the HTML page."
        return text, None
    except Exception as exc:  # pragma: no cover - network-dependent path
        return None, f"{type(exc).__name__}: {exc}"


def _fetch_pdf_document(url: str) -> tuple[str | None, str | None]:
    return None, "PDF extraction support is not available in this environment."


def _candidate_priority(kind: str) -> int:
    priorities = {
        "raw_text": 40,
        "pdf_text": 35,
        "html_content": 30,
        "html_summary": 10,
    }
    return priorities.get(kind, 0)


def _candidate_origin(kind: str) -> str:
    origins = {
        "raw_text": "remote_raw_text",
        "pdf_text": "remote_pdf_text",
        "html_content": "remote_html_text",
        "html_summary": "remote_summary",
    }
    return origins.get(kind, "remote_summary")


def _decorate_remote_fragment(url: str, text: str) -> str:
    label = _remote_fragment_label(url)
    return f"## {label}\n\n{text.strip()}"


def _remote_fragment_label(url: str) -> str:
    parsed = urlparse(url)
    fragment = parsed.path.rstrip("/").split("/")[-1] or parsed.netloc
    cleaned = re.sub(r"\.(html|rst|md|txt)$", "", fragment, flags=re.IGNORECASE)
    cleaned = cleaned.replace("_", " ").replace("-", " ").strip()
    return cleaned or parsed.netloc


def _normalize_source_text(text: str) -> str:
    normalized = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _write_fallback_index(chunks: list[EvidenceChunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.model_dump(), ensure_ascii=False, sort_keys=True) + "\n")


def _write_build_report(report: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8")


def _try_write_chroma(chunks: list[EvidenceChunk]) -> dict:
    """Best-effort Chroma persistence; JSONL remains the required MVP index."""
    return build_chroma_index(chunks)


def _count_report_values(source_reports: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in source_reports:
        value = str(item.get(key, "unknown"))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _count_skip_reasons(source_reports: list[dict]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in source_reports:
        reason = str(item.get("skip_reason") or "").strip()
        if reason:
            counts[reason] += 1
    return dict(counts)


def query_index(query: str, top_k: int = 5) -> list[EvidenceChunk]:
    from autostats_agent.rag.retriever import Retriever

    return Retriever().query(query, top_k=top_k)


class _MainContentHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_stack: list[str] = []
        self._capture_stack: list[str] = []
        self._body_fragments: list[str] = []
        self._main_fragments: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        marker_tokens = self._marker_tokens(attrs)
        if self._skip_stack:
            if lower_tag not in VOID_HTML_TAGS:
                self._skip_stack.append(lower_tag)
            return
        skip_by_marker = bool(marker_tokens & SKIP_CONTENT_TOKENS) and lower_tag not in {"body", "main", "article"}
        if lower_tag in {"script", "style", "noscript", "svg", "head", "meta", "link", "nav", "footer", "aside"} or skip_by_marker:
            if lower_tag not in VOID_HTML_TAGS:
                self._skip_stack.append(lower_tag)
            return
        if self._capture_stack:
            self._capture_stack.append(lower_tag)
        elif lower_tag in {"main", "article", "body"} or marker_tokens & MAIN_CONTENT_TOKENS:
            self._capture_stack.append(lower_tag)
        if lower_tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self._append_break()
            self._append_text("## ")
        elif lower_tag in {"p", "div", "section", "article", "main", "li", "ul", "ol", "table", "tr", "td", "pre", "code", "blockquote", "br"}:
            self._append_break()

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower_tag = tag.lower()
        if lower_tag == "br" and not self._skip_stack:
            self._append_break()

    def handle_endtag(self, tag: str) -> None:
        lower_tag = tag.lower()
        if self._skip_stack:
            self._pop_stack(self._skip_stack, lower_tag)
            return
        if lower_tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "section", "article", "main", "li", "ul", "ol", "table", "tr", "td", "pre", "code", "blockquote"}:
            self._append_break()
        if self._capture_stack:
            self._pop_stack(self._capture_stack, lower_tag)

    def handle_data(self, data: str) -> None:
        if self._skip_stack:
            return
        normalized = " ".join(html.unescape(data).split())
        if normalized:
            self._append_text(normalized)

    def extracted_text(self) -> str:
        main_text = _normalize_source_text("".join(self._main_fragments))
        if len(main_text.split()) >= MIN_RETRIEVAL_WORDS:
            return main_text
        return _normalize_source_text("".join(self._body_fragments))

    def _append_text(self, text: str) -> None:
        self._append_to(self._body_fragments, text)
        if self._capture_stack:
            self._append_to(self._main_fragments, text)

    def _append_break(self) -> None:
        self._append_to(self._body_fragments, "\n")
        if self._capture_stack:
            self._append_to(self._main_fragments, "\n")

    @staticmethod
    def _append_to(fragments: list[str], value: str) -> None:
        if value == "\n":
            if fragments and fragments[-1] != "\n":
                fragments.append("\n")
            return
        if fragments and fragments[-1] not in {"\n", " "}:
            fragments.append(" ")
        fragments.append(value)

    @staticmethod
    def _marker_tokens(attrs: list[tuple[str, str | None]]) -> set[str]:
        values = [str(value or "") for _, value in attrs]
        tokens = set(re.split(r"[^a-z0-9]+", " ".join(values).lower()))
        tokens.discard("")
        return tokens

    @staticmethod
    def _pop_stack(stack: list[str], tag: str) -> None:
        for index in range(len(stack) - 1, -1, -1):
            if stack[index] == tag:
                del stack[index:]
                return
        stack.clear()


if __name__ == "__main__":
    chunks = build_index()
    print(f"Indexed {len(chunks)} chunks into {get_settings().fallback_index_path}")
