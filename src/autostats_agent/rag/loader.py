"""Source registry loading with a PyYAML-free fallback parser."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autostats_agent.config import get_settings
from autostats_agent.contracts import SourceRecord


_ALIASES = {
    "*metadata_only": "Metadata only unless lawful full text is provided locally by the user or the source is clearly open-access.",
    "*open_access": "Open-access or official public page; ingest only lawful local/open excerpts.",
    "*official_docs": "Official documentation; metadata indexed by default, full content only if mirrored lawfully.",
}

_LIST_KEYS = {"methodology_tags", "objective_tags"}


def load_registry(path: Path | None = None) -> list[SourceRecord]:
    registry_path = path or get_settings().registry_path
    data = _load_yaml_like(registry_path)
    return [SourceRecord(**_normalize_source(item)) for item in data.get("sources", [])]


def _normalize_source(item: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    if "authors_or_organization" not in normalized:
        normalized["authors_or_organization"] = normalized.get("authors_or_org", "")
    if "authors_or_org" not in normalized:
        normalized["authors_or_org"] = normalized.get("authors_or_organization", "")
    normalized.setdefault("objective_tags", [])
    normalized.setdefault("software_ecosystem", _infer_software_ecosystem(normalized))
    normalized.setdefault("local_path", "")
    normalized.setdefault("ingestion_method", "metadata_registry")
    normalized["ingestion_status"] = _normalize_status(
        str(normalized.get("ingestion_status", "metadata_only")),
        str(normalized.get("source_type", "")),
    )
    return normalized


def _normalize_status(status: str, source_type: str) -> str:
    mapping = {
        "skipped_metadata_only": "metadata_only",
        "pending": "metadata_only",
        "ingested": "ingested_text",
    }
    if status in mapping:
        return mapping[status]
    if status:
        return status
    if source_type in {"docs", "tutorial"}:
        return "official_docs_pending_ingestion"
    return "metadata_only"


def _infer_software_ecosystem(item: dict[str, Any]) -> str:
    source_id = str(item.get("source_id", "")).lower()
    title = str(item.get("title", "")).lower()
    if source_id.startswith("r_") or "cran" in title or "tidymodels" in title:
        return "r"
    python_markers = [
        "sklearn",
        "scikit",
        "statsmodels",
        "pymc",
        "xgboost",
        "lightgbm",
        "catboost",
        "lifelines",
        "mapie",
        "pygam",
        "econml",
        "dowhy",
        "causalml",
        "shap",
        "pandas",
        "numpy",
        "scipy",
    ]
    if any(marker in source_id or marker in title for marker in python_markers):
        return "python"
    return "general"


def _load_yaml_like(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict) and "sources" in loaded:
            return loaded
    except Exception:
        pass
    return {"sources": _parse_inline_registry(text)}


def _parse_inline_registry(text: str) -> list[dict[str, Any]]:
    block_records = _parse_block_registry(text)
    if block_records:
        return block_records

    records: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("- {") or not line.endswith("}"):
            continue
        records.append(_parse_inline_map(line[2:]))
    return records


def _parse_block_registry(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    start_index = -1
    for index, raw_line in enumerate(lines):
        if raw_line.strip() == "sources:":
            start_index = index + 1
            break
    if start_index < 0:
        return []

    records: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    current_key: str | None = None
    for raw_line in lines[start_index:]:
        if not raw_line.strip():
            continue
        stripped = raw_line.lstrip()
        indent = len(raw_line) - len(stripped)

        if indent == 0 and stripped.startswith("- "):
            if current is not None:
                records.append(current)
            current = {}
            current_key = None
            key, raw_value = stripped[2:].split(":", 1)
            key = key.strip()
            value = raw_value.strip()
            current[key] = _parse_scalar(value) if value else ""
            current_key = key
            continue

        if current is None:
            continue

        if indent == 2 and stripped.startswith("- ") and current_key in _LIST_KEYS:
            current.setdefault(current_key, []).append(_parse_scalar(stripped[2:].strip()))
            continue

        if indent == 2 and ":" in stripped:
            key, raw_value = stripped.split(":", 1)
            key = key.strip()
            value = raw_value.strip()
            if key in _LIST_KEYS:
                parsed = _parse_scalar(value) if value else []
                current[key] = parsed if isinstance(parsed, list) else [parsed]
            else:
                current[key] = _parse_scalar(value) if value else ""
            current_key = key
            continue

        if indent >= 4 and current_key:
            if current_key in _LIST_KEYS:
                continue
            existing = str(current.get(current_key, "")).strip()
            addition = stripped.strip()
            current[current_key] = f"{existing} {addition}".strip() if existing else addition

    if current is not None:
        records.append(current)
    return records


def _parse_inline_map(value: str) -> dict[str, Any]:
    inner = value.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1]
    result: dict[str, Any] = {}
    for item in _split_top_level(inner):
        key, raw_value = item.split(":", 1)
        result[key.strip()] = _parse_scalar(raw_value.strip())
    return result


def _split_top_level(value: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    bracket_depth = 0
    in_quote = False
    escape = False
    for char in value:
        if escape:
            current.append(char)
            escape = False
            continue
        if char == "\\":
            current.append(char)
            escape = True
            continue
        if char == '"':
            current.append(char)
            in_quote = not in_quote
            continue
        if not in_quote and char == "[":
            bracket_depth += 1
        elif not in_quote and char == "]":
            bracket_depth -= 1
        if not in_quote and bracket_depth == 0 and char == delimiter:
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current).strip())
    return parts


def _parse_scalar(value: str) -> Any:
    if value in _ALIASES:
        return _ALIASES[value]
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item.strip()) for item in _split_top_level(inner)]
    if value.lower() in {"null", "none"}:
        return None
    try:
        return int(value)
    except ValueError:
        return value
