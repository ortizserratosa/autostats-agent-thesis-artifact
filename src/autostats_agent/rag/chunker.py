"""Simple deterministic chunking for local source text and metadata."""

from __future__ import annotations

import re

from autostats_agent.contracts import EvidenceChunk, SourceRecord
from autostats_agent.evidence.provenance import MIN_RETRIEVAL_WORDS


MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+")
RST_ADORNMENT_RE = re.compile(r"^[=\-~`:\'^\"_*+#]{3,}\s*$")


def source_metadata_text(source: SourceRecord) -> str:
    tags = ", ".join(source.methodology_tags)
    return (
        f"{source.title}. Authors or organization: {source.authors_label}. "
        f"Year: {source.year}. Source type: {source.source_type}. "
        f"Reliability tier: {source.reliability_tier}. Methodology tags: {tags}. "
        f"Software ecosystem: {source.software_ecosystem}. "
        f"Ingestion status: {source.ingestion_status}. "
        f"Notes: {source.notes}. URL: {source.url}."
    )


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    blocks = _section_blocks(text)
    if not blocks:
        normalized = " ".join(text.split())
        return [normalized] if normalized else []

    if sum(len(block) for block in blocks) <= chunk_size:
        return [_join_blocks(blocks)]

    chunks: list[str] = []
    current_blocks: list[str] = []
    current_length = 0
    for block in blocks:
        separator = 2 if current_blocks else 0
        candidate_length = current_length + separator + len(block)
        if current_blocks and candidate_length > chunk_size:
            chunk = _join_blocks(current_blocks)
            chunks.append(chunk)
            carry = _overlap_tail(chunk, overlap)
            current_blocks = [carry, block] if carry else [block]
            current_length = len(_join_blocks(current_blocks))
            continue
        current_blocks.append(block)
        current_length = candidate_length
    if current_blocks:
        chunks.append(_join_blocks(current_blocks))
    return chunks


def chunks_for_source(
    source: SourceRecord,
    text: str,
    chunk_size: int = 900,
    overlap: int = 120,
    *,
    provenance_type: str | None = None,
    text_representation: str | None = None,
    source_word_count: int | None = None,
    retrieval_ready: bool | None = None,
) -> list[EvidenceChunk]:
    chunks = []
    for index, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
        chunk_word_count = len(chunk.split())
        chunks.append(
            EvidenceChunk(
                chunk_id=f"{source.source_id}:{index:04d}",
                source_id=source.source_id,
                title=source.title,
                text=chunk,
                methodology_tags=source.methodology_tags,
                objective_tags=source.objective_tags,
                software_ecosystem=source.software_ecosystem,
                reliability_tier=source.reliability_tier,
                evidence_status=source.ingestion_status,
                local_path=source.local_path,
                provenance_type=provenance_type or source.provenance_type,
                text_representation=text_representation or source.text_representation,
                source_word_count=source_word_count or len(text.split()),
                chunk_word_count=chunk_word_count,
                retrieval_ready=bool(retrieval_ready) and chunk_word_count >= MIN_RETRIEVAL_WORDS,
                score=0.0,
            )
        )
    return chunks


def _section_blocks(text: str) -> list[str]:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[str] = []
    paragraph: list[str] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if not stripped:
            _flush_paragraph(paragraph, blocks)
            index += 1
            continue
        if next_line and RST_ADORNMENT_RE.match(next_line):
            _flush_paragraph(paragraph, blocks)
            blocks.append(f"## {stripped}")
            index += 2
            continue
        if MARKDOWN_HEADING_RE.match(stripped):
            _flush_paragraph(paragraph, blocks)
            blocks.append(f"## {MARKDOWN_HEADING_RE.sub('', stripped).strip()}")
            index += 1
            continue
        paragraph.append(stripped)
        index += 1
    _flush_paragraph(paragraph, blocks)
    return [block for block in blocks if block]


def _flush_paragraph(paragraph: list[str], blocks: list[str]) -> None:
    if not paragraph:
        return
    blocks.append(" ".join(" ".join(paragraph).split()))
    paragraph.clear()


def _join_blocks(blocks: list[str]) -> str:
    return "\n\n".join(block.strip() for block in blocks if block.strip())


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    first_space = tail.find(" ")
    if first_space != -1:
        tail = tail[first_space + 1 :]
    normalized = " ".join(tail.split())
    return normalized if len(normalized.split()) >= 8 else ""
