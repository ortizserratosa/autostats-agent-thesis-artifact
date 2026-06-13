"""Lexical fallback retriever over the local evidence index."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from autostats_agent.config import get_settings
from autostats_agent.contracts import EvidenceChunk


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "should",
    "so",
    "that",
    "the",
    "to",
    "under",
    "use",
    "using",
    "what",
    "when",
    "with",
    "you",
    "your",
}


def tokenize(text: str) -> list[str]:
    return [
        token.lower()
        for token in TOKEN_RE.findall(text)
        if len(token) > 1 and token.lower() not in STOPWORDS
    ]


class Retriever:
    def __init__(self, index_path: Path | None = None) -> None:
        self.settings = get_settings()
        self.index_path = index_path or self.settings.fallback_index_path
        if not self.index_path.exists():
            from autostats_agent.ingest import build_index

            build_index()
        self.chunks = self._load_chunks()
        self._doc_freq = self._document_frequencies()

    def query(self, query: str, top_k: int | None = None) -> list[EvidenceChunk]:
        top_k = top_k or self.settings.retrieval_top_k
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_counts = Counter(query_tokens)
        scored: list[EvidenceChunk] = []
        total_docs = max(len(self.chunks), 1)
        for chunk in self.chunks:
            text_tokens = tokenize(chunk.text)
            metadata_tokens = tokenize(
                " ".join(
                    [
                        chunk.title,
                        chunk.source_id.replace("_", " "),
                        " ".join(chunk.methodology_tags),
                        " ".join(chunk.objective_tags),
                    ]
                )
            )
            chunk_tokens = text_tokens + metadata_tokens
            chunk_counts = Counter(chunk_tokens)
            metadata_counts = Counter(metadata_tokens)
            doc_length = max(len(chunk_tokens), 1)
            score = 0.0
            for token, q_count in query_counts.items():
                if token not in chunk_counts:
                    continue
                idf = math.log((1 + total_docs) / (1 + self._doc_freq.get(token, 0))) + 1
                tf = chunk_counts[token] / math.sqrt(doc_length)
                score += q_count * tf * idf
                if token in metadata_counts:
                    score += 2.0 * idf
            if score > 0:
                boosted = EvidenceChunk(**chunk.model_dump())
                boosted.score = round(score, 6)
                scored.append(boosted)
        ranked = sorted(scored, key=lambda item: item.score, reverse=True)
        return self._diversified_top_k(ranked, top_k)

    def _load_chunks(self) -> list[EvidenceChunk]:
        chunks = []
        with self.index_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    chunks.append(EvidenceChunk(**json.loads(line)))
        return chunks

    def _document_frequencies(self) -> dict[str, int]:
        frequencies: Counter[str] = Counter()
        for chunk in self.chunks:
            frequencies.update(
                set(
                    tokenize(
                        " ".join(
                            [
                                chunk.title,
                                chunk.source_id.replace("_", " "),
                                chunk.text,
                                " ".join(chunk.methodology_tags),
                                " ".join(chunk.objective_tags),
                            ]
                        )
                    )
                )
            )
        return dict(frequencies)

    @staticmethod
    def _diversified_top_k(ranked: list[EvidenceChunk], top_k: int) -> list[EvidenceChunk]:
        if top_k <= 0 or len(ranked) <= top_k:
            return ranked[:top_k]
        max_per_source = 1 if top_k <= 5 else 2
        selected: list[EvidenceChunk] = []
        per_source: Counter[str] = Counter()
        for chunk in ranked:
            if per_source[chunk.source_id] >= max_per_source:
                continue
            selected.append(chunk)
            per_source[chunk.source_id] += 1
            if len(selected) == top_k:
                return selected
        selected_ids = {chunk.chunk_id for chunk in selected}
        for chunk in ranked:
            if chunk.chunk_id in selected_ids:
                continue
            selected.append(chunk)
            if len(selected) == top_k:
                break
        return selected
