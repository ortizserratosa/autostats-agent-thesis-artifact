"""Project paths and runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    rag_sources_dir: Path = PROJECT_ROOT / "data" / "rag_sources"
    registry_path: Path = PROJECT_ROOT / "data" / "rag_sources" / "source_registry.yaml"
    vectorstore_dir: Path = PROJECT_ROOT / "vectorstore"
    fallback_index_path: Path = PROJECT_ROOT / "vectorstore" / "fallback_index.jsonl"
    reports_dir: Path = PROJECT_ROOT / "reports"
    chunk_size: int = 900
    chunk_overlap: int = 120
    retrieval_top_k: int = 8
    random_seed: int = 42
    default_llm_provider: str = "ollama"
    default_retrieval_backend: str = "chroma"
    default_target_coverage: float = 0.9


def get_settings() -> Settings:
    settings = Settings()
    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    settings.rag_sources_dir.mkdir(parents=True, exist_ok=True)
    return settings
