"""Shared LLM interfaces and helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class LLMConfigurationError(RuntimeError):
    """Raised when a provider is not configured."""


class LLMRuntimeError(RuntimeError):
    """Raised when a configured provider call fails."""

    def __init__(self, message: str, *, fallback_eligible: bool = False, metadata: dict | None = None) -> None:
        super().__init__(message)
        self.fallback_eligible = fallback_eligible
        self.metadata = metadata or {}


@dataclass(frozen=True)
class LLMResponse:
    text: str
    provider: str
    model: str
    metadata: dict = field(default_factory=dict)


class LLMClient(Protocol):
    provider: str
    model: str

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> LLMResponse:
        ...


def generation_mode() -> str:
    return os.getenv("AUTOSTATS_GENERATION_MODE", "deterministic").strip().lower()


def provider_from_env(default: str = "ollama") -> str:
    load_local_env()
    return os.getenv("AUTOSTATS_LLM_PROVIDER", default).strip().lower()


def client_from_env(provider: str | None = None, model: str | None = None) -> LLMClient:
    load_local_env()
    provider = (provider or provider_from_env()).lower()
    if provider == "ollama":
        from autostats_agent.llm.ollama_client import OllamaClient

        return OllamaClient(model=model)
    if provider == "anthropic":
        from autostats_agent.llm.anthropic_client import AnthropicClient

        return AnthropicClient(model=model)
    if provider == "gemini":
        from autostats_agent.llm.gemini_client import GeminiClient

        return GeminiClient(model=model)
    raise LLMConfigurationError(f"Unsupported LLM provider: {provider}")


def load_local_env(path: str | Path = ".env.local") -> None:
    """Load local env values if present without logging or overriding real env vars."""

    env_path = Path(path)
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
