from __future__ import annotations

from autostats_agent.llm.ollama_client import DEFAULT_OLLAMA_MODEL, OllamaClient, resolve_ollama_model


def test_ollama_defaults_to_gemma3_12b(monkeypatch) -> None:
    monkeypatch.delenv("AUTOSTATS_OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    assert DEFAULT_OLLAMA_MODEL == "gemma3:12b"
    assert resolve_ollama_model() == "gemma3:12b"
    assert OllamaClient().model == "gemma3:12b"


def test_ollama_uses_generic_env_when_project_specific_value_is_absent(monkeypatch) -> None:
    monkeypatch.delenv("AUTOSTATS_OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "fallback-model")

    assert resolve_ollama_model() == "fallback-model"
    assert OllamaClient().model == "fallback-model"


def test_project_specific_ollama_env_wins_when_both_are_set(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "fallback-model")
    monkeypatch.setenv("AUTOSTATS_OLLAMA_MODEL", "project-model")

    assert resolve_ollama_model() == "project-model"
    assert OllamaClient().model == "project-model"