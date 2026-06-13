from __future__ import annotations

import pytest

from autostats_agent.agents.scientific_writer import ScientificWriterAgent
from autostats_agent.llm.base import LLMConfigurationError, LLMRuntimeError, client_from_env


def test_deterministic_writer_records_llm_metadata() -> None:
    draft, metadata = ScientificWriterAgent().draft(
        recommendation="ridge",
        source_ids=["sklearn_ridge_docs", "statsmodels_regression_diagnostics"],
        diagnostics={"max_vif": 42.0, "breusch_pagan_pvalue": 0.01, "leakage_features_detected": ["leakage_proxy"]},
        validator_report={"approved": True, "blocked_recommendations": []},
        generation_mode="deterministic",
    )
    assert "Ridge is recommended only as a conservative" in draft
    assert metadata["generation_mode"] == "deterministic"
    assert metadata["provider"] is None
    assert metadata["validator_approved"] is True
    assert metadata["prompt_template_id"] == "scientific_report_v1"
    assert metadata["fallback_used"] is False


def test_missing_anthropic_key_fails_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    with pytest.raises(LLMConfigurationError):
        client_from_env("anthropic")


def test_missing_gemini_key_fails_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(LLMConfigurationError):
        client_from_env("gemini")


def test_gemini_transient_failure_uses_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import urllib.error
    from io import BytesIO

    from autostats_agent.llm.gemini_client import GeminiClient

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-pro-preview")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-pro")
    calls: list[str] = []

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "Fallback draft grounded in retrieved evidence."}]}}
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout=90):
        url = request.full_url
        calls.append(url)
        if "gemini-3.1-pro-preview" in url:
            raise urllib.error.HTTPError(
                url,
                503,
                "Service Unavailable",
                hdrs=None,
                fp=BytesIO(b'{"error":{"message":"temporary unavailable"}}'),
            )
        return FakeResponse()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    response = GeminiClient().generate("hello")
    assert response.text.startswith("Fallback draft")
    assert response.model == "gemini-2.5-pro"
    assert response.metadata["requested_model"] == "gemini-3.1-pro-preview"
    assert response.metadata["used_model"] == "gemini-2.5-pro"
    assert response.metadata["fallback_used"] is True
    assert response.metadata["candidate_count"] == 1
    assert len(calls) == 2


def test_gemini_bad_request_does_not_use_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error
    from io import BytesIO

    from autostats_agent.llm.gemini_client import GeminiClient

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "bad-request-model")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-pro")
    calls: list[str] = []

    def fake_urlopen(request, timeout=90):
        calls.append(request.full_url)
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "Bad Request",
            hdrs=None,
            fp=BytesIO(b'{"error":{"message":"malformed request"}}'),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMRuntimeError) as exc_info:
        GeminiClient().generate("hello")
    assert "Gemini HTTP 400" in str(exc_info.value)
    assert "malformed request" in str(exc_info.value)
    assert exc_info.value.fallback_eligible is False
    assert len(calls) == 1


def test_anthropic_timeout_is_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    from autostats_agent.llm.anthropic_client import AnthropicClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    def fake_urlopen(request, timeout=90):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMRuntimeError) as exc_info:
        AnthropicClient(timeout_seconds=3).generate("hello")

    assert "timed out after 3 seconds" in str(exc_info.value)
    assert exc_info.value.metadata["error_type"] == "provider_timeout"
    assert exc_info.value.metadata["provider"] == "anthropic"


def test_ollama_timeout_is_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    from autostats_agent.llm.ollama_client import OllamaClient

    def fake_urlopen(request, timeout=90):
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMRuntimeError) as exc_info:
        OllamaClient(timeout_seconds=5).generate("hello")

    assert str(exc_info.value) == "Ollama call failed: timed out"
    assert exc_info.value.metadata["error_type"] == "provider_timeout"
    assert exc_info.value.metadata["provider"] == "ollama"
    assert exc_info.value.metadata["provider_timeout_seconds"] == 5


def test_anthropic_network_error_is_classified(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error

    from autostats_agent.llm.anthropic_client import AnthropicClient

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    def fake_urlopen(request, timeout=90):
        raise urllib.error.URLError("connection reset by peer")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMRuntimeError) as exc_info:
        AnthropicClient().generate("hello")

    assert "network error" in str(exc_info.value).lower()
    assert exc_info.value.metadata["error_type"] == "provider_network_error"


def test_anthropic_http_error_redacts_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.error
    from io import BytesIO

    from autostats_agent.llm.anthropic_client import AnthropicClient

    secret = "super-secret-anthropic-key"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)

    def fake_urlopen(request, timeout=90):
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "Unauthorized",
            hdrs=None,
            fp=BytesIO(
                (
                    '{"error":{"type":"authentication_error","message":"invalid credential '
                    + secret
                    + '"}}'
                ).encode("utf-8")
            ),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMRuntimeError) as exc_info:
        AnthropicClient().generate("hello")

    assert exc_info.value.metadata["error_type"] == "provider_http_error"
    assert exc_info.value.metadata["status_code"] == 401
    assert secret not in str(exc_info.value)
