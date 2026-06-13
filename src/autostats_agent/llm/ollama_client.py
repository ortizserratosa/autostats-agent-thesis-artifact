"""Ollama local provider adapter."""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request

from autostats_agent.llm.base import LLMResponse, LLMRuntimeError


DEFAULT_OLLAMA_MODEL = "gemma3:12b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 600


def resolve_ollama_model(model: str | None = None) -> str:
    return model or os.getenv("AUTOSTATS_OLLAMA_MODEL") or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL


class OllamaClient:
    provider = "ollama"

    def __init__(self, model: str | None = None, base_url: str | None = None, timeout_seconds: int = DEFAULT_OLLAMA_TIMEOUT_SECONDS) -> None:
        self.model = resolve_ollama_model(model)
        self.base_url = (base_url or os.getenv("AUTOSTATS_OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> LLMResponse:
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system or "",
            "stream": False,
            "options": {"temperature": temperature},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (TimeoutError, socket.timeout) as exc:
            raise LLMRuntimeError(
                "Ollama call failed: timed out",
                fallback_eligible=True,
                metadata={
                    "error_type": "provider_timeout",
                    "provider": self.provider,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                    "provider_timeout_seconds": self.timeout_seconds,
                },
            ) from exc
        except urllib.error.URLError as exc:
            if _is_timeout_reason(exc.reason):
                raise LLMRuntimeError(
                    "Ollama call failed: timed out",
                    fallback_eligible=True,
                    metadata={
                        "error_type": "provider_timeout",
                        "provider": self.provider,
                        "provider_duration_seconds": round(time.perf_counter() - started, 6),
                        "provider_timeout_seconds": self.timeout_seconds,
                    },
                ) from exc
            raise LLMRuntimeError(
                f"Ollama call failed: {exc.reason}",
                fallback_eligible=True,
                metadata={
                    "error_type": "provider_network_error",
                    "provider": self.provider,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                },
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMRuntimeError(
                "Ollama call failed: malformed JSON response",
                fallback_eligible=False,
                metadata={
                    "error_type": "provider_unexpected_error",
                    "provider": self.provider,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                },
            ) from exc
        return LLMResponse(
            text=data.get("response", ""),
            provider=self.provider,
            model=self.model,
            metadata={
                "base_url": self.base_url,
                "done": data.get("done", False),
                "requested_model": self.model,
                "used_model": self.model,
                "fallback_model": None,
                "fallback_used": False,
                "fallback_reason": None,
                "provider_status": "provider_success",
                "provider_duration_seconds": round(time.perf_counter() - started, 6),
                "token_usage": {
                    "prompt_tokens": data.get("prompt_eval_count"),
                    "completion_tokens": data.get("eval_count"),
                    "total_tokens": (
                        data.get("prompt_eval_count") + data.get("eval_count")
                        if data.get("prompt_eval_count") is not None and data.get("eval_count") is not None
                        else None
                    ),
                },
                "token_usage_unavailable_reason": None
                if data.get("prompt_eval_count") is not None or data.get("eval_count") is not None
                else "Ollama did not return token counts for this call.",
                "provider_duration_seconds": _nanoseconds_to_seconds(data.get("total_duration")),
                "load_duration_seconds": _nanoseconds_to_seconds(data.get("load_duration")),
                "prompt_eval_duration_seconds": _nanoseconds_to_seconds(data.get("prompt_eval_duration")),
                "eval_duration_seconds": _nanoseconds_to_seconds(data.get("eval_duration")),
            },
        )


def _nanoseconds_to_seconds(value):
    if value is None:
        return None
    try:
        return float(value) / 1_000_000_000.0
    except (TypeError, ValueError):
        return None


def _is_timeout_reason(reason: object) -> bool:
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return True
    lowered = str(reason).strip().lower()
    return bool(lowered) and "timed out" in lowered
