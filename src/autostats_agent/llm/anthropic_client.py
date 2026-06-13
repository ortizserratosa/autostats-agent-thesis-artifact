"""Anthropic provider adapter."""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request

from autostats_agent.llm.base import LLMConfigurationError, LLMResponse, LLMRuntimeError


class AnthropicClient:
    provider = "anthropic"

    def __init__(self, model: str | None = None, timeout_seconds: float = 90) -> None:
        self.api_key = os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise LLMConfigurationError("ANTHROPIC_API_KEY is not set. Use deterministic mode or configure the key.")
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5")
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> LLMResponse:
        started = time.perf_counter()
        payload = {
            "model": self.model,
            "max_tokens": 1200,
            "temperature": temperature,
            "system": system or "",
            "messages": [{"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            error_kind, error_message = _extract_http_error_details(body)
            message = f"Anthropic HTTP {exc.code}"
            if error_kind:
                message += f" ({error_kind})"
            if error_message:
                message += f": {error_message}"
            raise LLMRuntimeError(
                _redact_sensitive_text(message, self.api_key),
                fallback_eligible=exc.code in {408, 429, 500, 502, 503, 504},
                metadata={
                    "error_type": "provider_http_error",
                    "provider": self.provider,
                    "status_code": exc.code,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                },
            ) from exc
        except (TimeoutError, socket.timeout) as exc:
            raise LLMRuntimeError(
                f"Anthropic request timed out after {self.timeout_seconds} seconds.",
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
                    f"Anthropic request timed out after {self.timeout_seconds} seconds.",
                    fallback_eligible=True,
                    metadata={
                        "error_type": "provider_timeout",
                        "provider": self.provider,
                        "provider_duration_seconds": round(time.perf_counter() - started, 6),
                        "provider_timeout_seconds": self.timeout_seconds,
                    },
                ) from exc
            reason = _redact_sensitive_text(str(exc.reason), self.api_key)
            raise LLMRuntimeError(
                f"Anthropic network error: {reason}",
                fallback_eligible=True,
                metadata={
                    "error_type": "provider_network_error",
                    "provider": self.provider,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                },
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMRuntimeError(
                "Anthropic returned malformed JSON.",
                fallback_eligible=False,
                metadata={
                    "error_type": "provider_unexpected_error",
                    "provider": self.provider,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                },
            ) from exc
        except Exception as exc:
            raise LLMRuntimeError(
                f"Anthropic unexpected error: {_redact_sensitive_text(str(exc), self.api_key)}",
                fallback_eligible=False,
                metadata={
                    "error_type": "provider_unexpected_error",
                    "provider": self.provider,
                    "provider_duration_seconds": round(time.perf_counter() - started, 6),
                },
            ) from exc
        text_parts = [part.get("text", "") for part in data.get("content", []) if part.get("type") == "text"]
        usage = data.get("usage") or {}
        return LLMResponse(
            text="\n".join(text_parts),
            provider=self.provider,
            model=self.model,
            metadata={
                "id": data.get("id"),
                "requested_model": self.model,
                "used_model": self.model,
                "fallback_model": None,
                "fallback_used": False,
                "fallback_reason": None,
                "provider_status": "provider_success",
                "provider_duration_seconds": round(time.perf_counter() - started, 6),
                "token_usage": {
                    "prompt_tokens": usage.get("input_tokens"),
                    "completion_tokens": usage.get("output_tokens"),
                    "total_tokens": (
                        usage.get("input_tokens") + usage.get("output_tokens")
                        if usage.get("input_tokens") is not None and usage.get("output_tokens") is not None
                        else None
                    ),
                },
                "token_usage_unavailable_reason": None if usage else "Anthropic did not return usage metadata for this call.",
            },
        )


def _extract_http_error_details(body: str) -> tuple[str | None, str | None]:
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return None, None
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return None, None
    error_kind = error.get("type")
    error_message = error.get("message")
    if isinstance(error_message, str):
        error_message = error_message.strip()[:240]
    else:
        error_message = None
    return error_kind if isinstance(error_kind, str) and error_kind.strip() else None, error_message


def _is_timeout_reason(reason: object) -> bool:
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return True
    lowered = str(reason).strip().lower()
    return bool(lowered) and "timed out" in lowered


def _redact_sensitive_text(text: str, api_key: str | None) -> str:
    cleaned = text
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    return cleaned
