"""Gemini provider adapter."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request

from autostats_agent.llm.base import LLMConfigurationError, LLMResponse, LLMRuntimeError


class GeminiClient:
    provider = "gemini"

    def __init__(self, model: str | None = None, timeout_seconds: int = 90) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise LLMConfigurationError("GEMINI_API_KEY is not set. Use deterministic mode or configure the key.")
        self.requested_model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
        self.fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-pro")
        self.model = self.requested_model
        self.timeout_seconds = timeout_seconds

    def generate(self, prompt: str, *, system: str | None = None, temperature: float = 0.0) -> LLMResponse:
        full_prompt = f"{system}\n\n{prompt}" if system else prompt
        payload = {
            "contents": [{"parts": [{"text": full_prompt}]}],
            "generationConfig": {"temperature": temperature},
        }
        try:
            data = self._call_model(self.requested_model, payload)
            used_model = self.requested_model
            fallback_used = False
            fallback_reason = None
        except LLMRuntimeError as exc:
            if not exc.fallback_eligible or not self.fallback_model or self.fallback_model == self.requested_model:
                raise
            data = self._call_model(self.fallback_model, payload)
            used_model = self.fallback_model
            fallback_used = True
            fallback_reason = str(exc)
        candidates = data.get("candidates", [])
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "\n".join(part.get("text", "") for part in parts)
        self.model = used_model
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=used_model,
            metadata={
                "requested_model": self.requested_model,
                "used_model": used_model,
                "fallback_model": self.fallback_model,
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
                "candidate_count": len(candidates),
            },
        )

    def _call_model(self, model: str, payload: dict) -> dict:
        model_path = urllib.parse.quote(model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_path}:generateContent?key={self.api_key}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            fallback_eligible = exc.code in {429, 503}
            raise LLMRuntimeError(
                f"Gemini HTTP {exc.code} for {model}: {body[:500]}",
                fallback_eligible=fallback_eligible,
                metadata={"status_code": exc.code, "body": body[:1000], "model": model},
            ) from exc
        except TimeoutError as exc:
            raise LLMRuntimeError(
                f"Gemini timeout for {model}: {exc}",
                fallback_eligible=True,
                metadata={"model": model},
            ) from exc
        except urllib.error.URLError as exc:
            raise LLMRuntimeError(
                f"Gemini network error for {model}: {exc}",
                fallback_eligible=True,
                metadata={"model": model},
            ) from exc
        except json.JSONDecodeError as exc:
            raise LLMRuntimeError(
                f"Gemini returned malformed JSON for {model}: {exc}",
                fallback_eligible=False,
                metadata={"model": model},
            ) from exc
