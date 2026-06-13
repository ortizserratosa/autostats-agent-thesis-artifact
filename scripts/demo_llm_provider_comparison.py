#!/usr/bin/env python
"""Compare optional LLM provider behavior with graceful unavailable handling."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.config import get_settings
from autostats_agent.llm.base import LLMConfigurationError, LLMRuntimeError, client_from_env


PROVIDER_NOTES = {
    "ollama": "Local provider: best privacy and low marginal cost, but depends on local model availability and hardware latency.",
    "anthropic": "Hosted provider: useful for critical review and report drafting; requires API key and sends prompts to an external service.",
    "gemini": "Hosted provider: useful for long-context synthesis; supports fallback model configuration for transient failures.",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--providers", nargs="+", default=["ollama", "anthropic", "gemini"])
    parser.add_argument("--prompt", default="Draft one cautious sentence about evidence-grounded statistical recommendations.")
    args = parser.parse_args()

    settings = get_settings()
    results = []
    for provider in args.providers:
        results.append(_probe_provider(provider, args.prompt))

    json_path = settings.reports_dir / "llm_provider_comparison.json"
    md_path = settings.reports_dir / "llm_provider_comparison.md"
    json_path.write_text(json.dumps({"providers": results}, indent=2, sort_keys=True), encoding="utf-8")
    md_path.write_text(_render_markdown(results), encoding="utf-8")
    print(f"provider_comparison_json: {json_path}")
    print(f"provider_comparison_md: {md_path}")
    return 0


def _probe_provider(provider: str, prompt: str) -> dict:
    started = time.perf_counter()
    try:
        client = client_from_env(provider)
        response = client.generate(prompt, temperature=0.0)
        latency = time.perf_counter() - started
        review = ValidatorAgent().review_report_claims(
            response.text,
            retrieved_source_ids=[],
            validator_approved=True,
        )
        return {
            "provider": provider,
            "available": True,
            "requested_model": response.metadata.get("requested_model", response.model),
            "used_model": response.metadata.get("used_model", response.model),
            "fallback_model": response.metadata.get("fallback_model"),
            "fallback_used": response.metadata.get("fallback_used", False),
            "fallback_reason": response.metadata.get("fallback_reason"),
            "latency_seconds": latency,
            "output_length": len(response.text),
            "validator_result": review,
            "unsupported_claims_detected": review["unsupported_claims_detected"],
            "notes": PROVIDER_NOTES.get(provider, ""),
        }
    except (LLMConfigurationError, LLMRuntimeError) as exc:
        return {
            "provider": provider,
            "available": False,
            "requested_model": None,
            "used_model": None,
            "fallback_model": None,
            "fallback_used": False,
            "fallback_reason": str(exc),
            "latency_seconds": time.perf_counter() - started,
            "output_length": 0,
            "validator_result": {"approved": False, "unsupported_claims_detected": []},
            "unsupported_claims_detected": [],
            "notes": PROVIDER_NOTES.get(provider, ""),
        }


def _render_markdown(results: list[dict]) -> str:
    lines = [
        "# LLM Provider Comparison",
        "",
        "| Provider | Available | Requested Model | Used Model | Fallback | Output Length | Notes |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for item in results:
        lines.append(
            f"| {item['provider']} | {item['available']} | {item['requested_model']} | {item['used_model']} | "
            f"{item['fallback_used']} | {item['output_length']} | {item['notes']} |"
        )
    lines.extend(
        [
            "",
            "The deterministic Validator remains final authority; provider output is advisory only.",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
