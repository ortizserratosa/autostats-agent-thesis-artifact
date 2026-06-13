"""Natural-language intent extraction for advisor-driven recommendations."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from autostats_agent.contracts import UserIntentProfile, model_to_dict
from autostats_agent.llm.base import LLMClient, LLMConfigurationError, LLMRuntimeError


DEFAULT_ADVISOR_MODEL = "deepseek-r1:32b"
PRIORITY_VALUES = {"low", "medium", "high", "unclear"}
SOFTWARE_VALUES = {"python", "r", "no_preference", "unclear"}
AUDIENCE_VALUES = {"technical", "nontechnical", "mixed", "unclear"}
RISK_VALUES = {"low", "medium", "high", "unclear"}
FORBIDDEN_INTENT_MODEL_FIELDS = {
    "recommended_model",
    "recommend_model",
    "primary_model",
    "model",
    "model_family",
    "advisor_recommended_model",
    "statistical_model",
    "use_model",
}


class IntentSchemaError(ValueError):
    """Raised when an intent payload violates the preference-only contract."""


class UserIntentAgent:
    """Extract a rich preference profile without selecting a statistical model."""

    def extract(
        self,
        request: str,
        *,
        client: LLMClient | None = None,
        advisor_provider_requested: str | None = "ollama",
        advisor_model_requested: str | None = DEFAULT_ADVISOR_MODEL,
        temperature: float = 0.0,
    ) -> tuple[UserIntentProfile, dict[str, Any]]:
        started = time.perf_counter()
        fallback = heuristic_intent_profile(
            request,
            advisor_provider_requested=advisor_provider_requested,
            advisor_model_requested=advisor_model_requested,
        )
        metadata: dict[str, Any] = {
            "advisor_provider_requested": advisor_provider_requested,
            "advisor_model_requested": advisor_model_requested,
            "advisor_provider_used": getattr(client, "provider", None),
            "advisor_model_used": getattr(client, "model", None),
            "intent_extraction_method": "heuristic_fallback",
            "intent_extraction_available": client is not None,
            "intent_extraction_latency_seconds": None,
            "intent_extraction_schema_warnings": [],
            "intent_extraction_error": None,
        }
        if client is None:
            metadata["intent_extraction_latency_seconds"] = round(time.perf_counter() - started, 6)
            return fallback, metadata

        prompt = _intent_prompt(request)
        try:
            response = client.generate(prompt, system=_intent_system_prompt(), temperature=temperature)
            payload, parse_method = parse_json_object(response.text)
            profile = profile_from_payload(
                payload,
                fallback=fallback,
                extraction_method=parse_method,
                advisor_provider_requested=advisor_provider_requested,
                advisor_model_requested=advisor_model_requested,
                advisor_provider_used=response.provider,
                advisor_model_used=response.model,
            )
        except (LLMConfigurationError, LLMRuntimeError, json.JSONDecodeError, IntentSchemaError, TypeError, ValueError) as exc:
            fallback.schema_warnings = list(fallback.schema_warnings) + [f"intent_extraction_fallback: {type(exc).__name__}"]
            metadata["intent_extraction_error"] = str(exc)
            profile = fallback
        else:
            metadata.update(response.metadata)
            metadata["advisor_provider_used"] = response.provider
            metadata["advisor_model_used"] = response.model
            metadata["intent_extraction_method"] = profile.extraction_method
            metadata["intent_extraction_schema_warnings"] = list(profile.schema_warnings)
        metadata["intent_extraction_latency_seconds"] = round(time.perf_counter() - started, 6)
        return profile, metadata


def heuristic_intent_profile(
    request: str,
    *,
    advisor_provider_requested: str | None = None,
    advisor_model_requested: str | None = None,
) -> UserIntentProfile:
    text = f" {request.lower()} "
    requested_outputs: list[str] = ["model_recommendation", "software_workflow"]
    constraints: list[str] = []
    negative: list[str] = []
    ambiguities: list[str] = []
    evidence_needed: list[str] = ["executor_metrics", "model_documentation"]

    performance = "high" if any(marker in text for marker in ["most accurate", "accuracy", "best rmse", "lowest rmse", "predictive performance"]) else "medium"
    interpretability = "high" if any(marker in text for marker in ["explainable", "interpretable", "interpretability", "manager", "non-technical", "nontechnical"]) else "medium"
    robustness = "high" if any(marker in text for marker in ["robust", "conservative", "defensible", "avoid overclaiming", "do not overclaim"]) else "medium"
    simplicity = "high" if any(marker in text for marker in ["simple", "simpler", "easy to explain"]) else "medium"
    uncertainty = "high" if any(marker in text for marker in ["interval", "uncertainty", "coverage", "confidence"]) else "medium"

    if "black-box" in text or "black box" in text:
        negative.append("Avoid a black-box model unless the predictive gain is substantial.")
        interpretability = "high" if interpretability == "medium" else interpretability
    if "unless the gain is substantial" in text or "gain is substantial" in text:
        constraints.append("Use a more complex model only if the executor shows a material predictive gain.")
    if "avoid overclaiming" in text or "conservative" in text or "defensible" in text:
        constraints.append("Keep claims conservative and explicitly state limitations.")
    if any(marker in text for marker in ["prediction interval", "prediction intervals", "90 percent", "90%", "coverage"]):
        requested_outputs.append("prediction_intervals")
        evidence_needed.extend(["conformal_prediction_evidence", "coverage_caveats"])
    if "diagnostic" in text:
        requested_outputs.append("diagnostics")
    if "evidence" in text or "source" in text or "citation" in text:
        requested_outputs.append("evidence_ids")

    software = "unclear"
    if any(marker in text for marker in [" in r ", " prefer r", " r workflow", " tidymodels", " glmnet", " rstudio"]):
        software = "r"
        constraints.append("Prefer an R implementation path.")
    elif any(marker in text for marker in [" python", " scikit", " sklearn", " statsmodels", " prefer python"]):
        software = "python"
        constraints.append("Prefer a Python implementation path.")
    else:
        software = "no_preference"

    audience = "unclear"
    if any(marker in text for marker in ["non-technical", "nontechnical", "manager", "executive"]):
        audience = "nontechnical"
    elif any(marker in text for marker in ["technical", "data scientist", "statistician", "developer"]):
        audience = "technical"
    elif any(marker in text for marker in ["mixed audience", "both technical and nontechnical"]):
        audience = "mixed"

    risk = "low" if robustness == "high" or any(marker in text for marker in ["conservative", "avoid overclaiming"]) else "medium"
    if "target" not in text and "predict" in text:
        ambiguities.append("The request mentions prediction but may rely on the separate target-column input.")

    style_bits: list[str] = []
    if performance == "high":
        style_bits.append("performance-sensitive")
    if interpretability == "high":
        style_bits.append("explainability-aware")
    if robustness == "high":
        style_bits.append("conservative")
    if uncertainty == "high":
        style_bits.append("interval-aware")
    if software == "r":
        style_bits.append("R-preferred")
    elif software == "python":
        style_bits.append("Python-preferred")
    style = ", ".join(style_bits) if style_bits else "general predictive workflow"

    return UserIntentProfile(
        original_request=request,
        task_goal=_infer_task_goal(text),
        free_text_intent_summary=f"The user appears to want a {style} recommendation, with final model choice deferred until executor metrics, diagnostics, intervals, and evidence are available.",
        performance_priority=performance,
        interpretability_priority=interpretability,
        robustness_priority=robustness,
        simplicity_priority=simplicity,
        uncertainty_priority=uncertainty,
        software_preference=software,
        audience=audience,
        risk_tolerance=risk,
        requested_outputs=_dedupe(requested_outputs),
        constraints_preferences=_dedupe(constraints),
        negative_preferences=_dedupe(negative),
        ambiguities=_dedupe(ambiguities),
        evidence_needed=_dedupe(evidence_needed),
        inferred_recommendation_style=style,
        compact_style_label=_compact_style_label(performance, interpretability, robustness),
        confidence=0.65,
        clarification_needed=bool(ambiguities),
        clarification_reason="; ".join(ambiguities) if ambiguities else None,
        extraction_method="heuristic_fallback",
        advisor_provider_requested=advisor_provider_requested,
        advisor_model_requested=advisor_model_requested,
        advisor_provider_used=None,
        advisor_model_used=None,
    )


def profile_from_payload(
    payload: dict[str, Any],
    *,
    fallback: UserIntentProfile,
    extraction_method: str,
    advisor_provider_requested: str | None,
    advisor_model_requested: str | None,
    advisor_provider_used: str | None,
    advisor_model_used: str | None,
) -> UserIntentProfile:
    forbidden = sorted(key for key in payload if _normalized_key(key) in FORBIDDEN_INTENT_MODEL_FIELDS)
    if forbidden:
        raise IntentSchemaError(f"Intent extraction returned concrete model fields: {', '.join(forbidden)}")
    warnings = list(_as_str_list(payload.get("schema_warnings")))
    base = model_to_dict(fallback)
    merged = {**base, **payload}
    return UserIntentProfile(
        original_request=str(merged.get("original_request") or fallback.original_request),
        task_goal=str(merged.get("task_goal") or fallback.task_goal or "unclear"),
        free_text_intent_summary=str(merged.get("free_text_intent_summary") or fallback.free_text_intent_summary),
        performance_priority=_choice(merged.get("performance_priority"), PRIORITY_VALUES, fallback.performance_priority),
        interpretability_priority=_choice(merged.get("interpretability_priority"), PRIORITY_VALUES, fallback.interpretability_priority),
        robustness_priority=_choice(merged.get("robustness_priority"), PRIORITY_VALUES, fallback.robustness_priority),
        simplicity_priority=_choice(merged.get("simplicity_priority"), PRIORITY_VALUES, fallback.simplicity_priority),
        uncertainty_priority=_choice(merged.get("uncertainty_priority"), PRIORITY_VALUES, fallback.uncertainty_priority),
        software_preference=_choice(merged.get("software_preference"), SOFTWARE_VALUES, fallback.software_preference),
        audience=_choice(merged.get("audience"), AUDIENCE_VALUES, fallback.audience),
        risk_tolerance=_choice(merged.get("risk_tolerance"), RISK_VALUES, fallback.risk_tolerance),
        requested_outputs=_dedupe(_as_str_list(merged.get("requested_outputs")) or fallback.requested_outputs),
        constraints_preferences=_dedupe(_as_str_list(merged.get("constraints_preferences")) or fallback.constraints_preferences),
        negative_preferences=_dedupe(_as_str_list(merged.get("negative_preferences")) or fallback.negative_preferences),
        ambiguities=_dedupe(_as_str_list(merged.get("ambiguities")) or fallback.ambiguities),
        evidence_needed=_dedupe(_as_str_list(merged.get("evidence_needed")) or fallback.evidence_needed),
        inferred_recommendation_style=str(merged.get("inferred_recommendation_style") or fallback.inferred_recommendation_style),
        compact_style_label=str(merged.get("compact_style_label") or fallback.compact_style_label),
        confidence=_clamp_float(merged.get("confidence"), fallback.confidence),
        clarification_needed=bool(merged.get("clarification_needed", fallback.clarification_needed)),
        clarification_reason=merged.get("clarification_reason") or fallback.clarification_reason,
        extraction_method=extraction_method,
        advisor_provider_requested=advisor_provider_requested,
        advisor_model_requested=advisor_model_requested,
        advisor_provider_used=advisor_provider_used,
        advisor_model_used=advisor_model_used,
        schema_warnings=warnings,
    )


def parse_json_object(raw_response: str) -> tuple[dict[str, Any], str]:
    cleaned = _strip_thinking_text(raw_response).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        payload = _last_json_object(cleaned)
        method = "llm_json_recovered"
    else:
        method = "llm_json"
    if not isinstance(payload, dict):
        raise IntentSchemaError("Intent extraction response was not a JSON object.")
    return payload, method


def _last_json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    last: dict[str, Any] | None = None
    for match in re.finditer(r"\{", text):
        try:
            candidate, _end = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            last = candidate
    if last is None:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    return last


def _strip_thinking_text(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.IGNORECASE | re.DOTALL)


def _intent_system_prompt() -> str:
    return (
        "You extract user modeling intent as JSON. You never recommend a concrete statistical model in this step. "
        "Do not include hidden reasoning or prose outside JSON."
    )


def _intent_prompt(request: str) -> str:
    return "\n".join(
        [
            "Return one JSON object describing what the user appears to want.",
            "Do not choose or recommend a concrete statistical model yet.",
            "Forbidden fields: recommended_model, primary_model, model, model_family, advisor_recommended_model.",
            "Use priority values only: low, medium, high, unclear.",
            "Use software_preference only: python, r, no_preference, unclear.",
            "Use audience only: technical, nontechnical, mixed, unclear.",
            "Use risk_tolerance only: low, medium, high, unclear.",
            "Required keys: original_request, task_goal, free_text_intent_summary, performance_priority, interpretability_priority, robustness_priority, simplicity_priority, uncertainty_priority, software_preference, audience, risk_tolerance, requested_outputs, constraints_preferences, negative_preferences, ambiguities, evidence_needed, inferred_recommendation_style, compact_style_label, confidence, clarification_needed, clarification_reason.",
            "The compact_style_label is optional shorthand for reporting; it must not be the whole representation.",
            f"User request: {request}",
        ]
    )


def _choice(value: Any, allowed: set[str], default: str) -> str:
    cleaned = str(value or "").strip().lower().replace("-", "_")
    return cleaned if cleaned in allowed else default


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    cleaned = str(value).strip()
    return [cleaned] if cleaned else []


def _clamp_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float(default)
    return max(0.0, min(1.0, parsed))


def _infer_task_goal(text: str) -> str:
    if "predict" in text or "prediction" in text or "forecast" in text:
        return "predictive tabular regression recommendation"
    if "explain" in text or "interpret" in text:
        return "explainable statistical workflow recommendation"
    return "statistical workflow recommendation"


def _compact_style_label(performance: str, interpretability: str, robustness: str) -> str:
    if robustness == "high":
        return "conservative"
    if performance == "high" and interpretability == "high":
        return "performance_explainability_tradeoff"
    if performance == "high":
        return "performance_sensitive"
    if interpretability == "high":
        return "interpretability_sensitive"
    return "general"


def _normalized_key(value: str) -> str:
    return str(value).strip().lower().replace("-", "_")


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result
