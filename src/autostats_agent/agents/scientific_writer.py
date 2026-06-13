"""Scientific report drafting with optional LLM assistance."""

from __future__ import annotations

import json
import os
import re
import time

from autostats_agent.llm.base import LLMClient, LLMConfigurationError, LLMRuntimeError, LLMResponse
from autostats_agent.llm.prompts import (
    SCIENTIFIC_REPORT_PROMPT,
    SCIENTIFIC_REPORT_SYSTEM,
    SCIENTIFIC_REPORT_TEMPLATE_ID,
)
from autostats_agent.contracts import ModelRecommendation, model_to_dict


DEFAULT_MAX_LLM_REPAIR_ATTEMPTS = 3


class ScientificWriterAgent:
    """Drafts reports while recording generation metadata."""

    def draft(
        self,
        *,
        recommendation: str,
        source_ids: list[str],
        diagnostics: dict,
        validator_report: dict,
        generation_mode: str = "deterministic",
        client: LLMClient | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, dict]:
        metadata = {
            "generation_mode": generation_mode,
            "provider": getattr(client, "provider", None),
            "requested_model": getattr(client, "model", None),
            "used_model": getattr(client, "model", None),
            "model": getattr(client, "model", None),
            "provider_status": None,
            "fallback_model": None,
            "fallback_used": False,
            "fallback_reason": None,
            "temperature": temperature,
            "prompt_template_id": SCIENTIFIC_REPORT_TEMPLATE_ID,
            "retrieved_source_ids": source_ids,
            "validator_approved": bool(validator_report.get("approved")),
            "unsupported_claims_detected": [],
        }
        if generation_mode == "deterministic" or client is None:
            draft = self._deterministic_draft(recommendation, source_ids, diagnostics, validator_report)
            metadata["provider"] = None
            metadata["model"] = None
            metadata["requested_model"] = None
            metadata["used_model"] = None
            return draft, metadata

        prompt = SCIENTIFIC_REPORT_PROMPT.format(
            recommendation=recommendation,
            source_ids=", ".join(source_ids),
            diagnostics=diagnostics,
            validator_report=validator_report,
        )
        try:
            response: LLMResponse = client.generate(prompt, system=SCIENTIFIC_REPORT_SYSTEM, temperature=temperature)
        except (LLMConfigurationError, LLMRuntimeError) as exc:
            provider_status = _provider_failure_status(exc)
            metadata.update(_provider_failure_metadata(exc))
            metadata["error"] = str(exc)
            metadata["available"] = False
            metadata["fallback_used"] = True
            metadata["fallback_reason"] = str(exc)
            metadata["used_model"] = None
            metadata["model"] = None
            metadata["provider_status"] = provider_status
            return self._deterministic_draft(recommendation, source_ids, diagnostics, validator_report), metadata
        metadata.update(response.metadata)
        metadata["used_model"] = response.metadata.get("used_model", response.model)
        metadata["requested_model"] = response.metadata.get("requested_model", metadata.get("requested_model"))
        metadata["model"] = response.model
        metadata["provider_status"] = response.metadata.get("provider_status", "provider_success")
        metadata["available"] = True
        return response.text, metadata

    def _deterministic_draft(
        self,
        recommendation: str,
        source_ids: list[str],
        diagnostics: dict,
        validator_report: dict,
    ) -> str:
        blocked = validator_report.get("blocked_recommendations", [])
        blocked_lines = "\n".join(f"- {item['model']}: {item['reason']}" for item in blocked) or "- None"
        return "\n".join(
            [
                "# Deterministic Scientific Report Draft",
                "",
                f"Final recommendation candidate: `{recommendation}`.",
                "",
                "Ridge is recommended only as a conservative Validator-approved model under severe multicollinearity and after leakage exclusion. It does not strongly dominate OLS predictively; any improvement in test RMSE should be described as marginal unless the metrics show otherwise.",
                "",
                "## Diagnostics",
                "",
                f"- Max VIF: {diagnostics.get('max_vif')}",
                f"- Breusch-Pagan p-value: {diagnostics.get('breusch_pagan_pvalue')}",
                f"- Leakage candidates: {diagnostics.get('leakage_features_detected')}",
                "",
                "## Evidence",
                "",
                f"Retrieved source ids: {', '.join(source_ids)}",
                "",
                "## Blocked Claims",
                "",
                blocked_lines,
                "",
                "## Limitations",
                "",
                "- The deterministic Validator, not the LLM, decides approval.",
                "- Metadata-only sources should not be described as passage-grounded evidence.",
            ]
        )

    def draft_recommendation_answer(
        self,
        *,
        recommendation: ModelRecommendation | dict,
        diagnostics: dict,
        evidence_payload: dict,
        validator_report: dict,
        generation_mode: str = "deterministic",
        client: LLMClient | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, dict]:
        """Draft the final user-facing answer without changing the structured recommendation."""

        started = time.perf_counter()
        recommendation_payload = model_to_dict(recommendation)
        source_ids = _unique_nonempty(
            list(recommendation_payload.get("evidence_source_ids", []))
            + list((recommendation_payload.get("recommendation_decision") or {}).get("rag_evidence_used_for_recommendation", []))
            + list(evidence_payload.get("source_ids", []))
        )
        metadata = {
            "generation_mode": generation_mode,
            "provider": getattr(client, "provider", None),
            "requested_model": getattr(client, "model", None),
            "used_model": getattr(client, "model", None),
            "model": getattr(client, "model", None),
            "provider_status": None,
            "temperature": temperature,
            "prompt_template_id": "final_recommendation_answer_v3_repair_loop",
            "retrieved_source_ids": source_ids,
            "validator_approved": bool(validator_report.get("approved")),
            "structured_recommendation_id": recommendation_payload.get("recommendation_id"),
            "unsupported_claims_detected": [],
            "final_answer_source": None,
            "final_answer_presented": False,
            "answer_validation_status": None,
            "llm_repair_loop_used": False,
            "llm_attempt_count": 0,
            "llm_attempts": [],
            "user_visible_message": None,
            "latency_seconds": None,
            "token_usage": None,
            "token_usage_unavailable_reason": "Token usage is not reported by this provider adapter.",
            "cost_usd": None,
            "cost_unavailable_reason": "Runtime cost is not estimated by the local workflow.",
        }
        deterministic = self._deterministic_recommendation_answer(
            recommendation_payload=recommendation_payload,
            diagnostics=diagnostics,
            evidence_payload=evidence_payload,
            validator_report=validator_report,
        )
        if generation_mode == "deterministic":
            metadata["provider"] = None
            metadata["requested_model"] = None
            metadata["used_model"] = None
            metadata["model"] = None
            metadata["final_answer_source"] = "deterministic_test_mode"
            metadata["final_answer_presented"] = bool(validator_report.get("approved"))
            metadata["answer_validation_status"] = "deterministic_test_mode"
            _finalize_recommendation_metadata(metadata, started)
            return deterministic, metadata

        if not bool(diagnostics.get("workflow_ready", True)) or not bool(validator_report.get("approved")):
            message = _workflow_not_ready_message(recommendation_payload, diagnostics, validator_report)
            metadata["provider"] = generation_mode
            metadata["used_model"] = None
            metadata["model"] = None
            metadata["available"] = False
            metadata["final_answer_source"] = "workflow_not_ready"
            metadata["final_answer_presented"] = False
            metadata["answer_validation_status"] = "workflow_not_ready"
            metadata["user_visible_message"] = message
            _finalize_recommendation_metadata(metadata, started)
            return message, metadata

        if client is None:
            provider_status = "key_missing"
            message = _provider_failure_message(provider=generation_mode, status=provider_status)
            metadata["provider"] = generation_mode
            metadata["used_model"] = None
            metadata["model"] = None
            metadata["available"] = False
            metadata["provider_status"] = provider_status
            metadata["final_answer_source"] = provider_status
            metadata["final_answer_presented"] = False
            metadata["answer_validation_status"] = provider_status
            metadata["user_visible_message"] = message
            _finalize_recommendation_metadata(metadata, started)
            return message, metadata

        from autostats_agent.agents.validator import ValidatorAgent

        validator = ValidatorAgent()
        max_attempts = _max_llm_repair_attempts()
        prompt = _initial_recommendation_prompt(
            recommendation_payload=recommendation_payload,
            diagnostics=diagnostics,
            validator_report=validator_report,
            source_ids=source_ids,
        )
        review: dict[str, object] = {"unsupported_claims_detected": []}
        llm_attempts: list[dict[str, object]] = []

        for attempt in range(1, max_attempts + 1):
            try:
                response = client.generate(prompt, system=SCIENTIFIC_REPORT_SYSTEM, temperature=temperature)
            except (LLMConfigurationError, LLMRuntimeError) as exc:
                provider_status = _provider_failure_status(exc)
                message = _provider_failure_message(provider=generation_mode, status=provider_status, reason=str(exc))
                metadata.update(_provider_failure_metadata(exc))
                metadata["error"] = str(exc)
                metadata["provider"] = generation_mode
                metadata["available"] = False
                metadata["used_model"] = None
                metadata["model"] = None
                metadata["provider_status"] = provider_status
                metadata["final_answer_source"] = provider_status
                metadata["final_answer_presented"] = False
                metadata["answer_validation_status"] = provider_status
                metadata["llm_attempt_count"] = len(llm_attempts)
                metadata["llm_attempts"] = llm_attempts
                metadata["llm_repair_loop_used"] = any(item["status"] == "rejected" for item in llm_attempts)
                metadata["user_visible_message"] = message
                _finalize_recommendation_metadata(metadata, started)
                return message, metadata

            candidate_text = _ensure_evidence_sentence(
                _strip_leading_markdown_heading(
                    _sanitize_performance_gap_wording(
                        _sanitize_causal_wording(response.text),
                        recommendation_payload=recommendation_payload,
                        diagnostics=diagnostics,
                    )
                ),
                source_ids,
            )
            review = validator.review_report_claims(
                candidate_text,
                retrieved_source_ids=source_ids,
                validator_approved=bool(validator_report.get("approved")),
            )
            unsupported = review.get("unsupported_claims_detected", [])
            claim_labels = [str(item.get("claim", "")) for item in unsupported if item.get("claim")]
            feedback = [str(item.get("reason", "")) for item in unsupported if item.get("reason")]
            llm_attempts.append(
                {
                    "attempt": attempt,
                    "status": "accepted" if not unsupported else "rejected",
                    "unsupported_claims_detected": claim_labels,
                    "validator_feedback": feedback,
                }
            )
            metadata.update(response.metadata)
            metadata["provider"] = response.provider
            metadata["used_model"] = response.metadata.get("used_model", response.model)
            metadata["requested_model"] = response.metadata.get("requested_model", metadata.get("requested_model"))
            metadata["model"] = response.model
            metadata["provider_status"] = response.metadata.get("provider_status", "provider_success")
            metadata["available"] = True
            metadata["unsupported_claims_detected"] = unsupported

            if not unsupported:
                metadata["final_answer_source"] = "llm_validated"
                metadata["final_answer_presented"] = True
                metadata["answer_validation_status"] = (
                    "llm_repair_loop_accepted" if any(item["status"] == "rejected" for item in llm_attempts[:-1]) else "llm_draft_accepted"
                )
                metadata["llm_attempt_count"] = attempt
                metadata["llm_attempts"] = llm_attempts
                metadata["llm_repair_loop_used"] = any(item["status"] == "rejected" for item in llm_attempts)
                _finalize_recommendation_metadata(metadata, started)
                return candidate_text, metadata

            if attempt < max_attempts:
                prompt = _repair_prompt(
                    previous_draft=candidate_text,
                    recommendation_payload=recommendation_payload,
                    source_ids=source_ids,
                    unsupported_claims=claim_labels,
                    validator_feedback=feedback,
                )

        message = _llm_validation_failure_message(max_attempts=max_attempts)
        metadata.setdefault("provider_status", "provider_success")
        metadata["final_answer_source"] = "llm_failed_validation"
        metadata["final_answer_presented"] = False
        metadata["answer_validation_status"] = "llm_failed_validation"
        metadata["llm_attempt_count"] = len(llm_attempts)
        metadata["llm_attempts"] = llm_attempts
        metadata["llm_repair_loop_used"] = any(item["status"] == "rejected" for item in llm_attempts)
        metadata["user_visible_message"] = message
        metadata["unsupported_claims_detected"] = review.get("unsupported_claims_detected", [])
        _finalize_recommendation_metadata(metadata, started)
        return message, metadata

    def _deterministic_recommendation_answer(
        self,
        *,
        recommendation_payload: dict,
        diagnostics: dict,
        evidence_payload: dict,
        validator_report: dict,
    ) -> str:
        family = _display_model_family(recommendation_payload.get("primary_model_family", "unknown"))
        methods = recommendation_payload.get("primary_methods", [])
        objective = recommendation_payload.get("interpreted_objective", [])
        approved = bool(validator_report.get("approved"))
        target_coverage = diagnostics.get("target_coverage")
        if target_coverage is None:
            target_coverage = (diagnostics.get("conformal_metrics") or {}).get("target_coverage")
        software_preference = recommendation_payload.get("software_preference", "balanced")
        lines: list[str] = []
        if approved:
            lines.extend(
                [
                    _approved_opening(family, methods, objective, target_coverage, recommendation_payload, diagnostics),
                    "",
                ]
            )
        else:
            lines.extend(
                [
                    _blocked_opening(recommendation_payload, diagnostics, validator_report),
                    "",
                ]
            )
            if not str(recommendation_payload.get("primary_model_family", "")).startswith("clarification_required"):
                lines.extend(
                    [
                        f"Once that is resolved, I would start with {family} using {_natural_list(methods) or 'the listed primary methods'} as the primary path.",
                        "",
                    ]
                )

        rationale = recommendation_payload.get("rationale", [])
        if rationale:
            lines.append("Why this fits:")
            lines.extend(f"- {item}" for item in rationale[:4])
            lines.append("")
        intent_decision_lines = _intent_decision_lines(recommendation_payload)
        if intent_decision_lines:
            lines.append("How your request shaped the recommendation:")
            lines.extend(intent_decision_lines)
            lines.append("")
        r_workflow = recommendation_payload.get("r_workflow", {})
        r_lines = _workflow_lines(r_workflow)
        python_workflow = recommendation_payload.get("python_workflow", {})
        python_lines = _workflow_lines(python_workflow)
        if software_preference == "r" and r_lines:
            lines.append("R workflow:")
            lines.extend(r_lines)
            lines.append("")
            if python_lines:
                lines.append("Python comparison path:")
                lines.extend(python_lines)
                lines.append("")
        else:
            if python_lines:
                lines.append("Python workflow:")
                lines.extend(python_lines)
                lines.append("")
            if r_lines:
                lines.append("R workflow:")
                lines.extend(r_lines)
                lines.append("")
        interval_lines = _prediction_interval_lines(recommendation_payload, diagnostics)
        if interval_lines:
            lines.append("Prediction intervals:")
            lines.extend(interval_lines)
            lines.append("")
        alternatives = _alternative_lines(recommendation_payload.get("alternatives_considered", []))
        if alternatives:
            lines.append("Alternatives worth checking:")
            lines.extend(alternatives)
            lines.append("")
        missing = recommendation_payload.get("missing_information", [])
        questions = recommendation_payload.get("clarification_questions", [])
        if not approved and (missing or questions):
            lines.append("What I still need from you:")
            if missing:
                lines.append(f"- Please provide {_natural_list([_friendly_missing_label(item) for item in missing])}.")
            lines.extend(f"- {question}" for question in questions)
            lines.append("")
        limitations = recommendation_payload.get("limitations", [])
        if limitations:
            lines.append("Important warnings:")
            lines.extend(f"- {item}" for item in limitations[:4])
            lines.append("")
        evidence_lines = _evidence_lines(recommendation_payload, evidence_payload)
        if evidence_lines:
            lines.append("Evidence used:")
            lines.extend(evidence_lines)
            lines.append("")
        next_steps = _next_step_lines(recommendation_payload, diagnostics, approved)
        if next_steps:
            lines.append("Next steps:")
            lines.extend(next_steps)
            lines.append("")
        forbidden_claims = recommendation_payload.get("forbidden_claims", [])
        if forbidden_claims:
            lines.append("What not to claim:")
            lines.extend(f"- {item}" for item in forbidden_claims[:4])
        return "\n".join(lines).strip()


def _plain_list(values: list) -> str:
    return ", ".join(str(value) for value in values if str(value).strip())


def _finalize_recommendation_metadata(metadata: dict, started: float) -> None:
    metadata["latency_seconds"] = round(time.perf_counter() - started, 6)
    metadata.setdefault("token_usage", None)
    metadata.setdefault("token_usage_unavailable_reason", "Token usage is not reported by this provider adapter.")
    metadata.setdefault("cost_usd", None)
    metadata.setdefault("cost_unavailable_reason", "Runtime cost is not estimated by the local workflow.")


def _max_llm_repair_attempts() -> int:
    raw_value = os.getenv("AUTOSTATS_MAX_LLM_REPAIR_ATTEMPTS", str(DEFAULT_MAX_LLM_REPAIR_ATTEMPTS)).strip()
    try:
        attempts = int(raw_value)
    except ValueError:
        return DEFAULT_MAX_LLM_REPAIR_ATTEMPTS
    return attempts if attempts > 0 else DEFAULT_MAX_LLM_REPAIR_ATTEMPTS


def _initial_recommendation_prompt(
    *,
    recommendation_payload: dict,
    diagnostics: dict,
    validator_report: dict,
    source_ids: list[str],
) -> str:
    return "\n".join(
        [
            "Write a concise natural-language answer for the user.",
            "Lead with the recommendation in plain language.",
            "Start with a direct sentence, not a Markdown heading or title.",
            "Keep the answer user-facing and natural.",
            "Headings are allowed only after the first paragraph.",
            "Use this order: direct recommendation, empirical executor winner, advisor recommendation, how user intent changed the recommendation, trade-offs, software workflow, prediction intervals, diagnostics/caveats, evidence used, practical next steps.",
            "If RecommendationDecision is present, distinguish executor_selected_model from advisor_recommended_model.",
            "State that executor metrics determine the empirical winner; RAG evidence supports methodological and software claims, not the metric winner.",
            "Include a short 'Evidence used' sentence that names at least two allowed source IDs exactly as written.",
            "If software_preference is r, make the R workflow the main implementation path and mention Python only as a comparison or reproducibility path.",
            "Do not use the word 'causal' in the final answer; if needed, say only that this is prediction and not cause-and-effect analysis.",
            "Preserve the recommended model family, Python workflow, R workflow, alternatives, warnings, and limitations when they are available.",
            "Do not change the structured recommendation.",
            "Do not add model families, metrics, guarantees, or source support that are absent from the payload.",
            "Do not describe the empirical improvement as slight, small, or marginal unless the leaderboard/trade-offs explicitly support that wording.",
            "Do not mention internal identifiers such as workflow_not_ready, clarification_required_*, or raw validator codes.",
            "Do not introduce causal claims or conditional-coverage claims that are not explicitly supported.",
            "Structured recommendation JSON:",
            _json_block(recommendation_payload),
            "Diagnostics JSON:",
            _json_block(diagnostics),
            "Validator report JSON:",
            _json_block(validator_report),
            f"Allowed evidence source IDs: {', '.join(source_ids)}",
            "Return only the revised user-facing answer.",
        ]
    )


def _repair_prompt(
    *,
    previous_draft: str,
    recommendation_payload: dict,
    source_ids: list[str],
    unsupported_claims: list[str],
    validator_feedback: list[str],
) -> str:
    forbidden_claims = recommendation_payload.get("forbidden_claims", [])
    rules = [
        "Your previous answer was rejected by the Validator because it contained unsupported or unsafe claims.",
        "Revise the answer using only the structured recommendation and evidence below.",
        "Rules:",
        "- Keep the answer natural and user-facing.",
        "- Preserve the recommended model family, Python workflow, R workflow, alternatives, warnings, and limitations.",
        "- Do not add new claims or new evidence.",
        "- Do not mention raw validator codes or debugging details.",
        "- Do not use the word 'causal' in the final answer; if needed, say only that this is prediction and not cause-and-effect analysis.",
    ]
    rules.extend(f"- {claim}" for claim in forbidden_claims[:6])
    return "\n".join(
        rules
        + [
            "",
            "Validator feedback:",
            _bullet_block(validator_feedback),
            "",
            "Unsupported claims detected:",
            _bullet_block(unsupported_claims),
            "",
            "Structured recommendation JSON:",
            _json_block(recommendation_payload),
            f"Evidence source IDs: {', '.join(source_ids)}",
            "",
            "Previous draft:",
            previous_draft,
            "",
            "Return only the revised user-facing answer.",
        ]
    )


def _workflow_not_ready_message(recommendation_payload: dict, diagnostics: dict, validator_report: dict) -> str:
    missing = recommendation_payload.get("missing_information", [])
    questions = recommendation_payload.get("clarification_questions", [])
    opening = _blocked_opening(recommendation_payload, diagnostics, validator_report)
    lines = [opening]
    if missing:
        lines.append(
            f"I need {_natural_list([_friendly_missing_label(item) for item in missing])} before I can present a validated recommendation."
        )
    if questions:
        lines.append(questions[0])
    else:
        lines.append("Please review the technical details, answer the clarification points, and rerun the workflow.")
    return " ".join(line for line in lines if line).strip()


def _provider_failure_message(*, provider: str, status: str, reason: str | None = None) -> str:
    details = {
        "key_missing": f"the configured {provider} provider is not configured in this environment",
        "provider_timeout": f"the configured {provider} provider timed out before returning a response",
        "provider_http_error": f"the configured {provider} provider returned an HTTP error",
        "provider_network_error": f"the configured {provider} provider encountered a network error",
        "provider_unexpected_error": f"the configured {provider} provider failed unexpectedly",
    }
    message = (
        "I could not produce a validated natural-language answer because "
        f"{details.get(status, details['provider_unexpected_error'])}. "
        "The structured recommendation is still available in the technical details and downloadable reports."
    )
    if reason:
        return f"{message} Reported issue: {reason}"
    return message


def _provider_failure_status(exc: Exception) -> str:
    if isinstance(exc, LLMRuntimeError):
        error_type = str((exc.metadata or {}).get("error_type") or "").strip()
        if error_type:
            return error_type
    if isinstance(exc, LLMConfigurationError):
        return "key_missing"
    return "provider_unexpected_error"


def _provider_failure_metadata(exc: Exception) -> dict:
    if not isinstance(exc, LLMRuntimeError):
        return {}
    metadata = dict(exc.metadata or {})
    return {key: value for key, value in metadata.items() if key not in {"body", "headers"}}


def _llm_validation_failure_message(*, max_attempts: int) -> str:
    return (
        f"I could not produce a safely validated natural-language answer after {max_attempts} attempts. "
        "The structured recommendation is available in the technical details and downloadable reports, but I will not present it as a final recommendation because the generated text failed validation."
    )


def _json_block(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


def _bullet_block(values: list[str]) -> str:
    cleaned = [value for value in values if value]
    if not cleaned:
        return "- none"
    return "\n".join(f"- {value}" for value in cleaned)


def _unique_nonempty(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _ensure_evidence_sentence(text: str, source_ids: list[str]) -> str:
    cleaned = text.strip()
    if not cleaned or not source_ids:
        return cleaned
    lowered = cleaned.lower()
    if "evidence used" in lowered or any(source_id.lower() in lowered for source_id in source_ids[:6]):
        return cleaned
    visible = source_ids[:3]
    return f"{cleaned}\n\nEvidence used: {_natural_list(visible)}."


def _strip_leading_markdown_heading(text: str) -> str:
    cleaned = text.strip()
    lines = cleaned.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and re.match(r"^\s{0,3}#{1,6}\s+", lines[0]):
        lines.pop(0)
        while lines and not lines[0].strip():
            lines.pop(0)
        return "\n".join(lines).strip()
    return cleaned


def _sanitize_causal_wording(text: str) -> str:
    def replace_sentence(match: re.Match[str]) -> str:
        sentence = match.group(0)
        if not _is_causal_guardrail_text(sentence):
            return sentence
        cleaned_sentence = re.sub(r"\bcausal effects?\b", "cause-and-effect claims", sentence, flags=re.IGNORECASE)
        return re.sub(r"\bcausal\b", "cause-and-effect", cleaned_sentence, flags=re.IGNORECASE)

    return re.sub(r"[^.!?\n]*(?:\bcausal\b)[^.!?\n]*[.!?]?", replace_sentence, text, flags=re.IGNORECASE)


def _sanitize_performance_gap_wording(text: str, *, recommendation_payload: dict, diagnostics: dict) -> str:
    decision = recommendation_payload.get("recommendation_decision") or {}
    executor = decision.get("executor_selected_model") or diagnostics.get("recommendation")
    baseline = decision.get("interpretable_baseline")
    models = diagnostics.get("models") or {}
    if not executor or not baseline or not isinstance(models, dict):
        return text
    executor_metrics = models.get(executor) or {}
    baseline_metrics = models.get(baseline) or {}
    executor_rmse = executor_metrics.get("test_rmse")
    baseline_rmse = baseline_metrics.get("test_rmse")
    if executor_rmse is None or baseline_rmse is None:
        return text
    try:
        improvement = (float(baseline_rmse) - float(executor_rmse)) / float(baseline_rmse)
    except (TypeError, ValueError, ZeroDivisionError):
        return text
    if improvement < 0.1:
        return text
    cleaned = re.sub(r"\bperformed slightly better\b", "performed better", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bshowed slightly better performance\b", "showed better performance", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bslightly better based on held-out metrics\b", "better based on held-out metrics", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bmarginal(?:ly)? better\b", "better", cleaned, flags=re.IGNORECASE)
    return cleaned


def _is_causal_guardrail_text(text: str) -> bool:
    lowered = text.lower()
    guardrails = ["not", "no ", "without", "avoid", "do not", "don't", "cannot", "can't", "should not", "must not"]
    return any(marker in lowered for marker in guardrails)


def _natural_list(values: list[str]) -> str:
    cleaned = [str(value).strip() for value in values if str(value).strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"


def _display_model_family(value: str) -> str:
    return value.replace("_", " ").strip() or "the recommended model family"


def _format_coverage(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value * 100:.0f} percent"


def _approved_opening(
    family: str,
    methods: list[str],
    objective: list[str],
    target_coverage: float | None,
    recommendation_payload: dict | None = None,
    diagnostics: dict | None = None,
) -> str:
    recommendation_payload = recommendation_payload or {}
    diagnostics = diagnostics or {}
    decision = recommendation_payload.get("recommendation_decision") or {}
    executor = decision.get("executor_selected_model") or diagnostics.get("recommendation")
    advisor_model = decision.get("advisor_recommended_model") or recommendation_payload.get("primary_model_family")
    conformal_clause = ""
    if "conformal_prediction" in objective:
        coverage_label = _format_coverage(target_coverage)
        if coverage_label:
            conformal_clause = (
                f" Because you asked for {coverage_label} prediction intervals, pair the selected model with split conformal prediction "
                "and report empirical coverage and interval width."
            )
        else:
            conformal_clause = " Pair the selected model with split conformal prediction if you need calibrated prediction intervals."
    if decision and executor:
        if str(executor) == str(advisor_model) or _display_model_family(str(advisor_model)) == family:
            return (
                f"Based on your goal, the best empirical model in the executed comparison was `{executor}`, and I would use {family} "
                f"with {_natural_list(methods) or 'the listed primary methods'} as the primary modeling path."
                + conformal_clause
            )
        return (
            f"Based on your goal, the best empirical model in the executed comparison was `{executor}`, while I would recommend "
            f"{family} with {_natural_list(methods) or 'the listed primary methods'} as the primary user-facing workflow."
            + conformal_clause
        )
    return (
        f"Based on your goal, I would start with {family} using {_natural_list(methods) or 'the listed primary methods'} as the primary modeling path."
        + conformal_clause
    )


def _intent_decision_lines(recommendation_payload: dict) -> list[str]:
    decision = recommendation_payload.get("recommendation_decision") or {}
    intent = recommendation_payload.get("user_intent_profile") or decision.get("user_intent_profile") or {}
    if not decision and not intent:
        return []
    lines: list[str] = []
    summary = intent.get("free_text_intent_summary")
    if summary:
        lines.append(f"- Intent summary: {summary}")
    executor = decision.get("executor_selected_model")
    advisor = decision.get("advisor_recommended_model")
    if executor:
        lines.append(f"- Executor-selected empirical model: `{executor}` based on `{decision.get('executor_ranking_metric', 'test_rmse')}`.")
    if advisor:
        lines.append(f"- Advisor recommendation after intent, diagnostics, intervals, evidence, and guardrails: `{advisor}`.")
    for tradeoff in decision.get("trade_offs", [])[:4]:
        lines.append(f"- {tradeoff}")
    why = decision.get("why_recommendation_may_differ_from_executor")
    if why:
        lines.append(f"- {why}")
    return lines


def _blocked_opening(recommendation_payload: dict, diagnostics: dict, validator_report: dict) -> str:
    missing = recommendation_payload.get("missing_information", [])
    if missing:
        return (
            "I cannot give a final executable recommendation yet because the workflow is still missing "
            f"{_natural_list([_friendly_missing_label(item) for item in missing])}."
        )
    if not diagnostics.get("workflow_ready", True):
        return "I cannot give a final executable recommendation yet because the workflow still needs clarification before model selection."
    if validator_report.get("blocking_issues"):
        return "I cannot give a final executable recommendation yet because the current workflow did not pass validation."
    return "I cannot give a final executable recommendation yet because the current workflow is not ready to support one."


def _workflow_lines(workflow: dict) -> list[str]:
    lines: list[str] = []
    packages = _plain_list(workflow.get("packages", []))
    if packages:
        lines.append(f"- Packages: {packages}.")
    for step in workflow.get("workflow_steps", [])[:4]:
        lines.append(f"- {step}")
    for caveat in workflow.get("caveats", [])[:2]:
        lines.append(f"- Caveat: {caveat}")
    return lines


def _alternative_lines(alternatives: list[dict]) -> list[str]:
    lines: list[str] = []
    for item in alternatives[:3]:
        method = item.get("method_or_family")
        reason = item.get("reason")
        if method and reason:
            lines.append(f"- {method}: {reason}")
    return lines


def _prediction_interval_lines(recommendation_payload: dict, diagnostics: dict) -> list[str]:
    objective = recommendation_payload.get("interpreted_objective", [])
    if "conformal_prediction" not in objective and "uncertainty_quantification" not in objective:
        return []
    target_coverage = diagnostics.get("target_coverage")
    if target_coverage is None:
        selected = _selected_model_metrics(diagnostics)
        target_coverage = selected.get("target_coverage")
    selected = _selected_model_metrics(diagnostics)
    lines = []
    coverage_label = _format_coverage(target_coverage)
    if coverage_label:
        lines.append(f"- Use split conformal prediction for {coverage_label} marginal prediction intervals.")
    else:
        lines.append("- Use split conformal prediction only with a held-out calibration split.")
    if selected.get("empirical_coverage") is not None:
        average_width = selected.get("average_interval_width")
        average_width = average_width if average_width is not None else 0.0
        lines.append(
            f"- Report empirical coverage ({selected.get('empirical_coverage'):.3f}) and average interval width ({average_width:.3f}) on the test split."
        )
    lines.append("- State that ordinary split conformal intervals support marginal coverage under exchangeability, not unrestricted conditional coverage.")
    return lines


def _evidence_lines(recommendation_payload: dict, evidence_payload: dict) -> list[str]:
    source_ids = _unique_nonempty(
        list(recommendation_payload.get("evidence_source_ids", []))
        + list((recommendation_payload.get("recommendation_decision") or {}).get("rag_evidence_used_for_recommendation", []))
        + list(evidence_payload.get("source_ids", []))
    )
    if not source_ids:
        return []
    visible = source_ids[:6]
    suffix = "" if len(source_ids) <= len(visible) else f" plus {len(source_ids) - len(visible)} more in the technical report"
    return [f"- Grounded against source IDs: {_natural_list(visible)}{suffix}."]


def _next_step_lines(recommendation_payload: dict, diagnostics: dict, approved: bool) -> list[str]:
    if not approved:
        return ["- Answer the clarification or validation items, then rerun the workflow before using the recommendation."]
    selected = diagnostics.get("recommendation") or recommendation_payload.get("primary_model_family")
    steps = [
        f"- Refit the selected path (`{selected}`) inside a split-aware preprocessing pipeline.",
        "- Compare the retained alternatives on the same test split before presenting the final model.",
    ]
    if recommendation_payload.get("software_preference") == "r":
        steps.append("- Use the R workflow as the primary implementation path and keep Python results only as a reproducibility comparison if needed.")
    return steps


def _selected_model_metrics(diagnostics: dict) -> dict:
    selected = diagnostics.get("recommendation")
    models = diagnostics.get("models") or {}
    if selected and isinstance(models, dict):
        metrics = models.get(selected)
        if isinstance(metrics, dict):
            return metrics
    return {}


def _friendly_missing_label(value: str) -> str:
    labels = {
        "target": "the prediction target column",
        "dataset_path": "the dataset path",
        "time_column": "the time column",
        "event_column": "the event indicator column",
        "treatment_column": "the treatment column",
        "treatment": "the treatment definition",
        "confounders": "the confounders or adjustment variables",
        "estimand": "the causal estimand",
        "duration_variable": "the duration or time-to-event column",
        "event_indicator": "the event indicator column",
    }
    return labels.get(value, value.replace("_", " "))
