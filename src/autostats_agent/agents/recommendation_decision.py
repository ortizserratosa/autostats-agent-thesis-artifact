"""Structured recommendation decision after deterministic execution."""

from __future__ import annotations

import json
import math
import time
from typing import Any

from autostats_agent.agents.user_intent import DEFAULT_ADVISOR_MODEL, IntentSchemaError, parse_json_object
from autostats_agent.contracts import RecommendationDecision, UserIntentProfile, model_to_dict
from autostats_agent.llm.base import LLMClient, LLMConfigurationError, LLMRuntimeError


NONLINEAR_MODELS = {"hist_gradient_boosting", "random_forest"}
INTERPRETABLE_MODELS = {"ridge", "lasso", "ols"}


class RecommendationDecisionAgent:
    """Combine intent, execution, diagnostics, evidence, and guardrails."""

    def decide(
        self,
        *,
        intent_profile: UserIntentProfile | dict[str, Any],
        recommendation: dict[str, Any],
        diagnostics: dict[str, Any],
        evidence_payload: dict[str, Any],
        validator_report: dict[str, Any] | None = None,
        client: LLMClient | None = None,
        advisor_provider_requested: str | None = "ollama",
        advisor_model_requested: str | None = DEFAULT_ADVISOR_MODEL,
        temperature: float = 0.0,
    ) -> tuple[RecommendationDecision, dict[str, Any]]:
        started = time.perf_counter()
        heuristic = heuristic_recommendation_decision(
            intent_profile=intent_profile,
            recommendation=recommendation,
            diagnostics=diagnostics,
            evidence_payload=evidence_payload,
            validator_report=validator_report or {},
            advisor_provider_requested=advisor_provider_requested,
            advisor_model_requested=advisor_model_requested,
            advisor_provider_used=getattr(client, "provider", None),
            advisor_model_used=getattr(client, "model", None),
        )
        metadata: dict[str, Any] = {
            "advisor_provider_requested": advisor_provider_requested,
            "advisor_model_requested": advisor_model_requested,
            "advisor_provider_used": getattr(client, "provider", None),
            "advisor_model_used": getattr(client, "model", None),
            "recommendation_decision_method": "heuristic_fallback",
            "recommendation_decision_available": client is not None,
            "recommendation_decision_latency_seconds": None,
            "recommendation_decision_schema_warnings": [],
            "recommendation_decision_error": None,
        }
        if client is None or not diagnostics.get("workflow_ready", True):
            metadata["recommendation_decision_latency_seconds"] = round(time.perf_counter() - started, 6)
            return heuristic, metadata

        try:
            response = client.generate(
                _decision_prompt(
                    intent_profile=intent_profile,
                    recommendation=recommendation,
                    diagnostics=diagnostics,
                    evidence_payload=evidence_payload,
                    validator_report=validator_report or {},
                    heuristic=heuristic,
                ),
                system=_decision_system_prompt(),
                temperature=temperature,
            )
            payload, parse_method = parse_json_object(response.text)
            decision = _decision_from_payload(
                payload,
                fallback=heuristic,
                parse_method=parse_method,
                advisor_provider_requested=advisor_provider_requested,
                advisor_model_requested=advisor_model_requested,
                advisor_provider_used=response.provider,
                advisor_model_used=response.model,
            )
        except (LLMConfigurationError, LLMRuntimeError, json.JSONDecodeError, IntentSchemaError, TypeError, ValueError) as exc:
            heuristic.schema_warnings = list(heuristic.schema_warnings) + [f"recommendation_decision_fallback: {type(exc).__name__}"]
            metadata["recommendation_decision_error"] = str(exc)
            decision = heuristic
        else:
            metadata.update(response.metadata)
            metadata["advisor_provider_used"] = response.provider
            metadata["advisor_model_used"] = response.model
            metadata["recommendation_decision_method"] = decision.decision_method
            metadata["recommendation_decision_schema_warnings"] = list(decision.schema_warnings)
        metadata["recommendation_decision_latency_seconds"] = round(time.perf_counter() - started, 6)
        return decision, metadata


def heuristic_recommendation_decision(
    *,
    intent_profile: UserIntentProfile | dict[str, Any],
    recommendation: dict[str, Any],
    diagnostics: dict[str, Any],
    evidence_payload: dict[str, Any],
    validator_report: dict[str, Any],
    advisor_provider_requested: str | None,
    advisor_model_requested: str | None,
    advisor_provider_used: str | None,
    advisor_model_used: str | None,
) -> RecommendationDecision:
    intent = model_to_dict(intent_profile)
    models = diagnostics.get("models") or {}
    leaderboard = _leaderboard_summary(diagnostics)
    executor = str(diagnostics.get("recommendation") or "")
    selected_metrics = models.get(executor, {}) if isinstance(models, dict) else {}
    baseline = _best_available_model(models, ["ridge", "lasso", "ols"])
    nonlinear = _best_available_model(models, ["hist_gradient_boosting", "random_forest"])
    improvement = _relative_rmse_improvement(models.get(baseline, {}), selected_metrics) if baseline and selected_metrics else 0.0
    material_gain = improvement >= _material_gain_threshold(intent)

    recommended = _advisor_model_choice(
        intent=intent,
        executor=executor,
        baseline=baseline,
        nonlinear=nonlinear,
        material_gain=material_gain,
    )
    constraints = _diagnostic_constraints(diagnostics)
    trade_offs = _trade_offs(
        intent=intent,
        executor=executor,
        recommended=recommended,
        baseline=baseline,
        nonlinear=nonlinear,
        improvement=improvement,
        constraints=constraints,
    )
    why_diff = None
    if executor and recommended and _normalize_model(recommended) != _normalize_model(executor):
        why_diff = (
            "The executor winner is the best empirical candidate among tested models, but the advisor recommendation reflects "
            "the user's interpretability, robustness, software, and communication preferences plus Validator guardrails."
        )

    evidence_ids = _dedupe(
        list(recommendation.get("evidence_source_ids") or [])
        + list(evidence_payload.get("source_ids") or [])
        + _workflow_evidence_ids(recommendation)
        + _model_specific_evidence(recommended)
    )
    workflow = _software_workflow(recommendation, intent, recommended)
    return RecommendationDecision(
        user_intent_profile=intent_profile,
        executor_selected_model=executor,
        executor_selection_basis=diagnostics.get("recommendation_reason") or "lowest held-out test RMSE among the bounded candidates",
        executor_ranking_metric="test_rmse",
        executor_leaderboard_summary=leaderboard,
        advisor_recommended_model=recommended or recommendation.get("primary_model_family", ""),
        advisor_recommended_workflow=_workflow_label(intent, recommended),
        compact_style_label=str(intent.get("compact_style_label") or ""),
        performance_candidate=executor or nonlinear,
        interpretable_baseline=baseline,
        nonlinear_benchmark=nonlinear,
        software_workflow=workflow,
        rag_evidence_used_for_recommendation=evidence_ids,
        diagnostic_constraints=constraints,
        trade_offs=trade_offs,
        why_recommendation_may_differ_from_executor=why_diff,
        confidence=_decision_confidence(intent, selected_metrics, evidence_ids, validator_report),
        decision_method="heuristic_fallback",
        advisor_provider_requested=advisor_provider_requested,
        advisor_model_requested=advisor_model_requested,
        advisor_provider_used=advisor_provider_used,
        advisor_model_used=advisor_model_used,
    )


def _advisor_model_choice(
    *,
    intent: dict[str, Any],
    executor: str,
    baseline: str | None,
    nonlinear: str | None,
    material_gain: bool,
) -> str:
    performance_high = intent.get("performance_priority") == "high"
    interpretability_high = intent.get("interpretability_priority") == "high"
    robustness_high = intent.get("robustness_priority") == "high" or intent.get("risk_tolerance") == "low"
    black_box_sensitive = any("black" in item.lower() for item in intent.get("negative_preferences", []))

    if not executor:
        return _family_for_executor_model(baseline or nonlinear or "")
    if performance_high and executor in NONLINEAR_MODELS and not (interpretability_high or robustness_high or black_box_sensitive):
        return executor
    if performance_high and executor in NONLINEAR_MODELS and material_gain and not robustness_high:
        return executor
    if (interpretability_high or robustness_high or black_box_sensitive) and baseline:
        return _family_for_executor_model(baseline)
    if executor in NONLINEAR_MODELS and material_gain:
        return executor
    return _family_for_executor_model(baseline or executor)


def _decision_from_payload(
    payload: dict[str, Any],
    *,
    fallback: RecommendationDecision,
    parse_method: str,
    advisor_provider_requested: str | None,
    advisor_model_requested: str | None,
    advisor_provider_used: str | None,
    advisor_model_used: str | None,
) -> RecommendationDecision:
    fallback_dict = model_to_dict(fallback)
    allowed = _allowed_recommended_models(fallback)
    requested = str(payload.get("advisor_recommended_model") or fallback.advisor_recommended_model).strip()
    normalized = _normalize_model(requested)
    if normalized not in allowed:
        raise IntentSchemaError(f"RecommendationDecision returned unsupported advisor_recommended_model={requested!r}")
    merged = {**fallback_dict, **payload}
    merged["advisor_recommended_model"] = requested or fallback.advisor_recommended_model
    merged["executor_selected_model"] = fallback.executor_selected_model
    merged["executor_leaderboard_summary"] = fallback.executor_leaderboard_summary
    merged["performance_candidate"] = fallback.performance_candidate
    merged["interpretable_baseline"] = fallback.interpretable_baseline
    merged["nonlinear_benchmark"] = fallback.nonlinear_benchmark
    merged["rag_evidence_used_for_recommendation"] = _dedupe(
        _as_str_list(merged.get("rag_evidence_used_for_recommendation")) or fallback.rag_evidence_used_for_recommendation
    )
    merged["diagnostic_constraints"] = _dedupe(_as_str_list(merged.get("diagnostic_constraints")) or fallback.diagnostic_constraints)
    merged["trade_offs"] = _dedupe(_as_str_list(merged.get("trade_offs")) or fallback.trade_offs)
    merged["confidence"] = _clamp_float(merged.get("confidence"), fallback.confidence)
    merged["decision_method"] = parse_method
    merged["advisor_provider_requested"] = advisor_provider_requested
    merged["advisor_model_requested"] = advisor_model_requested
    merged["advisor_provider_used"] = advisor_provider_used
    merged["advisor_model_used"] = advisor_model_used
    merged["schema_warnings"] = _as_str_list(merged.get("schema_warnings"))
    return RecommendationDecision(**merged)


def apply_decision_to_recommendation(
    recommendation: dict[str, Any],
    decision: RecommendationDecision | dict[str, Any],
    *,
    evidence_status: str,
) -> dict[str, Any]:
    payload = dict(recommendation)
    decision_payload = model_to_dict(decision)
    recommended = _normalize_model(decision_payload.get("advisor_recommended_model"))
    if recommended in {"hist_gradient_boosting", "random_forest"}:
        method = "HistGradientBoostingRegressor" if recommended == "hist_gradient_boosting" else "RandomForestRegressor"
        payload["primary_model_family"] = recommended
        payload["primary_methods"] = [method]
        payload["rationale"] = _dedupe(
            [
                f"The advisor selected {method} as the primary path after combining the user's intent with executor metrics, diagnostics, intervals, and retrieved evidence.",
                *decision_payload.get("trade_offs", [])[:3],
                *payload.get("rationale", [])[:2],
            ]
        )
        payload["alternatives_considered"] = _ensure_interpretable_alternative(payload.get("alternatives_considered", []), decision_payload)
        payload["python_workflow"] = _performance_python_workflow(recommended)
        payload["r_workflow"] = _performance_r_workflow(recommended)
        payload["evidence_source_ids"] = _dedupe(
            list(payload.get("evidence_source_ids") or [])
            + _model_specific_evidence(recommended)
            + list(decision_payload.get("rag_evidence_used_for_recommendation") or [])
        )
        payload["evidence_status"] = evidence_status
    elif recommended in {"regularized_linear_models", "ridge", "lasso", "linear_baseline", "ols"}:
        payload["primary_model_family"] = "regularized_linear_models" if recommended in {"ridge", "lasso"} else recommended
        payload["rationale"] = _dedupe(list(decision_payload.get("trade_offs", [])[:3]) + list(payload.get("rationale", [])))
        payload["evidence_source_ids"] = _dedupe(list(payload.get("evidence_source_ids") or []) + list(decision_payload.get("rag_evidence_used_for_recommendation") or []))
        payload["evidence_status"] = evidence_status
    payload["software_preference"] = _recommendation_software_preference(decision_payload)
    payload["user_intent_profile"] = model_to_dict(decision_payload.get("user_intent_profile") or {})
    payload["recommendation_decision"] = decision_payload
    return payload


def _decision_prompt(
    *,
    intent_profile: UserIntentProfile | dict[str, Any],
    recommendation: dict[str, Any],
    diagnostics: dict[str, Any],
    evidence_payload: dict[str, Any],
    validator_report: dict[str, Any],
    heuristic: RecommendationDecision,
) -> str:
    return "\n".join(
        [
            "Return one JSON object for RecommendationDecision.",
            "You may choose advisor_recommended_model only from these allowed values:",
            ", ".join(sorted(_allowed_recommended_models(heuristic))),
            "Do not change executor_selected_model; it is determined by metrics.",
            "Justify the recommendation from the full intent profile, executor metrics, diagnostics, conformal results, RAG evidence, and Validator constraints.",
            "Do not claim RAG determined the empirical winner.",
            "Required output keys: advisor_recommended_model, advisor_recommended_workflow, compact_style_label, diagnostic_constraints, trade_offs, why_recommendation_may_differ_from_executor, confidence.",
            "Heuristic proposal JSON:",
            json.dumps(model_to_dict(heuristic), indent=2, sort_keys=True, default=str),
            "Intent profile JSON:",
            json.dumps(model_to_dict(intent_profile), indent=2, sort_keys=True, default=str),
            "Base recommendation JSON:",
            json.dumps(recommendation, indent=2, sort_keys=True, default=str),
            "Diagnostics JSON:",
            json.dumps(_diagnostics_for_prompt(diagnostics), indent=2, sort_keys=True, default=str),
            "Validator report JSON:",
            json.dumps(validator_report, indent=2, sort_keys=True, default=str),
            f"Retrieved evidence source IDs: {', '.join(evidence_payload.get('source_ids') or [])}",
        ]
    )


def _decision_system_prompt() -> str:
    return (
        "You are a structured statistical workflow advisor. You reason about trade-offs but cannot alter executor metrics. "
        "Return JSON only and do not expose hidden reasoning."
    )


def _leaderboard_summary(diagnostics: dict[str, Any]) -> list[dict[str, Any]]:
    rows = diagnostics.get("leaderboard") or []
    if rows:
        return [
            {
                "model": row.get("model"),
                "test_rmse": row.get("rmse"),
                "test_r2": row.get("r2"),
                "empirical_coverage": row.get("empirical_coverage"),
                "average_interval_width": row.get("average_interval_width"),
                "selected": row.get("selected"),
            }
            for row in rows
        ]
    models = diagnostics.get("models") or {}
    summary = []
    for model, values in models.items():
        if isinstance(values, dict):
            summary.append(
                {
                    "model": model,
                    "test_rmse": values.get("test_rmse"),
                    "test_r2": values.get("test_r2"),
                    "empirical_coverage": values.get("empirical_coverage"),
                    "average_interval_width": values.get("average_interval_width"),
                    "selected": model == diagnostics.get("recommendation"),
                }
            )
    return sorted(summary, key=lambda row: float(row["test_rmse"]) if row.get("test_rmse") is not None else math.inf)


def _best_available_model(models: dict[str, Any], candidates: list[str]) -> str | None:
    best_model = None
    best_rmse = math.inf
    for name in candidates:
        metrics = models.get(name)
        if not isinstance(metrics, dict) or metrics.get("test_rmse") is None:
            continue
        rmse = float(metrics["test_rmse"])
        if rmse < best_rmse:
            best_model = name
            best_rmse = rmse
    return best_model


def _relative_rmse_improvement(baseline_metrics: dict[str, Any], selected_metrics: dict[str, Any]) -> float:
    baseline = baseline_metrics.get("test_rmse")
    selected = selected_metrics.get("test_rmse")
    if baseline is None or selected is None or float(baseline) <= 0:
        return 0.0
    return max(0.0, (float(baseline) - float(selected)) / float(baseline))


def _material_gain_threshold(intent: dict[str, Any]) -> float:
    if intent.get("risk_tolerance") == "low" or intent.get("robustness_priority") == "high":
        return 0.10
    if intent.get("interpretability_priority") == "high":
        return 0.075
    return 0.05


def _diagnostic_constraints(diagnostics: dict[str, Any]) -> list[str]:
    diag = _flatten_diagnostics(diagnostics)
    constraints: list[str] = []
    if diag.get("max_vif", 0.0) > 10 or diag.get("condition_number", 0.0) > 30:
        constraints.append("High collinearity limits stable individual coefficient interpretation.")
    if diag.get("breusch_pagan_pvalue", 1.0) < 0.05:
        constraints.append("Heteroscedasticity requires robust inference caveats for linear-model claims.")
    if diag.get("high_missingness_columns"):
        constraints.append("High-missingness columns require explicit preprocessing and caveats.")
    if diag.get("high_cardinality_categorical_columns"):
        constraints.append("High-cardinality categorical predictors require encoding and leakage-aware validation caveats.")
    selected = _selected_metrics(diagnostics)
    if selected.get("target_coverage") is not None and selected.get("empirical_coverage") is not None:
        if float(selected["empirical_coverage"]) + 0.02 < float(selected["target_coverage"]):
            constraints.append("Empirical conformal coverage is below target; interval calibration should be reviewed.")
    return constraints


def _trade_offs(
    *,
    intent: dict[str, Any],
    executor: str,
    recommended: str,
    baseline: str | None,
    nonlinear: str | None,
    improvement: float,
    constraints: list[str],
) -> list[str]:
    tradeoffs: list[str] = []
    if executor:
        tradeoffs.append(f"The deterministic executor selected `{executor}` from the bounded candidate set using held-out metrics.")
    if baseline and nonlinear:
        tradeoffs.append(
            f"The best nonlinear candidate should be compared against the interpretable baseline `{baseline}`; the observed RMSE improvement is about {improvement:.1%} when both metrics are available."
        )
    if intent.get("interpretability_priority") == "high":
        tradeoffs.append("The user's interpretability and audience needs increase the value of a reportable regularized baseline.")
    if intent.get("performance_priority") == "high":
        tradeoffs.append("The user's performance priority gives extra weight to the empirical winner when the predictive gain is material.")
    if intent.get("robustness_priority") == "high" or intent.get("risk_tolerance") == "low":
        tradeoffs.append("The user's conservative risk posture favors avoiding unsupported or overconfident model claims.")
    if intent.get("uncertainty_priority") == "high":
        tradeoffs.append("Prediction intervals must be reported as split-conformal marginal intervals with empirical coverage and width.")
    if _normalize_model(recommended) != _normalize_model(executor):
        tradeoffs.append("The advisor recommendation differs from the executor winner because user-facing defensibility can differ from pure predictive rank.")
    tradeoffs.extend(constraints[:2])
    return _dedupe(tradeoffs)


def _decision_confidence(intent: dict[str, Any], selected_metrics: dict[str, Any], evidence_ids: list[str], validator_report: dict[str, Any]) -> float:
    confidence = 0.55
    if selected_metrics:
        confidence += 0.15
    if len(evidence_ids) >= 4:
        confidence += 0.15
    if not validator_report.get("blocking_issues"):
        confidence += 0.1
    if intent.get("ambiguities"):
        confidence -= 0.1
    return max(0.0, min(0.95, confidence))


def _software_workflow(recommendation: dict[str, Any], intent: dict[str, Any], recommended: str) -> dict[str, Any]:
    if intent.get("software_preference") == "r":
        return dict(recommendation.get("r_workflow") or _performance_r_workflow(_normalize_model(recommended)))
    return dict(recommendation.get("python_workflow") or _performance_python_workflow(_normalize_model(recommended)))


def _workflow_label(intent: dict[str, Any], recommended: str) -> str:
    ecosystem = "r" if intent.get("software_preference") == "r" else "python"
    return f"{ecosystem}_{_normalize_model(recommended) or 'workflow'}_with_conformal_intervals"


def _recommendation_software_preference(decision_payload: dict[str, Any]) -> str:
    intent = model_to_dict(decision_payload.get("user_intent_profile") or {})
    preference = intent.get("software_preference")
    if preference == "r":
        return "r"
    if preference == "python":
        return "python"
    return "balanced"


def _family_for_executor_model(model: str) -> str:
    normalized = _normalize_model(model)
    if normalized in {"ridge", "lasso"}:
        return "regularized_linear_models"
    if normalized == "ols":
        return "linear_baseline"
    return normalized


def _normalize_model(value: Any) -> str:
    text = str(value or "").strip().lower()
    aliases = {
        "histgradientboostingregressor": "hist_gradient_boosting",
        "hist gradient boosting": "hist_gradient_boosting",
        "gradient_boosting": "hist_gradient_boosting",
        "randomforestregressor": "random_forest",
        "random forest": "random_forest",
        "ridgecv": "ridge",
        "lassocv": "lasso",
    }
    return aliases.get(text.replace(" ", "_"), aliases.get(text, text))


def _model_specific_evidence(model: str) -> list[str]:
    normalized = _normalize_model(model)
    if normalized == "hist_gradient_boosting":
        return ["sklearn_hist_gradient_boosting_docs", "sklearn_ensemble_user_guide", "gbdt_vs_dl_tabular"]
    if normalized == "random_forest":
        return ["sklearn_random_forest_regressor_docs", "sklearn_ensemble_user_guide", "r_ranger_docs"]
    if normalized in {"regularized_linear_models", "ridge", "lasso"}:
        return ["sklearn_ridgecv_docs", "sklearn_elasticnetcv_docs", "r_glmnet_docs"]
    return []


def _workflow_evidence_ids(recommendation: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ["python_workflow", "r_workflow"]:
        ids.extend((recommendation.get(key) or {}).get("evidence_source_ids") or [])
    return ids


def _performance_python_workflow(model: str) -> dict[str, Any]:
    normalized = _normalize_model(model)
    method = "HistGradientBoostingRegressor" if normalized == "hist_gradient_boosting" else "RandomForestRegressor"
    source_ids = _model_specific_evidence(normalized) + ["sklearn_pipeline_docs", "sklearn_model_selection", "mapie_regression_docs"]
    return {
        "ecosystem": "python",
        "packages": ["scikit-learn", "MAPIE"],
        "workflow_steps": [
            "Keep preprocessing inside a split-aware scikit-learn Pipeline.",
            f"Fit {method} as the performance candidate and compare it against RidgeCV or ElasticNetCV.",
            "Calibrate split conformal intervals on data disjoint from training.",
            "Report RMSE, R2, empirical coverage, and average interval width.",
        ],
        "evidence_source_ids": _dedupe(source_ids),
        "caveats": ["Do not describe the nonlinear model as more interpretable than the regularized baseline.", "Do not tune or calibrate on the final test split."],
    }


def _performance_r_workflow(model: str) -> dict[str, Any]:
    normalized = _normalize_model(model)
    packages = ["tidymodels", "conformalInference"]
    source_ids = ["tidymodels_docs", "r_conformal_inference_docs"]
    if normalized == "random_forest":
        packages.append("ranger")
        source_ids.append("r_ranger_docs")
    else:
        packages.append("xgboost")
        source_ids.append("r_xgboost_docs")
    return {
        "ecosystem": "r",
        "packages": packages,
        "workflow_steps": [
            "Use rsample/tidymodels-style resampling to keep preprocessing inside validation.",
            "Compare the nonlinear performance candidate against a glmnet ridge or elastic-net baseline.",
            "Report held-out metrics and split-conformal interval behavior.",
        ],
        "evidence_source_ids": _dedupe(source_ids),
        "caveats": ["Keep the regularized baseline for communication when interpretability matters."],
    }


def _ensure_interpretable_alternative(alternatives: list[dict[str, Any]], decision_payload: dict[str, Any]) -> list[dict[str, Any]]:
    existing = [dict(item) for item in alternatives]
    if any(str(item.get("method_or_family", "")).lower().startswith("ridge") or "regularized" in str(item.get("method_or_family", "")).lower() for item in existing):
        return existing
    baseline = decision_payload.get("interpretable_baseline") or "ridge"
    existing.insert(
        0,
        {
            "method_or_family": "RidgeCV / ElasticNetCV",
            "status": "interpretable_baseline",
            "reason": f"Use `{baseline}` as the reportable regularized baseline when communication or conservative claims matter.",
            "evidence_source_ids": ["sklearn_ridgecv_docs", "sklearn_elasticnetcv_docs", "r_glmnet_docs"],
        },
    )
    return existing


def _allowed_recommended_models(decision: RecommendationDecision) -> set[str]:
    values = {
        _normalize_model(decision.executor_selected_model),
        _normalize_model(decision.performance_candidate),
        _normalize_model(decision.interpretable_baseline),
        _normalize_model(decision.nonlinear_benchmark),
        _normalize_model(decision.advisor_recommended_model),
        "regularized_linear_models",
    }
    values.update(_normalize_model(row.get("model")) for row in decision.executor_leaderboard_summary if row.get("model"))
    return {value for value in values if value}


def _selected_metrics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    selected = diagnostics.get("recommendation")
    models = diagnostics.get("models") or {}
    return models.get(selected, {}) if selected and isinstance(models, dict) else {}


def _flatten_diagnostics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    flattened = dict(diagnostics.get("diagnostics") or {})
    for key, value in diagnostics.items():
        flattened.setdefault(key, value)
    return flattened


def _diagnostics_for_prompt(diagnostics: dict[str, Any]) -> dict[str, Any]:
    return {
        "workflow_ready": diagnostics.get("workflow_ready"),
        "recommendation": diagnostics.get("recommendation"),
        "recommendation_reason": diagnostics.get("recommendation_reason"),
        "leaderboard": _leaderboard_summary(diagnostics),
        "diagnostics": diagnostics.get("diagnostics"),
        "schema_warnings": {
            "high_missingness_columns": _flatten_diagnostics(diagnostics).get("high_missingness_columns"),
            "high_cardinality_categorical_columns": _flatten_diagnostics(diagnostics).get("high_cardinality_categorical_columns"),
        },
    }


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


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        cleaned = str(value).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result
