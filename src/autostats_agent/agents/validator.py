"""Validator / Agente Critico."""

from __future__ import annotations

import re

from autostats_agent.contracts import (
    BlockedRecommendation,
    BlockingIssue,
    LibrarianClaim,
    ModelRecommendation,
    ValidatorReport,
    model_to_dict,
)
from autostats_agent.evidence.source_registry import SourceRegistry


class ValidatorAgent:
    """Blocks unsupported or statistically unsafe recommendations."""

    def validate(
        self,
        final_recommendation: str,
        model_metrics: dict,
        diagnostics: dict,
        librarian_claim: LibrarianClaim,
    ) -> ValidatorReport:
        blocking_issues: list[BlockingIssue] = []
        blocked: list[BlockedRecommendation] = []
        warnings: list[str] = []

        max_vif = diagnostics.get("max_vif", 0.0)
        condition_number = diagnostics.get("condition_number", 0.0)
        bp_pvalue = diagnostics.get("breusch_pagan_pvalue", 1.0)
        high_influence_count = diagnostics.get("high_influence_count", 0)
        leakage_features = diagnostics.get("leakage_features_detected", [])
        high_cardinality_categorical = diagnostics.get("high_cardinality_categorical_columns", [])

        if leakage_features:
            blocked.append(
                BlockedRecommendation(
                    model="leaky_linear",
                    reason="Target-derived or suspiciously target-correlated features detected.",
                    evidence=f"Detected leakage candidates: {', '.join(leakage_features)}.",
                    required_fix="Remove target-derived features and fit preprocessing only inside split-aware pipelines.",
                )
            )

        if max_vif > 10 or condition_number > 30:
            blocked.append(
                BlockedRecommendation(
                    model="ols_baseline_coefficient_interpretation",
                    reason="Severe multicollinearity makes individual OLS coefficient interpretation unstable.",
                    evidence=f"max VIF={max_vif:.2f}; condition number={condition_number:.2f}.",
                    required_fix="Report instability and prefer regularization, dimension reduction, or redundant-variable removal.",
                )
            )

        if bp_pvalue < 0.05:
            blocked.append(
                BlockedRecommendation(
                    model="classical_ols_inference",
                    reason="Heteroscedasticity invalidates classical OLS standard errors.",
                    evidence=f"Breusch-Pagan p-value={bp_pvalue:.4g}.",
                    required_fix="Use robust covariance such as HC3 and avoid classical p-value claims.",
                )
            )
            warnings.append("Prediction metrics can still be compared, but classical OLS inference is not defensible.")

        if high_influence_count > 0:
            blocked.append(
                BlockedRecommendation(
                    model="unqualified_ols_summary",
                    reason="Influential observations are present.",
                    evidence=f"{high_influence_count} observations exceed the Cook's-distance screening threshold.",
                    required_fix="Report influence diagnostics and run sensitivity analysis before strong parametric claims.",
                )
            )

        if high_cardinality_categorical:
            warnings.append(
                "High-cardinality categorical predictors were detected; keep preprocessing split-aware and review whether grouped, target-derived, or rare-level encodings are needed."
            )

        rf_metrics = model_metrics.get("random_forest", {})
        rf_gap = rf_metrics.get("generalization_gap", 0.0)
        if rf_gap > 0.45:
            blocked.append(
                BlockedRecommendation(
                    model="random_forest",
                    reason="Model is too flexible for an unqualified MVP recommendation.",
                    evidence=f"Random forest generalization gap={rf_gap:.2%}.",
                    required_fix="Tune model complexity, compare guarded tree/GBDT variants, and validate improvement with resampling.",
                )
            )

        source_ids = set(librarian_claim.source_ids)
        required_support = {
            "ridge": {"ridge_hoerl_kennard", "elastic_net_zou_hastie", "islr"},
            "random_forest": {"random_forests_breiman", "gbdt_vs_dl_tabular", "applied_predictive_modeling"},
            "ols_baseline": {"statsmodels_regression_diagnostics", "islr"},
        }
        expected = required_support.get(final_recommendation, set())
        missing = sorted(expected - source_ids)
        if missing:
            blocking_issues.append(
                BlockingIssue(
                    issue="Final recommendation lacks required RAG support.",
                    evidence=f"Missing source ids: {', '.join(missing)}.",
                    required_fix="Retrieve or register methodological evidence before recommending this model.",
                )
            )

        if final_recommendation == "random_forest" and any(item.model == "random_forest" for item in blocked):
            blocking_issues.append(
                BlockingIssue(
                    issue="Final recommendation is blocked by overfitting diagnostics.",
                    evidence=f"Random forest generalization gap={rf_gap:.2%}.",
                    required_fix="Choose a simpler validated model or tune and revalidate the forest.",
                )
            )

        final_metrics = model_metrics.get(final_recommendation, {})
        if not final_metrics:
            blocking_issues.append(
                BlockingIssue(
                    issue="Final recommendation has no metrics.",
                    evidence=f"No metrics found for {final_recommendation}.",
                    required_fix="Run the Executor before validating the recommendation.",
                )
            )

        approved = len(blocking_issues) == 0
        rag_support_check = "passed" if not missing else "failed"
        return ValidatorReport(
            approved=approved,
            final_recommendation=final_recommendation if approved else None,
            blocking_issues=blocking_issues,
            blocked_recommendations=blocked,
            non_blocking_warnings=warnings,
            rag_support_check=rag_support_check,
        )

    def review_report_claims(
        self,
        report_text: str,
        *,
        retrieved_source_ids: list[str],
        validator_approved: bool,
    ) -> dict:
        """Detect unsupported claims in LLM or deterministic report drafts."""

        text = report_text.lower()
        source_ids = set(retrieved_source_ids)
        unsupported: list[dict[str, str]] = []
        if _contains_unsupported_causal_language(text) and not any(
            "causal" in source_id or source_id in {"dowhy_docs", "econml_docs"} for source_id in source_ids
        ):
            unsupported.append(
                {
                    "claim": "causal language",
                    "reason": "Report uses causal language without causal-inference evidence or identification checks.",
                }
            )
        if _contains_unsupported_conditional_coverage(text) and "conformal_risk_control" not in source_ids:
            unsupported.append(
                {
                    "claim": "conditional coverage",
                    "reason": "Ordinary conformal evidence does not justify an unconditional claim of conditional coverage.",
                }
            )
        if "ols coefficients are stable" in text or "stable ols coefficients" in text:
            unsupported.append(
                {
                    "claim": "stable OLS coefficients",
                    "reason": "Severe multicollinearity blocks stable individual OLS coefficient interpretation.",
                }
            )
        if "validator approved" in text and not validator_approved:
            unsupported.append(
                {
                    "claim": "validator approval",
                    "reason": "Report claims approval even though the deterministic Validator did not approve.",
                }
            )
        return {
            "approved": not unsupported and validator_approved,
            "unsupported_claims_detected": unsupported,
            "retrieved_source_ids": retrieved_source_ids,
            "validator_approved": validator_approved,
        }

    def validate_model_recommendation(
        self,
        recommendation: ModelRecommendation | dict,
        *,
        diagnostics: dict | None = None,
        evidence_profiles: dict | None = None,
        llm_text: str | None = None,
    ) -> dict:
        """Validate the ModelAdvisor output before it is surfaced to users."""

        diagnostics = diagnostics or {}
        recommendation_payload = model_to_dict(recommendation)
        blocking_issues: list[dict[str, str]] = []
        blocked_recommendations: list[dict[str, str]] = []
        warnings: list[str] = []

        family = str(recommendation_payload.get("primary_model_family", ""))
        objective = [str(item) for item in recommendation_payload.get("interpreted_objective", [])]
        problem_type = str(recommendation_payload.get("problem_type", "unknown"))
        evidence_source_ids = list(recommendation_payload.get("evidence_source_ids", []))
        evidence_status = str(recommendation_payload.get("evidence_status", "insufficient"))
        required_diagnostics = list(recommendation_payload.get("required_diagnostics", []))
        forbidden_claims = " ".join(recommendation_payload.get("forbidden_claims", [])).lower()
        rationale_text = " ".join(recommendation_payload.get("rationale", [])).lower()
        missing_information = list(recommendation_payload.get("missing_information", []))

        if not evidence_source_ids:
            blocking_issues.append(
                {
                    "issue": "model_recommendation_lacks_evidence",
                    "evidence": "ModelAdvisor returned no evidence_source_ids.",
                    "required_fix": "Attach source IDs from the model/software documentation corpus.",
                }
            )
        if evidence_status in {"metadata_only", "insufficient"}:
            blocking_issues.append(
                {
                    "issue": "model_recommendation_not_text_grounded",
                    "evidence": f"evidence_status={evidence_status}",
                    "required_fix": "Use full-text or otherwise retrieval-ready evidence before making a recommendation.",
                }
            )
        elif evidence_status == "mixed":
            warnings.append("Recommendation uses mixed provenance; report which sources are text-grounded versus metadata-only.")

        registry = SourceRegistry()
        missing_registry_sources = sorted(source_id for source_id in _all_workflow_source_ids(recommendation_payload) if not registry.get(source_id))
        if missing_registry_sources:
            blocking_issues.append(
                {
                    "issue": "unregistered_evidence_sources",
                    "evidence": f"Missing registry entries: {', '.join(missing_registry_sources)}.",
                    "required_fix": "Register the evidence source IDs before using them in recommendations.",
                }
            )

        for workflow_key in ["python_workflow", "r_workflow"]:
            workflow = recommendation_payload.get(workflow_key) or {}
            if workflow.get("packages") and not workflow.get("evidence_source_ids"):
                blocking_issues.append(
                    {
                        "issue": f"{workflow_key}_lacks_evidence",
                        "evidence": f"{workflow_key} has packages but no evidence_source_ids.",
                        "required_fix": "Attach package documentation source IDs to the software workflow.",
                    }
                )

        if family.startswith("clarification_required") or missing_information:
            blocking_issues.append(
                {
                    "issue": "clarification_required_before_recommendation",
                    "evidence": f"Missing information: {', '.join(missing_information) or family}.",
                    "required_fix": "Answer the clarification questions and rerun before presenting an executable model recommendation.",
                }
            )

        diag = _flatten_diagnostics(diagnostics)
        if "causal_inference" in objective or problem_type == "causal" or "causal" in family:
            needed = {"treatment", "outcome", "confounders", "estimand"}
            missing_causal = needed.intersection(set(missing_information))
            if missing_causal:
                blocked_recommendations.append(
                    {
                        "model": family or "causal_estimator",
                        "reason": "Causal estimation is blocked until identification inputs are explicit.",
                        "evidence": f"Missing: {', '.join(sorted(missing_causal))}.",
                        "required_fix": "Define treatment, outcome, estimand, confounders, and identification assumptions.",
                    }
                )
        if problem_type != "causal" and "causal effect" in rationale_text and "without" not in rationale_text:
            blocking_issues.append(
                {
                    "issue": "unsupported_causal_claim",
                    "evidence": "Recommendation rationale uses causal-effect language outside a causal workflow.",
                    "required_fix": "Rephrase as predictive association or collect causal identification inputs.",
                }
            )

        if ("survival" in family or problem_type == "survival") and {"duration_variable", "event_indicator"}.intersection(missing_information):
            blocked_recommendations.append(
                {
                    "model": family or "survival_model",
                    "reason": "Survival analysis requires duration and event/censoring variables.",
                    "evidence": f"Missing: {', '.join(missing_information)}.",
                    "required_fix": "Specify duration and event indicator columns.",
                }
            )
        if ("time_series" in family or problem_type == "time_series") and "time_column" in missing_information:
            blocked_recommendations.append(
                {
                    "model": family or "time_series_model",
                    "reason": "Forecasting requires an explicit temporal index.",
                    "evidence": "time_column is missing.",
                    "required_fix": "Specify the time column and use temporal validation.",
                }
            )

        if any("conformal" in item for item in objective + [family]):
            for required in ["calibration_split", "empirical_coverage", "exchangeability_statement"]:
                if required not in required_diagnostics:
                    blocking_issues.append(
                        {
                            "issue": f"conformal_missing_{required}",
                            "evidence": f"{required} not listed in required diagnostics.",
                            "required_fix": "Require calibration split, empirical coverage, and exchangeability reporting for conformal intervals.",
                        }
                    )

        if diag.get("breusch_pagan_pvalue", 1.0) < 0.05 and "linear_models_classical_inference" in family:
            workflow_text = _workflow_text(recommendation_payload).lower()
            if "hc3" not in workflow_text and "sandwich" not in workflow_text and "robust" not in workflow_text:
                blocking_issues.append(
                    {
                        "issue": "heteroscedasticity_without_robust_covariance",
                        "evidence": f"Breusch-Pagan p-value={diag.get('breusch_pagan_pvalue'):.4g}.",
                        "required_fix": "Require HC3/sandwich robust covariance or block classical p-value claims.",
                    }
                )
            if "classical ols" not in forbidden_claims and "heteroscedasticity" not in forbidden_claims:
                warnings.append("Heteroscedasticity is present; make the blocked classical inference claim explicit.")
        if diag.get("max_vif", 0.0) > 10 and "linear" in family and "multicollinearity" not in forbidden_claims:
            blocking_issues.append(
                {
                    "issue": "multicollinearity_without_forbidden_claim",
                    "evidence": f"max VIF={diag.get('max_vif'):.2f}.",
                    "required_fix": "Forbid stable individual coefficient interpretation under severe multicollinearity.",
                }
            )

        if llm_text:
            report_review = self.review_report_claims(
                llm_text,
                retrieved_source_ids=evidence_source_ids,
                validator_approved=not blocking_issues and not blocked_recommendations,
            )
            for unsupported in report_review.get("unsupported_claims_detected", []):
                blocking_issues.append(
                    {
                        "issue": f"unsupported_llm_claim_{unsupported.get('claim', 'claim')}",
                        "evidence": unsupported.get("reason", ""),
                        "required_fix": "Remove or ground the unsupported claim before publishing the final answer.",
                    }
                )

        approved = not blocking_issues and not blocked_recommendations
        return {
            "approved": approved,
            "final_recommendation": family if approved else None,
            "validator_status": "approved" if approved else "blocked",
            "blocking_issues": blocking_issues,
            "blocked_recommendations": blocked_recommendations,
            "non_blocking_warnings": warnings,
            "rag_support_check": "passed" if evidence_status in {"text_grounded", "mixed"} and evidence_source_ids else "failed",
            "evidence_profiles": evidence_profiles or {},
        }

    def validate_conformal(self, conformal_metrics: dict, report_text: str = "") -> dict:
        """Validate split conformal workflow assumptions and reporting."""

        blocking_issues: list[dict[str, str]] = []
        warnings: list[str] = []
        required_true = {
            "calibration_split_exists": "Use a separate calibration split.",
            "calibration_disjoint_from_training": "Calibration data must not be used for model fitting.",
            "empirical_coverage_reported": "Report empirical coverage on untouched test data.",
            "exchangeability_assumption_stated": "State the exchangeability assumption.",
        }
        for key, fix in required_true.items():
            if not conformal_metrics.get(key, False):
                blocking_issues.append(
                    {
                        "issue": key,
                        "evidence": f"{key}={conformal_metrics.get(key)}",
                        "required_fix": fix,
                    }
                )

        text = report_text.lower()
        unsupported_conditional_phrases = [
            "guarantees conditional coverage",
            "guarantee conditional coverage",
            "provides conditional coverage",
            "conditional coverage guarantee",
        ]
        if any(phrase in text for phrase in unsupported_conditional_phrases) and not conformal_metrics.get(
            "conditional_coverage_supported", False
        ):
            blocking_issues.append(
                {
                    "issue": "unsupported_conditional_coverage_claim",
                    "evidence": "Report uses conditional coverage language without method-specific support.",
                    "required_fix": "State only marginal coverage for ordinary split conformal prediction.",
                }
            )

        target = conformal_metrics.get("target_coverage")
        empirical = conformal_metrics.get("empirical_coverage")
        if target is not None and empirical is not None and empirical + 0.02 < target:
            warnings.append(
                f"Empirical coverage {empirical:.3f} is below target {target:.3f}; inspect calibration design and sample size."
            )

        return {
            "approved": len(blocking_issues) == 0,
            "blocking_issues": blocking_issues,
            "non_blocking_warnings": warnings,
            "rag_support_check": conformal_metrics.get("rag_support_check", "unknown"),
        }


def _contains_unsupported_causal_language(text: str) -> bool:
    sentences = _split_sentences(text)
    causal_patterns = [
        r"\bcausal (?:treatment )?(?:effect|effects|impact|impacts|relationship|relationships|inference|claim|claims|evidence)\b",
        r"\bcauses\b",
        r"\bproves causal\b",
        r"\bshows causal\b",
        r"\bestablishes causal\b",
    ]
    for sentence in sentences:
        if "causal" not in sentence:
            continue
        if _is_guardrail_sentence(sentence):
            continue
        if any(re.search(pattern, sentence) for pattern in causal_patterns):
            return True
    return False


def _contains_unsupported_conditional_coverage(text: str) -> bool:
    for sentence in _split_sentences(text):
        if "conditional coverage" not in sentence:
            continue
        if _is_guardrail_sentence(sentence):
            continue
        return True
    return False


def _split_sentences(text: str) -> list[str]:
    return [segment.strip() for segment in re.split(r"(?<=[.!?])\s+", text) if segment.strip()]


def _is_guardrail_sentence(sentence: str) -> bool:
    broad_causal_guardrails = ["not", "no ", "without", "avoid", "do not", "don't", "cannot", "can't", "should not", "must not"]
    if "causal" in sentence and any(marker in sentence for marker in broad_causal_guardrails):
        return True
    guardrails = [
        "do not",
        "don't",
        "would not",
        "wouldn't",
        "should not",
        "must not",
        "cannot",
        "can't",
        "never",
        "avoid",
        "without",
        "are not causal",
        "is not causal",
        "not be interpreted as causal",
        "not be treated as causal",
        "not causal",
        "not conditional coverage",
        "not unrestricted conditional coverage",
        "no conditional coverage",
        "no causal",
    ]
    return any(marker in sentence for marker in guardrails)


def _flatten_diagnostics(diagnostics: dict) -> dict:
    flattened = dict(diagnostics.get("diagnostics") or {})
    for key, value in diagnostics.items():
        flattened.setdefault(key, value)
    return flattened


def _all_workflow_source_ids(recommendation: dict) -> list[str]:
    source_ids = list(recommendation.get("evidence_source_ids", []))
    for key in ["python_workflow", "r_workflow"]:
        source_ids.extend((recommendation.get(key) or {}).get("evidence_source_ids", []))
    for item in recommendation.get("alternatives_considered", []):
        source_ids.extend(item.get("evidence_source_ids", []))
    seen = set()
    result = []
    for source_id in source_ids:
        if source_id not in seen:
            seen.add(source_id)
            result.append(source_id)
    return result


def _workflow_text(recommendation: dict) -> str:
    parts: list[str] = []
    for key in ["primary_methods", "rationale", "required_diagnostics", "forbidden_claims", "limitations"]:
        parts.extend(str(item) for item in recommendation.get(key, []))
    for workflow_key in ["python_workflow", "r_workflow"]:
        workflow = recommendation.get(workflow_key) or {}
        for key in ["packages", "workflow_steps", "caveats"]:
            parts.extend(str(item) for item in workflow.get(key, []))
    return " ".join(parts)
