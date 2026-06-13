"""EvidenceRule conversion and faithfulness helpers."""

from __future__ import annotations

from autostats_agent.contracts import DecisionRule, EvidenceChunk, EvidenceRule
from autostats_agent.rag.decision_rules import all_rules, rules_for_query


TEXT_STATUSES = {"ingested_text", "ingested_local_excerpt"}
METADATA_STATUSES = {"metadata_only", "open_access_pending_ingestion", "official_docs_pending_ingestion"}


def evidence_rules_for_query(query: str, evidence: list[EvidenceChunk] | None = None) -> list[EvidenceRule]:
    evidence = evidence or []
    return [_to_evidence_rule(rule, evidence) for rule in rules_for_query(query)]


def all_evidence_rules(evidence: list[EvidenceChunk] | None = None) -> list[EvidenceRule]:
    evidence = evidence or []
    return [_to_evidence_rule(rule, evidence) for rule in all_rules()]


def _to_evidence_rule(rule: DecisionRule, evidence: list[EvidenceChunk]) -> EvidenceRule:
    relevant = [chunk for chunk in evidence if chunk.source_id in set(rule.source_ids)]
    statuses = {chunk.evidence_status for chunk in relevant}
    if not relevant:
        evidence_status = "metadata_only"
    elif statuses <= TEXT_STATUSES:
        evidence_status = "text_grounded"
    elif statuses & TEXT_STATUSES and statuses & METADATA_STATUSES:
        evidence_status = "mixed"
    elif statuses & TEXT_STATUSES:
        evidence_status = "mixed"
    else:
        evidence_status = "metadata_only"
    snippets = [chunk.text[:360] for chunk in relevant[:4]]
    return EvidenceRule(
        rule_id=rule.rule_id,
        claim=rule.trigger,
        recommended_action=rule.recommended_action,
        forbidden_action=rule.forbidden_action,
        required_diagnostics=rule.required_diagnostics,
        methodology_tags=rule.methodology_tags,
        objective_tags=_infer_objective_tags(rule),
        software_recommendations=_infer_software_recommendations(rule),
        source_ids=rule.source_ids,
        evidence_snippets=snippets,
        evidence_status=evidence_status,
        strength=rule.strength,
        limitations=_limitations_for_status(evidence_status),
    )


def _infer_objective_tags(rule: DecisionRule) -> list[str]:
    tags = set(rule.methodology_tags)
    mapping = {
        "survival_analysis": ["survival_analysis"],
        "conformal_prediction": ["conformal_prediction", "uncertainty_quantification"],
        "calibration": ["calibrated_risk_prediction", "prediction"],
        "regularization": ["prediction", "high_dimensional_modeling", "tabular_ml"],
        "robust_inference": ["classical_inference"],
        "leakage": ["prediction", "tabular_ml"],
        "tabular_ml": ["prediction", "tabular_ml"],
    }
    output: list[str] = []
    for tag, objectives in mapping.items():
        if tag in tags:
            output.extend(objectives)
    return sorted(set(output or ["prediction"]))


def _infer_software_recommendations(rule: DecisionRule) -> list[str]:
    if "regularization" in rule.methodology_tags:
        return ["Python: scikit-learn Pipeline + StandardScaler + RidgeCV/ElasticNetCV", "R: glmnet with cross-validation"]
    if "robust_inference" in rule.methodology_tags:
        return ["Python: statsmodels OLS with cov_type='HC3'", "R: lm + sandwich/lmtest or fixest robust vcov"]
    if "conformal_prediction" in rule.methodology_tags:
        return ["Python: MAPIE or custom split conformal wrapper", "R: conformalInference"]
    if "survival_analysis" in rule.methodology_tags:
        return ["Python: lifelines or scikit-survival", "R: survival, rms, or flexsurv"]
    if "tabular_ml" in rule.methodology_tags:
        return ["Python: scikit-learn baselines, XGBoost/LightGBM/CatBoost when justified", "R: tidymodels/caret plus glmnet/ranger/xgboost"]
    return []


def _limitations_for_status(status: str) -> list[str]:
    if status == "text_grounded":
        return ["Evidence includes locally ingested text snippets."]
    if status == "mixed":
        return ["Evidence mixes locally ingested text with metadata-only or pending sources."]
    if status == "insufficient":
        return ["No adequate evidence was retrieved."]
    return ["Evidence is metadata-only; do not claim passage-level grounding."]
