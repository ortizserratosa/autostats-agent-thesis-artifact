"""Deterministic evidence cards grounded in source provenance."""

from __future__ import annotations

from collections import Counter

from autostats_agent.contracts import EvidenceCard, LibrarianClaim
from autostats_agent.evidence.source_registry import SourceRegistry


def build_evidence_cards(
    *,
    diagnostics: dict,
    validator_report: dict,
    librarian_claim: LibrarianClaim,
    registry: SourceRegistry | None = None,
) -> list[EvidenceCard]:
    if not diagnostics.get("workflow_ready", True):
        return []
    registry = registry or SourceRegistry()
    cards: list[EvidenceCard] = []
    for spec in _card_specs(diagnostics):
        representation_counts: Counter[str] = Counter()
        provenance_type_counts: Counter[str] = Counter()
        supporting_sources: list[dict[str, object]] = []
        snippets: list[str] = []
        for source_id in spec["source_ids"]:
            source = registry.get(source_id)
            profile = registry.provenance_profile(source_id) or {
                "source_id": source_id,
                "provenance_type": "registry_metadata",
                "text_representation": "metadata_only",
                "word_count": 0,
                "retrieval_ready": False,
            }
            representation_counts.update([str(profile["text_representation"])])
            provenance_type_counts.update([str(profile["provenance_type"])])
            supporting_sources.append(
                {
                    "source_id": source_id,
                    "title": source.title if source else source_id,
                    "url": source.url if source else "",
                    "reliability_tier": source.reliability_tier if source else "unknown",
                    "text_representation": profile["text_representation"],
                    "provenance_type": profile["provenance_type"],
                    "word_count": profile["word_count"],
                }
            )
            snippets.extend(_snippets_for_source(librarian_claim, source_id, source.notes if source else ""))
        limitations = list(spec.get("limitations", []))
        if representation_counts.get("full_text", 0) == 0:
            limitations.append("Local grounding for this card currently relies on summary notes or metadata rather than full-text corpus entries.")
        if representation_counts.get("metadata_only", 0) > 0:
            limitations.append("At least one cited source is metadata-only in the local corpus and should be treated as scope support rather than passage-level evidence.")
        if spec["role"] == "Selected model" and not validator_report.get("approved", False):
            limitations.append("Validator approval is not yet satisfied for the selected recommendation.")
        cards.append(
            EvidenceCard(
                card_id=spec["card_id"],
                title=spec["title"],
                role=spec["role"],
                claim=spec["claim"],
                python_tool=spec.get("python_tool", ""),
                r_tool=spec.get("r_tool", ""),
                source_ids=list(spec["source_ids"]),
                required_diagnostics=list(spec.get("required_diagnostics", [])),
                evidence_snippets=_unique_preserving_order(snippets)[:3],
                provenance_summary=dict(representation_counts),
                provenance_type_counts=dict(provenance_type_counts),
                supporting_sources=supporting_sources,
                limitations=_unique_preserving_order(limitations),
            )
        )
    return cards


def _card_specs(diagnostics: dict) -> list[dict[str, object]]:
    items = diagnostics.get("diagnostics", {})
    recommendation = diagnostics.get("recommendation")
    recommendation_reason = diagnostics.get("recommendation_reason", "The held-out comparison favored this candidate.")
    model_specs = {
        "ridge": {
            "card_id": "selected_model_ridge",
            "title": "Selected Model",
            "role": "Selected model",
            "claim": f"Ridge-style regularization is the selected predictive model for this run. {recommendation_reason}",
            "python_tool": "sklearn.linear_model.RidgeCV",
            "r_tool": "glmnet::cv.glmnet(alpha = 0)",
            "source_ids": ["sklearn_ridge_docs", "sklearn_ridgecv_docs", "r_glmnet_docs", "ridge_hoerl_kennard"],
            "required_diagnostics": ["train_test_split", "cross_validation", "multicollinearity"],
        },
        "lasso": {
            "card_id": "selected_model_lasso",
            "title": "Selected Model",
            "role": "Selected model",
            "claim": f"Lasso-style regularization is the selected predictive model for this run. {recommendation_reason}",
            "python_tool": "sklearn.linear_model.LassoCV",
            "r_tool": "glmnet::cv.glmnet(alpha = 1)",
            "source_ids": ["sklearn_lassocv_docs", "r_glmnet_docs", "lasso_tibshirani"],
            "required_diagnostics": ["train_test_split", "cross_validation", "feature_stability"],
        },
        "ols": {
            "card_id": "selected_model_ols",
            "title": "Selected Model",
            "role": "Selected model",
            "claim": f"OLS is the selected predictive baseline for this run. {recommendation_reason}",
            "python_tool": "statsmodels.api.OLS.fit(cov_type=\"HC3\")" if items.get("breusch_pagan_pvalue", 1.0) < 0.05 else "statsmodels.api.OLS.fit()",
            "r_tool": "stats::lm + sandwich::vcovHC(type = \"HC3\") + lmtest::coeftest",
            "source_ids": ["statsmodels_regression_diagnostics", "statsmodels_robust_covariance_docs", "r_sandwich_docs", "r_lmtest_docs"],
            "required_diagnostics": ["breusch_pagan", "influence", "vif"],
            "limitations": ["Predictive ranking does not make individual OLS coefficients stable or causal."],
        },
        "random_forest": {
            "card_id": "selected_model_random_forest",
            "title": "Selected Model",
            "role": "Selected model",
            "claim": f"Random forests are the selected nonlinear baseline for this run. {recommendation_reason}",
            "python_tool": "sklearn.ensemble.RandomForestRegressor",
            "r_tool": "randomForest::randomForest",
            "source_ids": ["sklearn_random_forest_regressor_docs", "random_forests_breiman", "gbdt_vs_dl_tabular"],
            "required_diagnostics": ["cross_validation", "generalization_gap", "feature_importance_caveats"],
        },
        "hist_gradient_boosting": {
            "card_id": "selected_model_hist_gradient_boosting",
            "title": "Selected Model",
            "role": "Selected model",
            "claim": f"Histogram gradient boosting is the selected nonlinear baseline for this run. {recommendation_reason}",
            "python_tool": "sklearn.ensemble.HistGradientBoostingRegressor",
            "r_tool": "xgboost::xgboost",
            "source_ids": ["sklearn_hist_gradient_boosting_docs", "xgboost_docs", "gbdt_vs_dl_tabular"],
            "required_diagnostics": ["cross_validation", "generalization_gap", "overfitting_checks"],
        },
    }
    cards = [model_specs.get(recommendation, model_specs["ridge"])]
    cards.append(
        {
            "card_id": "uncertainty_split_conformal",
            "title": "Uncertainty Method",
            "role": "Uncertainty method",
            "claim": "Prediction intervals are grounded in split conformal calibration and should be reported as marginal coverage under exchangeability, not conditional guarantees.",
            "python_tool": "mapie.regression.MapieRegressor",
            "r_tool": "conformalInference::conformal.pred",
            "source_ids": ["mapie_docs", "mapie_regression_docs", "angelopoulos_bates_conformal", "r_conformal_inference_docs"],
            "required_diagnostics": ["calibration_split", "coverage", "interval_width"],
        }
    )
    if items.get("breusch_pagan_pvalue", 1.0) < 0.05:
        cards.append(
            {
                "card_id": "guardrail_robust_covariance",
                "title": "Inference Guardrail",
                "role": "Inference safeguard",
                "claim": "Detected heteroscedasticity means coefficient inference should use HC3 or sandwich-style robust covariance rather than classical OLS standard errors.",
                "python_tool": "statsmodels.api.OLS.fit(cov_type=\"HC3\")",
                "r_tool": "sandwich::vcovHC(type = \"HC3\") + lmtest::coeftest",
                "source_ids": ["statsmodels_regression_diagnostics", "statsmodels_robust_covariance_docs", "white_hc_covariance", "r_sandwich_docs"],
                "required_diagnostics": ["breusch_pagan", "robust_covariance"],
            }
        )
    if items.get("max_vif", 0.0) > 10:
        cards.append(
            {
                "card_id": "guardrail_multicollinearity",
                "title": "Interpretation Guardrail",
                "role": "Interpretation safeguard",
                "claim": "Severe multicollinearity means coefficient-level interpretation should be treated cautiously even if a linear model wins on held-out prediction.",
                "python_tool": "sklearn.linear_model.RidgeCV",
                "r_tool": "glmnet::cv.glmnet",
                "source_ids": ["sklearn_ridge_docs", "r_glmnet_docs", "ridge_hoerl_kennard", "elastic_net_zou_hastie"],
                "required_diagnostics": ["vif", "condition_number", "correlation_matrix"],
            }
        )
    return cards


def _snippets_for_source(librarian_claim: LibrarianClaim, source_id: str, fallback_note: str) -> list[str]:
    snippets = [
        _truncate(chunk.text)
        for chunk in librarian_claim.evidence
        if chunk.source_id == source_id and chunk.text
    ]
    if snippets:
        return snippets
    return [_truncate(fallback_note)] if fallback_note else []


def _truncate(text: str, limit: int = 220) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3].rstrip() + "..."


def _unique_preserving_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            unique.append(value)
    return unique