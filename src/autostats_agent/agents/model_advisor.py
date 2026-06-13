"""Objective-aware model recommendation agent."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from autostats_agent.agents.recommendation_decision import (
    RecommendationDecisionAgent,
    apply_decision_to_recommendation,
)
from autostats_agent.agents.user_intent import UserIntentAgent
from autostats_agent.config import get_settings
from autostats_agent.contracts import (
    AlternativeConsidered,
    EvidenceChunk,
    ModelRecommendation,
    UserIntentProfile,
    SoftwareWorkflow,
    model_to_dict,
)
from autostats_agent.llm.base import LLMClient
from autostats_agent.evidence.source_registry import SourceRegistry
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


TEXT_GROUNDED_REPRESENTATIONS = {
    "full_text",
    "summary_note",
    "derived_text",
    "local_excerpt",
    "partial_text",
}


class ModelAdvisorAgent:
    """Recommend model families only when the objective and evidence allow it."""

    def __init__(self, model_family_map_path: Path | None = None, registry: SourceRegistry | None = None) -> None:
        settings = get_settings()
        self.model_family_map_path = model_family_map_path or settings.data_dir / "model_knowledge" / "source_to_model_family_map.yaml"
        self.registry = registry or SourceRegistry()
        self.source_to_family_map = self._load_family_map(self.model_family_map_path)

    def recommend(
        self,
        spec: WorkflowSpec | dict[str, Any],
        *,
        diagnostics: dict[str, Any] | None = None,
        evidence: list[EvidenceChunk | dict[str, Any]] | None = None,
        retrieval_backend: dict[str, Any] | None = None,
        user_intent_profile: UserIntentProfile | dict[str, Any] | None = None,
        advisor_client: LLMClient | None = None,
        advisor_provider_requested: str | None = "ollama",
        advisor_model_requested: str | None = None,
        advisor_metadata: dict[str, Any] | None = None,
    ) -> ModelRecommendation:
        spec_dict = spec.to_dict() if hasattr(spec, "to_dict") else dict(spec)
        diagnostics = diagnostics or {}
        retrieval_backend = retrieval_backend or {}
        advisor_metadata = dict(advisor_metadata or {})
        if user_intent_profile is None:
            user_intent_profile, intent_metadata = UserIntentAgent().extract(
                str(spec_dict.get("user_request") or ""),
                client=None,
                advisor_provider_requested=advisor_provider_requested,
                advisor_model_requested=advisor_model_requested,
            )
            advisor_metadata.update(intent_metadata)
        objective = list(spec_dict.get("objective") or [])
        request = str(spec_dict.get("user_request") or "")
        problem_type = spec_dict.get("problem_type") or "unknown"
        ready = bool(spec_dict.get("workflow_ready", False)) and bool(diagnostics.get("workflow_ready", True))

        if "causal_inference" in objective or problem_type == "causal":
            recommendation = self._causal_recommendation(spec_dict, diagnostics, request, ready)
        elif "survival_analysis" in objective or problem_type == "survival":
            recommendation = self._survival_recommendation(spec_dict, diagnostics, ready)
        elif "time_series" in objective or problem_type == "time_series":
            recommendation = self._time_series_recommendation(spec_dict, diagnostics, ready)
        elif "bayesian_modeling" in objective:
            recommendation = self._bayesian_recommendation(spec_dict, diagnostics, ready)
        elif "classical_inference" in objective and "prediction" not in objective:
            recommendation = self._classical_inference_recommendation(spec_dict, diagnostics, ready)
        else:
            recommendation = self._prediction_recommendation(spec_dict, diagnostics, evidence, ready)

        recommendation.retrieval_backend = dict(retrieval_backend)
        recommendation.evidence_status = self._evidence_status(recommendation.evidence_source_ids)
        if problem_type == "regression" or "prediction" in objective:
            decision, decision_metadata = RecommendationDecisionAgent().decide(
                intent_profile=user_intent_profile,
                recommendation=model_to_dict(recommendation),
                diagnostics=diagnostics,
                evidence_payload={
                    "source_ids": _dedupe(_source_ids_from_evidence(evidence)),
                    "top_evidence": [model_to_dict(item) for item in evidence or []],
                    "retrieval_backend": retrieval_backend,
                },
                validator_report={},
                client=advisor_client,
                advisor_provider_requested=advisor_provider_requested,
                advisor_model_requested=advisor_model_requested,
            )
            advisor_metadata.update(decision_metadata)
            adjusted_payload = apply_decision_to_recommendation(
                model_to_dict(recommendation),
                decision,
                evidence_status=self._evidence_status(decision.rag_evidence_used_for_recommendation),
            )
            adjusted_payload["advisor_metadata"] = advisor_metadata
            recommendation = ModelRecommendation(**adjusted_payload)
        else:
            recommendation.user_intent_profile = model_to_dict(user_intent_profile)
            recommendation.advisor_metadata = advisor_metadata
        return recommendation

    def _prediction_recommendation(
        self,
        spec: dict[str, Any],
        diagnostics: dict[str, Any],
        evidence: list[EvidenceChunk | dict[str, Any]] | None,
        ready: bool,
    ) -> ModelRecommendation:
        diag = _flatten_diagnostics(diagnostics)
        objective = list(spec.get("objective") or ["prediction"])
        request_text = str(spec.get("user_request") or "")
        software_preference = _software_preference(request_text)
        source_ids = _dedupe(
            [
                "sklearn_linear_model_user_guide",
                "sklearn_ridge_docs",
                "sklearn_ridgecv_docs",
                "sklearn_elasticnetcv_docs",
                "r_glmnet_docs",
                "sklearn_pipeline_docs",
                "sklearn_cross_validation_docs",
                "sklearn_model_selection",
                "sklearn_ensemble_user_guide",
                "sklearn_hist_gradient_boosting_docs",
                "sklearn_random_forest_regressor_docs",
                "gbdt_vs_dl_tabular",
            ]
        )
        required = [
            "train_test_split",
            "cross_validation",
            "split_aware_preprocessing",
            "leakage_scan",
            "baseline_metrics",
        ]
        forbidden = [
            "Do not interpret predictive performance as causal evidence.",
            "Do not use test data for preprocessing, tuning, or model selection.",
        ]
        limitations = [
            "Regularized linear models stabilize prediction under correlated predictors, but coefficients are not causal effects.",
            "Tree and GBDT candidates should be retained only when validation shows a material gain over simpler baselines.",
        ]
        rationale = [
            "Use a split-aware scikit-learn or tidymodels pipeline before comparing model families.",
            "RidgeCV and ElasticNetCV are conservative MVP defaults for tabular regression because penalty selection is cross-validated.",
        ]

        if diag.get("max_vif", 0.0) > 10:
            rationale.append(
                f"Severe multicollinearity was detected (max VIF={diag.get('max_vif'):.2f}), so unqualified OLS coefficient interpretation is blocked."
            )
            forbidden.append("Do not interpret individual OLS coefficients as stable under severe multicollinearity.")
        if diag.get("breusch_pagan_pvalue", 1.0) < 0.05:
            limitations.append("Heteroscedasticity affects classical inference; prediction metrics remain usable, but standard errors require robust covariance.")
            forbidden.append("Do not make classical OLS p-value claims without robust covariance.")
        if "conformal_prediction" in objective or "uncertainty_quantification" in objective:
            source_ids.extend(["mapie_docs", "mapie_regression_docs", "angelopoulos_bates_conformal", "r_conformal_inference_docs"])
            required.extend(["calibration_split", "target_coverage", "empirical_coverage", "interval_width", "exchangeability_statement"])
            rationale.append("Wrap the selected predictor with split conformal intervals when calibrated predictive uncertainty is requested.")
            limitations.append("Ordinary split conformal prediction supports marginal coverage under exchangeability, not unrestricted conditional coverage.")
            forbidden.append("Do not claim conditional coverage from ordinary split conformal prediction.")

        selected = str(diagnostics.get("recommendation") or "").lower()
        if "hist" in selected or "gradient" in selected:
            rationale.append("The runtime leaderboard favored a gradient boosting candidate, so keep it as a challenger while preserving the regularized baseline.")
        if software_preference == "r":
            rationale.append("Because the request asks for R, the recommended implementation should lead with tidymodels/glmnet and use Python only as a comparison path.")

        return ModelRecommendation(
            recommendation_id=self._recommendation_id(spec, "regularized_linear_models"),
            interpreted_objective=objective,
            problem_type=spec.get("problem_type") or "regression",
            primary_model_family="regularized_linear_models",
            primary_methods=["RidgeCV", "ElasticNetCV"],
            recommendation_strength="high" if ready else "medium",
            rationale=rationale,
            required_diagnostics=_dedupe(required),
            forbidden_claims=_dedupe(forbidden),
            limitations=_dedupe(limitations),
            missing_information=list(spec.get("missing_information") or []),
            clarification_questions=list(spec.get("clarification_questions") or []),
            alternatives_considered=[
                AlternativeConsidered(
                    method_or_family="HistGradientBoostingRegressor",
                    status="secondary_candidate",
                    reason="Useful nonlinear tabular baseline when validation beats regularized linear models.",
                    evidence_source_ids=["sklearn_hist_gradient_boosting_docs", "gbdt_vs_dl_tabular"],
                ),
                AlternativeConsidered(
                    method_or_family="RandomForestRegressor",
                    status="secondary_candidate",
                    reason="Retain as a benchmark, but block unqualified use if overfitting diagnostics are poor.",
                    evidence_source_ids=["sklearn_random_forest_regressor_docs", "sklearn_ensemble_user_guide"],
                ),
                AlternativeConsidered(
                    method_or_family="OLS coefficient interpretation",
                    status="blocked_for_inference" if diag.get("max_vif", 0.0) > 10 else "baseline_only",
                    reason="OLS can be a prediction baseline, but coefficient interpretation requires diagnostic support.",
                    evidence_source_ids=["statsmodels_ols_docs", "statsmodels_regression_diagnostics"],
                ),
            ],
            python_workflow=SoftwareWorkflow(
                ecosystem="python",
                packages=["scikit-learn", "MAPIE" if "conformal_prediction" in objective else "statsmodels"],
                workflow_steps=[
                    "Build a ColumnTransformer for numeric/categorical preprocessing.",
                    "Fit RidgeCV and ElasticNetCV inside a Pipeline with cross-validation.",
                    "Compare against HistGradientBoostingRegressor and RandomForestRegressor on an untouched test split.",
                    "If intervals are requested, calibrate split conformal residual intervals on data disjoint from training.",
                ],
                evidence_source_ids=[
                    "sklearn_pipeline_docs",
                    "sklearn_ridgecv_docs",
                    "sklearn_elasticnetcv_docs",
                    "sklearn_model_selection",
                    "mapie_regression_docs" if "conformal_prediction" in objective else "sklearn_regression_metrics_docs",
                ],
                caveats=[
                    "Keep preprocessing inside the cross-validation pipeline.",
                    "Do not tune or calibrate on the final test set.",
                ],
            ),
            r_workflow=SoftwareWorkflow(
                ecosystem="r",
                packages=["glmnet", "tidymodels", "yardstick", "rsample", "conformalInference" if "conformal_prediction" in objective else "broom"],
                workflow_steps=[
                    "Create split-aware resamples with rsample.",
                    "Use glmnet or tidymodels workflows for ridge/elastic net tuning.",
                    "Report RMSE/R2 and interval coverage where applicable.",
                ],
                evidence_source_ids=["r_glmnet_docs", "tidymodels_docs", "r_conformal_inference_docs" if "conformal_prediction" in objective else "r_sandwich_docs"],
                caveats=["Use robust inference tooling only for inference claims, not as a substitute for predictive validation."],
            ),
            evidence_source_ids=_dedupe(source_ids + _source_ids_from_evidence(evidence)),
            validator_status="pending",
            software_preference=software_preference,
        )

    def _classical_inference_recommendation(
        self,
        spec: dict[str, Any],
        diagnostics: dict[str, Any],
        ready: bool,
    ) -> ModelRecommendation:
        diag = _flatten_diagnostics(diagnostics)
        forbidden = [
            "Do not use classical OLS standard errors under heteroscedasticity.",
            "Do not interpret coefficients as stable under severe multicollinearity.",
            "Do not interpret associations causally without a causal design.",
        ]
        rationale = ["Use statsmodels/R linear-model inference only after residual, leverage, and collinearity diagnostics."]
        if diag.get("breusch_pagan_pvalue", 1.0) < 0.05:
            rationale.append("Breusch-Pagan indicates heteroscedasticity, so HC3/sandwich-style covariance is required for standard errors.")
        if diag.get("max_vif", 0.0) > 10:
            rationale.append("High VIF makes individual coefficient interpretation unstable; treat estimates as descriptive unless the design is revised.")
        return ModelRecommendation(
            recommendation_id=self._recommendation_id(spec, "linear_models_classical_inference"),
            interpreted_objective=list(spec.get("objective") or ["classical_inference"]),
            problem_type=spec.get("problem_type") or "regression",
            primary_model_family="linear_models_classical_inference",
            primary_methods=["statsmodels OLS/GLM with HC3 covariance", "R lm/glm with sandwich/lmtest or fixest"],
            recommendation_strength="medium" if ready else "low",
            rationale=rationale,
            required_diagnostics=["residual_diagnostics", "vif", "heteroscedasticity_test", "influence_diagnostics"],
            forbidden_claims=forbidden,
            limitations=["Robust covariance addresses standard errors, not omitted variables, nonlinearity, or causal identification."],
            missing_information=list(spec.get("missing_information") or []),
            clarification_questions=list(spec.get("clarification_questions") or []),
            alternatives_considered=[
                AlternativeConsidered(
                    method_or_family="Classical non-robust OLS p-values",
                    status="blocked" if diag.get("breusch_pagan_pvalue", 1.0) < 0.05 else "conditional",
                    reason="Allowed only when heteroscedasticity and influence diagnostics do not contradict classical assumptions.",
                    evidence_source_ids=["statsmodels_regression_diagnostics", "statsmodels_robust_covariance_docs"],
                )
            ],
            python_workflow=SoftwareWorkflow(
                ecosystem="python",
                packages=["statsmodels"],
                workflow_steps=[
                    "Fit OLS/GLM after checking outcome type and model specification.",
                    "Run residual, influence, VIF, and heteroscedasticity diagnostics.",
                    "Use cov_type='HC3' when heteroscedasticity is detected.",
                ],
                evidence_source_ids=["statsmodels_ols_docs", "statsmodels_glm_docs", "statsmodels_robust_covariance_docs"],
                caveats=["Do not turn association estimates into causal effects without identification assumptions."],
            ),
            r_workflow=SoftwareWorkflow(
                ecosystem="r",
                packages=["stats", "sandwich", "lmtest", "fixest", "marginaleffects"],
                workflow_steps=[
                    "Fit lm/glm or fixest models according to the data structure.",
                    "Use sandwich/lmtest or fixest robust covariance options for heteroscedasticity.",
                    "Report model diagnostics and sensitivity checks next to estimates.",
                ],
                evidence_source_ids=["r_sandwich_docs", "r_lmtest_docs", "r_fixest_docs"],
                caveats=["Robust standard errors do not repair misspecification or identification failures."],
            ),
            evidence_source_ids=[
                "statsmodels_ols_docs",
                "statsmodels_glm_docs",
                "statsmodels_regression_diagnostics",
                "statsmodels_robust_covariance_docs",
                "r_sandwich_docs",
                "r_lmtest_docs",
                "r_fixest_docs",
            ],
            validator_status="pending",
        )

    def _survival_recommendation(self, spec: dict[str, Any], diagnostics: dict[str, Any], ready: bool) -> ModelRecommendation:
        missing = list(spec.get("missing_information") or [])
        if not spec.get("time_column") and "duration_variable" not in missing:
            missing.append("duration_variable")
        if not spec.get("event_column") and "event_indicator" not in missing:
            missing.append("event_indicator")
        questions = list(spec.get("clarification_questions") or [])
        if "duration_variable" in missing:
            questions.append("Which column contains follow-up time or duration?")
        if "event_indicator" in missing:
            questions.append("Which column indicates whether the event was observed rather than censored?")
        blocked = bool(missing)
        return ModelRecommendation(
            recommendation_id=self._recommendation_id(spec, "survival_analysis"),
            interpreted_objective=list(spec.get("objective") or ["survival_analysis"]),
            problem_type="survival",
            primary_model_family="survival_analysis" if not blocked else "clarification_required_survival",
            primary_methods=[] if blocked else ["Kaplan-Meier", "Cox proportional hazards", "AFT models when justified"],
            recommendation_strength="low" if blocked else ("medium" if ready else "low"),
            rationale=[
                "Survival workflows require explicit duration and event/censoring variables before model selection.",
                "Censored event times must use survival-specific estimators and metrics.",
            ],
            required_diagnostics=["duration_variable", "event_indicator", "censoring_summary", "proportional_hazards_check"],
            forbidden_claims=["Do not treat censored observations as ordinary missing labels or observed event times."],
            limitations=["No executable survival recommendation is made until the duration and event variables are resolved."] if blocked else [],
            missing_information=_dedupe(missing),
            clarification_questions=_dedupe(questions),
            alternatives_considered=[
                AlternativeConsidered(
                    method_or_family="Ordinary regression on event time",
                    status="blocked",
                    reason="Censoring invalidates ordinary regression targets for time-to-event outcomes.",
                    evidence_source_ids=["lifelines_docs", "r_survival_docs"],
                )
            ],
            python_workflow=SoftwareWorkflow(
                ecosystem="python",
                packages=["lifelines", "scikit-survival"],
                workflow_steps=["Create duration/event variables.", "Summarize censoring.", "Fit KM/Cox only after survival variables are explicit."],
                evidence_source_ids=["lifelines_docs", "scikit_survival_docs"],
                caveats=["Check proportional hazards before relying on Cox hazard ratios."],
            ),
            r_workflow=SoftwareWorkflow(
                ecosystem="r",
                packages=["survival", "flexsurv"],
                workflow_steps=["Use Surv(duration, event).", "Fit survfit/coxph or parametric alternatives.", "Report censoring and PH diagnostics."],
                evidence_source_ids=["r_survival_docs", "r_survival_vignettes", "r_flexsurv_docs"],
                caveats=["Do not ignore censoring."],
            ),
            evidence_source_ids=["lifelines_docs", "scikit_survival_docs", "r_survival_docs", "r_survival_vignettes", "r_flexsurv_docs"],
            validator_status="blocked" if blocked else "pending",
        )

    def _causal_recommendation(self, spec: dict[str, Any], diagnostics: dict[str, Any], request: str, ready: bool) -> ModelRecommendation:
        text = request.lower()
        missing = list(spec.get("missing_information") or [])
        if not spec.get("target") and "outcome" not in missing:
            missing.append("outcome")
        if not spec.get("treatment_column") and "treatment" not in missing:
            missing.append("treatment")
        if "confound" not in text and "adjust" not in text and "control" not in text and "confounders" not in missing:
            missing.append("confounders")
        if not any(marker in text for marker in ["estimand", "ate", "att", "treatment effect"]) and "estimand" not in missing:
            missing.append("estimand")
        questions = list(spec.get("clarification_questions") or [])
        if "treatment" in missing:
            questions.append("Which column is the treatment or intervention?")
        if "outcome" in missing:
            questions.append("Which outcome should the treatment effect target?")
        if "confounders" in missing:
            questions.append("Which pre-treatment confounders should identify the causal contrast?")
        if "estimand" in missing:
            questions.append("Is the target estimand ATE, ATT, CATE, or another causal contrast?")
        blocked = bool(missing)
        return ModelRecommendation(
            recommendation_id=self._recommendation_id(spec, "causal_inference"),
            interpreted_objective=list(spec.get("objective") or ["causal_inference"]),
            problem_type="causal",
            primary_model_family="causal_inference" if not blocked else "clarification_required_causal",
            primary_methods=[] if blocked else ["DoWhy identification workflow", "DoubleML/EconML if assumptions and data support it"],
            recommendation_strength="low" if blocked else ("medium" if ready else "low"),
            rationale=[
                "Causal recommendations are blocked until identification, estimand, treatment, outcome, and confounders are explicit.",
                "The predictive workflow can describe associations, not treatment effects.",
            ],
            required_diagnostics=["estimand", "treatment", "outcome", "confounders", "overlap_positivity", "identification_assumptions"],
            forbidden_claims=["Do not claim treatment effects from predictive association alone."],
            limitations=["No executable causal estimator is recommended until the identification inputs are supplied."] if blocked else [],
            missing_information=_dedupe(missing),
            clarification_questions=_dedupe(questions),
            alternatives_considered=[
                AlternativeConsidered(
                    method_or_family="Predictive regression as causal effect estimator",
                    status="blocked",
                    reason="Prediction models do not identify causal effects without design assumptions.",
                    evidence_source_ids=["causal_mixtape_open_text", "dowhy_docs"],
                )
            ],
            python_workflow=SoftwareWorkflow(
                ecosystem="python",
                packages=["DoWhy", "EconML", "DoubleML"],
                workflow_steps=[
                    "Define treatment, outcome, estimand, confounders, and identification assumptions.",
                    "Check overlap/positivity and balance before estimating effects.",
                    "Run refutation or sensitivity checks where available.",
                ],
                evidence_source_ids=["dowhy_docs", "econml_docs", "doubleml_docs"],
                caveats=["Estimator choice follows identification; software does not supply assumptions."],
            ),
            r_workflow=SoftwareWorkflow(
                ecosystem="r",
                packages=["MatchIt", "WeightIt", "cobalt", "grf", "fixest"],
                workflow_steps=[
                    "Define the estimand and adjustment set.",
                    "Use matching/weighting or doubly robust workflows when assumptions fit.",
                    "Report balance, overlap, and sensitivity diagnostics.",
                ],
                evidence_source_ids=["r_matchit_docs", "r_weightit_docs", "r_cobalt_docs", "r_grf_docs", "r_fixest_docs"],
                caveats=["Balance diagnostics support design checks but do not prove unconfoundedness."],
            ),
            evidence_source_ids=[
                "causal_mixtape_open_text",
                "dowhy_docs",
                "econml_docs",
                "doubleml_docs",
                "r_matchit_docs",
                "r_weightit_docs",
                "r_cobalt_docs",
                "r_grf_docs",
                "r_fixest_docs",
            ],
            validator_status="blocked" if blocked else "pending",
        )

    def _time_series_recommendation(self, spec: dict[str, Any], diagnostics: dict[str, Any], ready: bool) -> ModelRecommendation:
        schema_profile = diagnostics.get("schema_profile") or _flatten_diagnostics(diagnostics).get("schema_profile", {})
        candidate_time_columns = [
            column.get("name")
            for column in schema_profile.get("columns", [])
            if column.get("inferred_role") == "time" or "date" in str(column.get("name", "")).lower()
        ]
        missing = list(spec.get("missing_information") or [])
        if not spec.get("time_column") and "time_column" not in missing:
            missing.append("time_column")
        questions = list(spec.get("clarification_questions") or [])
        if missing:
            if candidate_time_columns:
                questions.append(f"Which time column should define temporal order? Candidates: {', '.join(candidate_time_columns)}.")
            else:
                questions.append("Which column defines the time index for temporal validation and forecasting?")
        blocked = bool(missing)
        return ModelRecommendation(
            recommendation_id=self._recommendation_id(spec, "time_series_forecasting"),
            interpreted_objective=list(spec.get("objective") or ["time_series"]),
            problem_type="time_series",
            primary_model_family="time_series_forecasting" if not blocked else "clarification_required_time_series",
            primary_methods=[] if blocked else ["temporal baseline", "ARIMA/state-space", "gradient boosting with lagged features when validated"],
            recommendation_strength="low" if blocked else ("medium" if ready else "low"),
            rationale=["Time-series recommendations require an explicit time index and temporal validation split."],
            required_diagnostics=["time_ordered_split", "leakage_scan", "autocorrelation_diagnostics"],
            forbidden_claims=["Do not use random train/test splits for forecasting claims."],
            limitations=["No time-series model is recommended until the temporal index is confirmed."] if blocked else [],
            missing_information=_dedupe(missing),
            clarification_questions=_dedupe(questions),
            alternatives_considered=[
                AlternativeConsidered(
                    method_or_family="Random split tabular prediction",
                    status="blocked_for_forecasting",
                    reason="Random splits leak future information in forecasting settings.",
                    evidence_source_ids=["fpp3_open_textbook", "r_tsibble_docs"],
                )
            ],
            python_workflow=SoftwareWorkflow(
                ecosystem="python",
                packages=["statsmodels", "sktime", "scikit-learn"],
                workflow_steps=["Confirm the time index.", "Use time-ordered validation.", "Compare naive, ARIMA/state-space, and lag-feature baselines."],
                evidence_source_ids=["statsmodels_statespace_docs", "statsmodels_arima_docs", "sktime_docs"],
                caveats=["Feature engineering must avoid future leakage."],
            ),
            r_workflow=SoftwareWorkflow(
                ecosystem="r",
                packages=["forecast", "fable", "tsibble"],
                workflow_steps=["Create a tsibble/time-indexed object.", "Use temporal resampling.", "Compare ARIMA/ETS and domain baselines."],
                evidence_source_ids=["fpp3_open_textbook", "r_forecast_docs", "r_fable_docs", "r_tsibble_docs"],
                caveats=["Forecast accuracy must use future-held-out periods."],
            ),
            evidence_source_ids=["fpp3_open_textbook", "statsmodels_statespace_docs", "statsmodels_arima_docs", "sktime_docs", "r_forecast_docs", "r_fable_docs", "r_tsibble_docs"],
            validator_status="blocked" if blocked else "pending",
        )

    def _bayesian_recommendation(self, spec: dict[str, Any], diagnostics: dict[str, Any], ready: bool) -> ModelRecommendation:
        return ModelRecommendation(
            recommendation_id=self._recommendation_id(spec, "bayesian_modeling"),
            interpreted_objective=list(spec.get("objective") or ["bayesian_modeling"]),
            problem_type=spec.get("problem_type") or "regression",
            primary_model_family="bayesian_modeling",
            primary_methods=["PyMC/Bambi regression", "brms/rstanarm formula workflows", "Stan for custom models"],
            recommendation_strength="medium" if ready else "low",
            rationale=[
                "Bayesian workflows are appropriate when priors, posterior uncertainty, and posterior predictive checks are part of the deliverable.",
                "The MVP should report convergence diagnostics and posterior predictive checks before interpreting credible intervals.",
            ],
            required_diagnostics=["priors", "posterior_predictive_checks", "rhat_ess", "divergences", "sensitivity_to_priors"],
            forbidden_claims=["Do not treat credible intervals as frequentist coverage guarantees.", "Do not omit prior and convergence diagnostics."],
            limitations=["Bayesian estimates are conditional on model specification and prior choices."],
            missing_information=list(spec.get("missing_information") or []),
            clarification_questions=list(spec.get("clarification_questions") or []),
            alternatives_considered=[
                AlternativeConsidered(
                    method_or_family="Frequentist regularized regression",
                    status="baseline",
                    reason="Useful predictive comparator, but it does not provide posterior distributions.",
                    evidence_source_ids=["sklearn_ridgecv_docs", "r_glmnet_docs"],
                )
            ],
            python_workflow=SoftwareWorkflow(
                ecosystem="python",
                packages=["PyMC", "ArviZ", "Bambi"],
                workflow_steps=[
                    "Specify priors and likelihood.",
                    "Sample posterior draws and check R-hat/ESS/divergences.",
                    "Run posterior predictive checks and summarize uncertainty.",
                ],
                evidence_source_ids=["pymc_docs", "arviz_docs", "bambi_docs"],
                caveats=["Weak diagnostics block substantive interpretation."],
            ),
            r_workflow=SoftwareWorkflow(
                ecosystem="r",
                packages=["brms", "rstanarm", "Stan"],
                workflow_steps=["Specify model formula and priors.", "Run MCMC diagnostics.", "Report posterior predictive checks."],
                evidence_source_ids=["brms_docs", "rstanarm_docs", "stan_user_guide"],
                caveats=["Formula convenience does not remove prior/model checking requirements."],
            ),
            evidence_source_ids=["pymc_docs", "arviz_docs", "bambi_docs", "brms_docs", "rstanarm_docs", "stan_user_guide"],
            validator_status="pending",
        )

    def _evidence_status(self, source_ids: list[str]) -> str:
        if not source_ids:
            return "insufficient"
        statuses: list[str] = []
        for source_id in source_ids:
            profile = self.registry.provenance_profile(source_id)
            if not profile:
                statuses.append("missing")
                continue
            representation = str(profile.get("text_representation", "metadata_only"))
            if representation in TEXT_GROUNDED_REPRESENTATIONS and bool(profile.get("retrieval_ready", False)):
                statuses.append("text")
            elif representation == "metadata_only":
                statuses.append("metadata")
            else:
                statuses.append("metadata")
        if statuses and all(status == "text" for status in statuses):
            return "text_grounded"
        if any(status == "text" for status in statuses):
            return "mixed"
        if any(status == "metadata" for status in statuses):
            return "metadata_only"
        return "insufficient"

    def _recommendation_id(self, spec: dict[str, Any], family: str) -> str:
        raw = "|".join([str(spec.get("workflow_id", "")), str(spec.get("user_request", "")), family])
        return f"mr_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"

    def _load_family_map(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
            return loaded if isinstance(loaded, dict) else {}
        except Exception:
            return {}


def _flatten_diagnostics(diagnostics: dict[str, Any]) -> dict[str, Any]:
    flattened = dict(diagnostics.get("diagnostics") or {})
    for key, value in diagnostics.items():
        if key not in flattened:
            flattened[key] = value
    return flattened


def _software_preference(request: str) -> str:
    text = f" {request.lower()} "
    r_markers = [" in r ", " using r ", " rstudio", " tidymodels", " glmnet", " r workflow", " prefer r", " prefers r"]
    python_markers = [" python", " scikit", " sklearn", " statsmodels", " prefer python", " prefers python"]
    if any(marker in text for marker in r_markers):
        return "r"
    if any(marker in text for marker in python_markers):
        return "python"
    return "balanced"


def _source_ids_from_evidence(evidence: list[EvidenceChunk | dict[str, Any]] | None) -> list[str]:
    source_ids: list[str] = []
    for chunk in evidence or []:
        chunk_dict = model_to_dict(chunk) if hasattr(chunk, "model_dump") or hasattr(chunk, "dict") else dict(chunk)
        source_id = chunk_dict.get("source_id")
        if source_id:
            source_ids.append(str(source_id))
    return source_ids


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result
