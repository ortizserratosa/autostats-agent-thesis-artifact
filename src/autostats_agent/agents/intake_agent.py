"""Deterministic Intake / Requirements Agent."""

from __future__ import annotations

import re
from pathlib import Path

from autostats_agent.agents.objective_classifier import ObjectiveClassifierAgent
from autostats_agent.orchestration.workflow_spec import WorkflowSpec, workflow_id_for


OBJECTIVE_ALIASES = {
    "calibrated_risk_prediction": "calibrated_classification",
    "uncertainty_quantification": "conformal_prediction",
    "hierarchical_or_multilevel_modeling": "bayesian_modeling",
}

QUESTION_BY_FIELD = {
    "target": "Which column should be used as the prediction target?",
    "time_column": "Which column contains the time, date, or duration information?",
    "event_column": "Which column indicates event occurrence versus censoring?",
    "treatment_column": "Which column is the treatment or intervention?",
    "dataset_path": "The provided dataset path was not found. Which dataset should be used?",
}


class IntakeAgent:
    """Turns a natural-language request and optional config into a WorkflowSpec."""

    def create_spec(
        self,
        *,
        user_request: str,
        dataset_path: str | None = None,
        target: str | None = None,
        time_column: str | None = None,
        event_column: str | None = None,
        treatment_column: str | None = None,
        group_column: str | None = None,
        id_columns: list[str] | None = None,
        leakage_suspect_columns: list[str] | None = None,
        preferred_ecosystem: str | None = None,
        allow_external_llm: bool | None = None,
        allow_source_discovery: bool | None = None,
    ) -> WorkflowSpec:
        text = user_request.strip()
        data_context = {
            "dataset_path": dataset_path or "",
            "target": target or "",
            "time_column": time_column or "",
            "event_column": event_column or "",
            "treatment_column": treatment_column or "",
            "group_column": group_column or "",
        }
        classification = ObjectiveClassifierAgent().classify(text, data_context=data_context)
        objectives = self._normalize_objectives(classification.objective_tags)
        problem_type = self._infer_problem_type(text, objectives)
        target_coverage = self._infer_target_coverage(text)
        ecosystem = (preferred_ecosystem or self._infer_ecosystem(text)).lower()
        external_llm = bool(allow_external_llm) or any(word in text.lower() for word in ["llm", "anthropic", "gemini", "ollama"])
        source_discovery = bool(allow_source_discovery) or any(word in text.lower() for word in ["search web", "discover sources", "find sources"])

        missing = self._missing_information(
            text=text,
            objectives=objectives,
            dataset_path=dataset_path,
            target=target,
            time_column=time_column,
            event_column=event_column,
            treatment_column=treatment_column,
        )
        questions = [QUESTION_BY_FIELD[field] for field in missing if field in QUESTION_BY_FIELD]
        diagnostics = self._required_diagnostics(classification.required_diagnostics, objectives, problem_type)
        outputs = self._required_outputs(objectives)

        return WorkflowSpec(
            workflow_id=workflow_id_for(text, dataset_path, target),
            user_request=text,
            dataset_path=dataset_path,
            target=target,
            objective=objectives,
            problem_type=problem_type,
            time_column=time_column,
            event_column=event_column,
            treatment_column=treatment_column,
            group_column=group_column,
            id_columns=id_columns or [],
            leakage_suspect_columns=leakage_suspect_columns or [],
            preferred_ecosystem=ecosystem if ecosystem in {"python", "r", "python_r", "general"} else "python",
            allow_external_llm=external_llm,
            allow_source_discovery=source_discovery,
            required_diagnostics=diagnostics,
            required_outputs=outputs,
            missing_information=missing,
            clarification_questions=questions,
            workflow_ready=not missing,
            target_coverage=target_coverage,
        )

    def _normalize_objectives(self, tags: list[str]) -> list[str]:
        normalized: list[str] = []
        for tag in tags or ["prediction"]:
            mapped = OBJECTIVE_ALIASES.get(tag, tag)
            if mapped not in normalized:
                normalized.append(mapped)
        if "conformal_prediction" in normalized and "prediction" not in normalized:
            normalized.insert(0, "prediction")
        if not normalized:
            normalized = ["prediction"]
        return normalized

    def _infer_problem_type(self, text: str, objectives: list[str]) -> str:
        lowered = text.lower()
        if "survival_analysis" in objectives:
            return "survival"
        if "causal_inference" in objectives:
            return "causal"
        if any(word in lowered for word in ["classify", "classification", "probability", "risk score", "auc", "log loss"]):
            return "classification"
        if any(word in lowered for word in ["forecast", "time series"]):
            return "time_series"
        if any(word in lowered for word in ["regression", "rmse", "mae", "prediction interval", "predict y", "for y"]):
            return "regression"
        if "conformal_prediction" in objectives:
            return "regression"
        return "regression" if "prediction" in objectives else "unknown"

    def _infer_target_coverage(self, text: str) -> float | None:
        match = re.search(r"\b(0?\.\d+|\d{1,3}(?:\.\d+)?)\s*(?:%|percent)\b", text.lower())
        if not match:
            return None
        value = float(match.group(1))
        if value > 1:
            value = value / 100.0
        if 0 < value < 1:
            return value
        return None

    def _infer_ecosystem(self, text: str) -> str:
        lowered = text.lower()
        if re.search(r"\br\b", lowered) and "python" not in lowered:
            return "r"
        if "both python and r" in lowered or "python/r" in lowered:
            return "python_r"
        return "python"

    def _missing_information(
        self,
        *,
        text: str,
        objectives: list[str],
        dataset_path: str | None,
        target: str | None,
        time_column: str | None,
        event_column: str | None,
        treatment_column: str | None,
    ) -> list[str]:
        missing: list[str] = []
        if dataset_path and not Path(dataset_path).exists():
            missing.append("dataset_path")
        target_required = any(
            objective in objectives
            for objective in ["prediction", "classical_inference", "conformal_prediction", "calibrated_classification"]
        )
        if target_required and not target:
            missing.append("target")
        if "survival_analysis" in objectives:
            if not time_column and not any(word in text.lower() for word in ["duration column", "time column"]):
                missing.append("time_column")
            if not event_column and "event column" not in text.lower():
                missing.append("event_column")
        if "causal_inference" in objectives and not treatment_column:
            missing.append("treatment_column")
        return missing

    def _required_diagnostics(self, classified: list[str], objectives: list[str], problem_type: str) -> list[str]:
        diagnostics = set(classified)
        if problem_type == "regression":
            diagnostics.update(["train_test_split", "baseline_metrics", "residual_diagnostics"])
        if "conformal_prediction" in objectives:
            diagnostics.update(["calibration_split", "target_coverage", "empirical_coverage", "exchangeability_statement"])
        if "calibrated_classification" in objectives:
            diagnostics.update(["brier_score", "calibration_curve", "log_loss"])
        return sorted(diagnostics)

    def _required_outputs(self, objectives: list[str]) -> list[str]:
        outputs = {"workflow_spec", "evidence", "diagnostics", "validator_report", "summary"}
        if "conformal_prediction" in objectives:
            outputs.update({"prediction_intervals", "coverage_metrics"})
        if "calibrated_classification" in objectives:
            outputs.update({"calibration_curve", "probability_metrics"})
        return sorted(outputs)
