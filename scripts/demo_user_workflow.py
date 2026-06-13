#!/usr/bin/env python
"""Run a user-request-driven workflow from Intake through validation."""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.agents.intake_agent import IntakeAgent
from autostats_agent.agents.librarian import LibrarianAgent
from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.agents.user_intent import DEFAULT_ADVISOR_MODEL, UserIntentAgent
from autostats_agent.agents.scientific_writer import ScientificWriterAgent
from autostats_agent.agents.validator import ValidatorAgent
from autostats_agent.config import Settings, get_settings
from autostats_agent.contracts import EvidenceChunk, LibrarianClaim, model_to_dict
from autostats_agent.evidence.cards import build_evidence_cards
from autostats_agent.llm.anthropic_client import AnthropicClient
from autostats_agent.llm.base import LLMConfigurationError
from autostats_agent.llm.gemini_client import GeminiClient
from autostats_agent.llm.ollama_client import DEFAULT_OLLAMA_TIMEOUT_SECONDS, OllamaClient
from autostats_agent.orchestration.graph import run_synthetic_workflow
from autostats_agent.orchestration.generalized_workflow import run_generalized_regression_workflow
from autostats_agent.orchestration.recommendation_report import write_recommendation_reports
from autostats_agent.rag.backend import retrieve_evidence
from scripts.demo_conformal_prediction import run_demo as run_conformal_demo


DEFAULTS = Settings()
DEFAULT_LLM_PROVIDER = DEFAULTS.default_llm_provider
DEFAULT_RETRIEVAL_BACKEND = DEFAULTS.default_retrieval_backend
DEFAULT_TARGET_COVERAGE = DEFAULTS.default_target_coverage
DEFAULT_WRITER_MODEL = "gemma3:12b"
DEFAULT_WORKFLOW_OLLAMA_TIMEOUT_SECONDS = DEFAULT_OLLAMA_TIMEOUT_SECONDS


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--dataset")
    parser.add_argument("--target")
    parser.add_argument("--time-column")
    parser.add_argument("--event-column")
    parser.add_argument("--treatment-column")
    parser.add_argument("--llm-provider", choices=["deterministic", "ollama", "anthropic", "gemini"], default=DEFAULT_LLM_PROVIDER)
    parser.add_argument("--retrieval-backend", choices=["auto", "chroma", "jsonl"], default=DEFAULT_RETRIEVAL_BACKEND)
    parser.add_argument("--advisor-model", default=DEFAULT_ADVISOR_MODEL)
    parser.add_argument("--writer-model", default=DEFAULT_WRITER_MODEL)
    parser.add_argument("--target-coverage", type=float, default=None)
    parser.add_argument("--provider-timeout-seconds", type=float, default=None)
    parser.add_argument("--reports-dir")
    args = parser.parse_args()

    try:
        from rich.console import Console

        console = Console()
        with console.status("[bold cyan]Running AutoStats-Agent workflow...[/bold cyan]", spinner="dots"):
            result = run_user_workflow(
                request=args.request,
                dataset_path=args.dataset,
                target=args.target,
                time_column=args.time_column,
                event_column=args.event_column,
                treatment_column=args.treatment_column,
                llm_provider=args.llm_provider,
                retrieval_backend=args.retrieval_backend,
                advisor_model=args.advisor_model,
                writer_model=args.writer_model,
                target_coverage=args.target_coverage,
                provider_timeout_seconds=args.provider_timeout_seconds,
                reports_dir=args.reports_dir,
            )
        render_workflow_console(result, console=console)
        for name, path in result["paths"].items():
            console.print(f"[bold]{name}[/bold]: {path}")
        if not result["workflow_ready"]:
            console.print("[yellow]Workflow is incomplete; clarification questions were written and execution stopped.[/yellow]")
    except Exception:
        result = run_user_workflow(
            request=args.request,
            dataset_path=args.dataset,
            target=args.target,
            time_column=args.time_column,
            event_column=args.event_column,
            treatment_column=args.treatment_column,
            llm_provider=args.llm_provider,
            retrieval_backend=args.retrieval_backend,
            advisor_model=args.advisor_model,
            writer_model=args.writer_model,
            target_coverage=args.target_coverage,
            provider_timeout_seconds=args.provider_timeout_seconds,
            reports_dir=args.reports_dir,
        )
        for name, path in result["paths"].items():
            print(f"{name}: {path}")
        if not result["workflow_ready"]:
            print("Workflow is incomplete; clarification questions were written and execution stopped.")
    return 0


def run_user_workflow(
    *,
    request: str,
    dataset_path: str | None = None,
    target: str | None = None,
    time_column: str | None = None,
    event_column: str | None = None,
    treatment_column: str | None = None,
    llm_provider: str = DEFAULT_LLM_PROVIDER,
    retrieval_backend: str = DEFAULT_RETRIEVAL_BACKEND,
    advisor_provider: str | None = None,
    advisor_model: str | None = DEFAULT_ADVISOR_MODEL,
    writer_model: str | None = DEFAULT_WRITER_MODEL,
    target_coverage: float | None = None,
    provider_timeout_seconds: float | None = None,
    reports_dir: str | Path | None = None,
) -> dict:
    settings = get_settings()
    output_dir = Path(reports_dir).expanduser() if reports_dir is not None else settings.reports_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = _normalize_optional_text(dataset_path)
    target = _normalize_optional_text(target)
    time_column = _normalize_optional_text(time_column)
    event_column = _normalize_optional_text(event_column)
    treatment_column = _normalize_optional_text(treatment_column)
    llm_provider = _normalize_optional_text(llm_provider) or settings.default_llm_provider
    retrieval_backend = _normalize_optional_text(retrieval_backend) or settings.default_retrieval_backend
    advisor_provider = _normalize_optional_text(advisor_provider) or ("deterministic" if llm_provider == "deterministic" else "ollama")
    advisor_model = _normalize_optional_text(advisor_model) or DEFAULT_ADVISOR_MODEL
    writer_model = _normalize_optional_text(writer_model) or DEFAULT_WRITER_MODEL
    spec = IntakeAgent().create_spec(
        user_request=request,
        dataset_path=dataset_path,
        target=target,
        time_column=time_column,
        event_column=event_column,
        treatment_column=treatment_column,
    )
    if target_coverage is not None:
        spec.target_coverage = target_coverage
    elif spec.target_coverage is None:
        spec.target_coverage = settings.default_target_coverage

    paths = {
        "workflow_spec": output_dir / "user_workflow_spec.json",
        "user_intent_profile": output_dir / "user_intent_profile.json",
        "clarification_questions": output_dir / "user_workflow_clarification_questions.json",
        "evidence": output_dir / "user_workflow_evidence.json",
        "diagnostics": output_dir / "user_workflow_diagnostics.json",
        "recommendation_decision": output_dir / "recommendation_decision.json",
        "validator_report": output_dir / "user_workflow_validator_report.json",
        "summary": output_dir / "user_workflow_summary.md",
        "model_recommendation_report_json": output_dir / "model_recommendation_report.json",
        "model_recommendation_report_md": output_dir / "model_recommendation_report.md",
        "final_natural_language_answer": output_dir / "final_natural_language_answer.md",
        "final_natural_language_answer_metadata": output_dir / "final_natural_language_answer_metadata.json",
    }
    advisor_client = _llm_client_for(
        advisor_provider,
        model=advisor_model,
        timeout_seconds=_effective_provider_timeout_seconds(advisor_provider, provider_timeout_seconds),
    )
    user_intent_profile, intent_metadata = UserIntentAgent().extract(
        request,
        client=advisor_client,
        advisor_provider_requested=advisor_provider,
        advisor_model_requested=advisor_model,
    )
    _write_json(paths["user_intent_profile"], model_to_dict(user_intent_profile))
    retrieval_result = retrieve_evidence(_evidence_query(spec.to_dict(), user_intent_profile=user_intent_profile), backend=retrieval_backend, top_k=10)
    evidence_payload = _evidence_payload_from_retrieval(retrieval_result.chunks, retrieval_result.metadata)
    diagnostics = {
        "workflow_path": "intake_clarification_gate",
        "dataset_path": spec.dataset_path,
        "target": spec.target,
        "workflow_ready": False,
        "retrieval_backend": retrieval_result.metadata,
    }
    validator_report = _workflow_not_run_validator_report()
    spec.write_json(paths["workflow_spec"])
    _write_clarification_payload(paths["clarification_questions"], spec)
    if not spec.workflow_ready:
        recommendation = ModelAdvisorAgent().recommend(
            spec,
            diagnostics=diagnostics,
            evidence=retrieval_result.chunks,
            retrieval_backend=retrieval_result.metadata,
            user_intent_profile=user_intent_profile,
            advisor_client=advisor_client,
            advisor_provider_requested=advisor_provider,
            advisor_model_requested=advisor_model,
            advisor_metadata=intent_metadata,
        )
        validator_report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics=diagnostics)
        recommendation.validator_status = validator_report["validator_status"]
        return _write_final_outputs(
            paths=paths,
            spec=spec.to_dict(),
            evidence_payload=evidence_payload,
            diagnostics=diagnostics,
            validator_report=validator_report,
            recommendation=recommendation,
            retrieval_metadata=retrieval_result.metadata,
            llm_provider=llm_provider,
            writer_model=writer_model,
            provider_timeout_seconds=provider_timeout_seconds,
        ) | {
            "workflow_ready": False,
        }

    librarian_claim = LibrarianAgent().investigate(_evidence_query(spec.to_dict(), user_intent_profile=user_intent_profile), top_k=10)
    _merge_retrieval_and_librarian_evidence(evidence_payload, librarian_claim)

    if spec.dataset_path:
        workflow_result = run_generalized_regression_workflow(
            dataset_path=spec.dataset_path,
            target=spec.target,
            problem_type=spec.problem_type,
            objectives=spec.objective,
            target_coverage=spec.target_coverage or 0.9,
            random_seed=settings.random_seed,
            timeout_seconds=180,
            librarian_claim=librarian_claim,
        )
        if not workflow_result["workflow_ready"]:
            _apply_runtime_clarifications(spec, workflow_result.get("clarifications", []))
            spec.write_json(paths["workflow_spec"])
            _write_clarification_payload(paths["clarification_questions"], spec)
            diagnostics = {
                "workflow_path": "generalized_regression_dataset",
                "dataset_path": spec.dataset_path,
                "target": spec.target,
                "workflow_ready": False,
                "schema_profile": workflow_result.get("schema_profile", {}),
                "retrieval_backend": retrieval_result.metadata,
            }
            validator_report = _workflow_not_run_validator_report()
        else:
            diagnostics = {
                "workflow_path": "generalized_regression_dataset",
                "dataset_path": spec.dataset_path,
                "target": spec.target,
                **workflow_result["metrics"],
                "workflow_ready": True,
                "retrieval_backend": retrieval_result.metadata,
            }
            validator_report = workflow_result["validator_report"]
    elif "conformal_prediction" in spec.objective:
        workflow_result = run_conformal_demo(target_coverage=spec.target_coverage or 0.9)
        diagnostics = {
            "workflow_path": "split_conformal_synthetic_demo",
            "dataset_path": spec.dataset_path or "synthetic_generated",
            "target": spec.target,
            "conformal_metrics": workflow_result["metrics"],
            "workflow_ready": True,
            "retrieval_backend": retrieval_result.metadata,
        }
        validator_report = workflow_result["validator_report"]
    else:
        workflow_result = run_synthetic_workflow()
        diagnostics = {
            "workflow_path": "synthetic_regression_demo",
            "dataset_path": spec.dataset_path or "synthetic_generated",
            "target": spec.target,
            "diagnostics": workflow_result["metrics"]["diagnostics"],
            "models": workflow_result["metrics"]["models"],
            "recommendation": workflow_result["metrics"]["recommendation"],
            "workflow_ready": True,
            "retrieval_backend": retrieval_result.metadata,
        }
        validator_report = workflow_result["validator_report"]

    if diagnostics.get("workflow_ready", True):
        retrieval_result = retrieve_evidence(
            _evidence_query(spec.to_dict(), user_intent_profile=user_intent_profile, diagnostics=diagnostics),
            backend=retrieval_backend,
            top_k=10,
        )
        evidence_payload = _evidence_payload_from_retrieval(retrieval_result.chunks, retrieval_result.metadata)
        _merge_retrieval_and_librarian_evidence(evidence_payload, librarian_claim)
        diagnostics["retrieval_backend"] = retrieval_result.metadata

    if diagnostics.get("workflow_ready", True):
        evidence_payload["evidence_cards"] = [
            model_to_dict(card)
            for card in build_evidence_cards(
                diagnostics=diagnostics,
                validator_report=validator_report,
                librarian_claim=librarian_claim,
            )
        ]

    recommendation = ModelAdvisorAgent().recommend(
        spec,
        diagnostics=diagnostics,
        evidence=[EvidenceChunk(**chunk) for chunk in evidence_payload.get("top_evidence", [])],
        retrieval_backend=retrieval_result.metadata,
        user_intent_profile=user_intent_profile,
        advisor_client=advisor_client,
        advisor_provider_requested=advisor_provider,
        advisor_model_requested=advisor_model,
        advisor_metadata=intent_metadata,
    )
    model_validator_report = ValidatorAgent().validate_model_recommendation(recommendation, diagnostics=diagnostics)
    recommendation.validator_status = model_validator_report["validator_status"]
    validator_report = _combine_validator_reports(validator_report, model_validator_report)
    return _write_final_outputs(
        paths=paths,
        spec=spec.to_dict(),
        evidence_payload=evidence_payload,
        diagnostics=diagnostics,
        validator_report=validator_report,
        recommendation=recommendation,
        retrieval_metadata=retrieval_result.metadata,
        llm_provider=llm_provider,
        writer_model=writer_model,
        provider_timeout_seconds=provider_timeout_seconds,
    ) | {"workflow_ready": bool(diagnostics.get("workflow_ready", True))}


def _evidence_payload_from_retrieval(chunks: list[EvidenceChunk], retrieval_metadata: dict) -> dict:
    return {
        "claim": "Evidence retrieved for the user request.",
        "source_ids": _dedupe([chunk.source_id for chunk in chunks]),
        "rules": [],
        "top_evidence": [model_to_dict(chunk) for chunk in chunks],
        "evidence_cards": [],
        "retrieval_backend": retrieval_metadata,
    }


def _merge_retrieval_and_librarian_evidence(evidence_payload: dict, librarian_claim: LibrarianClaim) -> None:
    retrieved_chunks = [EvidenceChunk(**chunk) for chunk in evidence_payload.get("top_evidence", [])]
    librarian_chunks = list(librarian_claim.evidence)
    chunks = librarian_chunks or retrieved_chunks
    evidence_payload.update(
        {
            "claim": librarian_claim.claim,
            "source_ids": _dedupe(list(librarian_claim.source_ids) + [chunk.source_id for chunk in retrieved_chunks]),
            "rules": [model_to_dict(rule) for rule in librarian_claim.rules],
            "top_evidence": [model_to_dict(chunk) for chunk in chunks],
        }
    )


def _write_final_outputs(
    *,
    paths: dict[str, Path],
    spec: dict,
    evidence_payload: dict,
    diagnostics: dict,
    validator_report: dict,
    recommendation,
    retrieval_metadata: dict,
    llm_provider: str,
    writer_model: str | None,
    provider_timeout_seconds: float | None,
) -> dict:
    recommendation_payload = model_to_dict(recommendation)
    recommendation_decision = recommendation_payload.get("recommendation_decision", {})
    user_intent_profile = recommendation_payload.get("user_intent_profile", {})
    advisor_metadata = recommendation_payload.get("advisor_metadata", {})
    if user_intent_profile:
        _write_json(paths["user_intent_profile"], user_intent_profile)
    if recommendation_decision:
        _write_json(paths["recommendation_decision"], recommendation_decision)
    _write_json(paths["evidence"], evidence_payload)
    _write_json(paths["diagnostics"], diagnostics)
    _write_json(paths["validator_report"], validator_report)
    report_paths = write_recommendation_reports(
        recommendation,
        spec=spec,
        diagnostics=diagnostics,
        validator_report=validator_report,
        evidence_payload=evidence_payload,
        retrieval_metadata=retrieval_metadata,
        reports_dir=paths["summary"].parent,
    )
    paths["model_recommendation_report_json"] = report_paths["json"]
    paths["model_recommendation_report_md"] = report_paths["markdown"]
    final_answer, final_metadata = ScientificWriterAgent().draft_recommendation_answer(
        recommendation=recommendation,
        diagnostics=diagnostics,
        evidence_payload=evidence_payload,
        validator_report=validator_report,
        generation_mode=llm_provider,
        client=_llm_client_for(
            llm_provider,
            model=writer_model,
            timeout_seconds=_effective_provider_timeout_seconds(llm_provider, provider_timeout_seconds),
        ),
    )
    _attach_architecture_metadata(
        final_metadata,
        recommendation_payload=recommendation_payload,
        llm_provider=llm_provider,
        writer_model=writer_model,
        advisor_metadata=advisor_metadata,
    )
    paths["final_natural_language_answer"].write_text(final_answer, encoding="utf-8")
    _write_json(paths["final_natural_language_answer_metadata"], final_metadata)
    paths["summary"].write_text(
        _render_summary(spec, evidence_payload, diagnostics, validator_report),
        encoding="utf-8",
    )
    return {
        "paths": {key: str(path) for key, path in paths.items()},
        "workflow_spec": spec,
        "evidence": evidence_payload,
        "diagnostics": diagnostics,
        "validator_report": validator_report,
        "model_recommendation": recommendation_payload,
        "user_intent_profile": user_intent_profile,
        "recommendation_decision": recommendation_decision,
        "final_answer_metadata": final_metadata,
    }


def _llm_client_for(provider: str, *, model: str | None = None, timeout_seconds: float | None = None):
    if provider == "deterministic":
        return None
    try:
        if provider == "ollama":
            effective_timeout_seconds = timeout_seconds if timeout_seconds is not None else DEFAULT_WORKFLOW_OLLAMA_TIMEOUT_SECONDS
            return OllamaClient(model=model, timeout_seconds=int(effective_timeout_seconds))
        if provider == "anthropic":
            provider_model = None if model == DEFAULT_WRITER_MODEL else model
            return AnthropicClient(model=provider_model, timeout_seconds=timeout_seconds) if timeout_seconds is not None else AnthropicClient(model=provider_model)
        if provider == "gemini":
            provider_model = None if model == DEFAULT_WRITER_MODEL else model
            return GeminiClient(model=provider_model, timeout_seconds=int(timeout_seconds)) if timeout_seconds is not None else GeminiClient(model=provider_model)
    except LLMConfigurationError:
        return None
    return None


def _effective_provider_timeout_seconds(provider: str, timeout_seconds: float | None) -> float | None:
    if timeout_seconds is not None:
        return timeout_seconds
    if provider == "ollama":
        return float(DEFAULT_WORKFLOW_OLLAMA_TIMEOUT_SECONDS)
    return None


def _attach_architecture_metadata(
    metadata: dict,
    *,
    recommendation_payload: dict,
    llm_provider: str,
    writer_model: str | None,
    advisor_metadata: dict,
) -> None:
    decision = recommendation_payload.get("recommendation_decision") or {}
    intent = recommendation_payload.get("user_intent_profile") or {}
    metadata["advisor_provider_requested"] = (
        advisor_metadata.get("advisor_provider_requested")
        or decision.get("advisor_provider_requested")
        or intent.get("advisor_provider_requested")
    )
    metadata["advisor_model_requested"] = (
        advisor_metadata.get("advisor_model_requested")
        or decision.get("advisor_model_requested")
        or intent.get("advisor_model_requested")
    )
    metadata["advisor_provider_used"] = (
        advisor_metadata.get("advisor_provider_used")
        or decision.get("advisor_provider_used")
        or intent.get("advisor_provider_used")
    )
    metadata["advisor_model_used"] = (
        advisor_metadata.get("advisor_model_used")
        or decision.get("advisor_model_used")
        or intent.get("advisor_model_used")
    )
    metadata["intent_extraction_method"] = advisor_metadata.get("intent_extraction_method") or intent.get("extraction_method")
    metadata["recommendation_decision_method"] = advisor_metadata.get("recommendation_decision_method") or decision.get("decision_method")
    metadata["advisor_metadata"] = advisor_metadata
    metadata["writer_provider_requested"] = llm_provider
    if llm_provider != "ollama" and writer_model == DEFAULT_WRITER_MODEL and metadata.get("requested_model"):
        metadata["writer_model_requested"] = metadata.get("requested_model")
    else:
        metadata["writer_model_requested"] = writer_model or metadata.get("requested_model")
    metadata["writer_provider_used"] = metadata.get("provider")
    metadata["writer_model_used"] = metadata.get("used_model")
    metadata["recommendation_decision_present"] = bool(decision)
    metadata["user_intent_profile_present"] = bool(intent)


def _combine_validator_reports(runtime_report: dict | None, model_report: dict) -> dict:
    runtime_report = runtime_report or {}
    runtime_approved = bool(runtime_report.get("approved", True))
    model_approved = bool(model_report.get("approved", False))
    blocking = list(runtime_report.get("blocking_issues", [])) + list(model_report.get("blocking_issues", []))
    blocked = list(runtime_report.get("blocked_recommendations", [])) + list(model_report.get("blocked_recommendations", []))
    warnings = list(runtime_report.get("non_blocking_warnings", [])) + list(model_report.get("non_blocking_warnings", []))
    approved = runtime_approved and model_approved
    return {
        "approved": approved,
        "final_recommendation": model_report.get("final_recommendation") if approved else None,
        "validator_status": "approved" if approved else "blocked",
        "blocking_issues": blocking,
        "blocked_recommendations": blocked,
        "non_blocking_warnings": _dedupe(warnings),
        "rag_support_check": "passed" if model_report.get("rag_support_check") == "passed" else "failed",
        "runtime_validator_report": runtime_report,
        "model_advisor_validator_report": model_report,
    }


def _evidence_query(
    spec: dict,
    *,
    user_intent_profile=None,
    diagnostics: dict | None = None,
) -> str:
    intent = model_to_dict(user_intent_profile) if user_intent_profile is not None else {}
    parts = [
        spec["user_request"],
        intent.get("task_goal", ""),
        intent.get("free_text_intent_summary", ""),
        " ".join(spec.get("objective", [])),
        " ".join(spec.get("required_diagnostics", [])),
        spec.get("problem_type") or "",
        _priority_query_terms(intent),
        " ".join(intent.get("requested_outputs", [])),
        " ".join(intent.get("constraints_preferences", [])),
        " ".join(intent.get("negative_preferences", [])),
        " ".join(intent.get("evidence_needed", [])),
    ]
    if diagnostics:
        flattened = _flatten_diagnostics(diagnostics)
        selected = diagnostics.get("recommendation")
        parts.extend(
            [
                str(selected or ""),
                " ".join(_model_retrieval_terms(diagnostics)),
                " ".join(_diagnostic_retrieval_terms(flattened)),
            ]
        )
    return " ".join(part for part in parts if part)


def _priority_query_terms(intent: dict) -> str:
    terms: list[str] = []
    if intent.get("performance_priority") == "high":
        terms.extend(["predictive accuracy", "held-out RMSE", "nonlinear tabular regression"])
    if intent.get("interpretability_priority") == "high":
        terms.extend(["ridge regression", "elastic net", "coefficient interpretation", "regularized linear models"])
    if intent.get("uncertainty_priority") == "high":
        terms.extend(["split conformal prediction", "prediction intervals", "marginal coverage"])
    if intent.get("software_preference") == "r":
        terms.extend(["tidymodels", "glmnet", "R regression workflow"])
    elif intent.get("software_preference") == "python":
        terms.extend(["scikit-learn", "Python regression pipeline", "MAPIE"])
    if intent.get("robustness_priority") == "high" or intent.get("risk_tolerance") == "low":
        terms.extend(["robust workflow", "avoid overclaiming", "validation caveats"])
    return " ".join(terms)


def _model_retrieval_terms(diagnostics: dict) -> list[str]:
    models = diagnostics.get("models") or {}
    selected = str(diagnostics.get("recommendation") or "")
    terms: list[str] = []
    if selected == "hist_gradient_boosting":
        terms.extend(["hist gradient boosting regression", "gradient boosting tabular data"])
    if selected == "random_forest":
        terms.extend(["random forest regression", "tree ensemble tabular data"])
    if any(model in models for model in ["ridge", "lasso"]):
        terms.extend(["ridge regression", "elastic net", "glmnet"])
    if any(model in models for model in ["hist_gradient_boosting", "random_forest"]):
        terms.extend(["nonlinear benchmark", "tree based regression"])
    return terms


def _diagnostic_retrieval_terms(diagnostics: dict) -> list[str]:
    terms: list[str] = []
    if diagnostics.get("max_vif", 0.0) > 10 or diagnostics.get("condition_number", 0.0) > 30:
        terms.extend(["multicollinearity", "VIF", "regularization"])
    if diagnostics.get("breusch_pagan_pvalue", 1.0) < 0.05:
        terms.extend(["heteroscedasticity", "robust covariance"])
    if diagnostics.get("high_missingness_columns"):
        terms.extend(["missing data preprocessing", "missingness caveats"])
    if diagnostics.get("high_cardinality_categorical_columns"):
        terms.extend(["high cardinality categorical encoding"])
    if diagnostics.get("calibration_size"):
        terms.extend(["conformal calibration split", "empirical coverage", "interval width"])
    return terms


def _flatten_diagnostics(diagnostics: dict) -> dict:
    flattened = dict(diagnostics.get("diagnostics") or {})
    for key, value in diagnostics.items():
        flattened.setdefault(key, value)
    return flattened


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _render_summary(spec: dict, evidence: dict, diagnostics: dict, validator_report: dict) -> str:
    evidence_cards = evidence.get("evidence_cards", [])
    lines = [
        "# AutoStats-Agent User Workflow Summary",
        "",
        "## 1. Methodological Recommendation",
        "",
        _render_methodological_recommendation(spec, diagnostics, validator_report),
        "",
        *_render_evidence_cards(evidence_cards),
        "",
        "## 2. Binary Software Mapping: Python vs R",
        "",
        _render_binary_mapping(evidence_cards, diagnostics),
        "",
        "## 3. Limitations & Forbidden Claims",
        "",
        *_render_limitations(spec, evidence, diagnostics, validator_report),
        "",
    ]
    return "\n".join(lines)


def render_workflow_console(result: dict, *, console=None) -> None:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    console = console or Console()
    spec = result.get("workflow_spec", {})
    diagnostics = result.get("diagnostics", {})
    validator_report = result.get("validator_report", {})

    console.print(
        Panel.fit(
            f"[bold cyan]AutoStats-Agent Workflow[/bold cyan]\nWorkflow ID: {spec.get('workflow_id', 'unknown')}",
            border_style="cyan",
        )
    )

    schema_profile = diagnostics.get("schema_profile", {})
    if schema_profile.get("columns"):
        schema_table = Table(title="Dataset Schema", show_lines=False)
        schema_table.add_column("Column", style="bold")
        schema_table.add_column("Type")
        schema_table.add_column("Role")
        schema_table.add_column("Missing")
        for column in schema_profile["columns"]:
            role = column.get("inferred_role", "unknown")
            style = _dtype_style(role)
            schema_table.add_row(
                column["name"],
                Text(column.get("dtype", "unknown"), style=style),
                Text(role, style=style),
                f"{column.get('missing_fraction', 0.0):.1%}",
            )
        console.print(schema_table)

    leaderboard = diagnostics.get("leaderboard", [])
    if leaderboard:
        model_table = Table(title="Model Leaderboard", show_lines=False)
        model_table.add_column("Model", style="bold")
        model_table.add_column("RMSE", justify="right")
        model_table.add_column("R2", justify="right")
        model_table.add_column("Latency (s)", justify="right")
        model_table.add_column("Coverage", justify="right")
        model_table.add_column("Avg Width", justify="right")
        model_table.add_column("Selected", justify="center")
        for row in leaderboard:
            model_table.add_row(
                row["model"],
                f"{row['rmse']:.3f}",
                f"{row['r2']:.3f}",
                f"{row['latency_seconds']:.3f}",
                f"{row['empirical_coverage']:.3f}",
                f"{row['average_interval_width']:.3f}",
                "yes" if row["selected"] else "",
            )
        console.print(model_table)

    clarifications = spec.get("clarification_items", [])
    if clarifications:
        clarification_table = Table(title="Clarification Gate", show_lines=False)
        clarification_table.add_column("Field", style="bold yellow")
        clarification_table.add_column("Reason")
        clarification_table.add_column("Question")
        for item in clarifications:
            clarification_table.add_row(item.get("field", "unknown"), item.get("reason", ""), item.get("question", ""))
        console.print(clarification_table)

    warnings = list(validator_report.get("non_blocking_warnings", []))
    blocking_issues = list(validator_report.get("blocking_issues", []))
    if warnings or blocking_issues:
        lines = []
        lines.extend(f"Blocking: {issue.get('issue', 'issue')}" for issue in blocking_issues)
        lines.extend(f"Warning: {warning}" for warning in warnings)
        console.print(Panel("\n".join(lines), title="Validation Gates", border_style="yellow"))


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_clarification_payload(path: Path, spec) -> None:
    _write_json(
        path,
        {
            "workflow_id": spec.workflow_id,
            "workflow_ready": spec.workflow_ready,
            "missing_information": spec.missing_information,
            "clarification_questions": spec.clarification_questions,
            "clarification_items": getattr(spec, "clarification_items", []),
        },
    )


def _apply_runtime_clarifications(spec, clarification_items: list[dict]) -> None:
    spec.workflow_ready = False
    spec.clarification_items = clarification_items
    for item in clarification_items:
        field = item.get("field")
        question = item.get("question")
        if field and field not in spec.missing_information:
            spec.missing_information.append(field)
        if question and question not in spec.clarification_questions:
            spec.clarification_questions.append(question)


def _empty_evidence_payload() -> dict:
    return {"claim": "", "source_ids": [], "rules": [], "top_evidence": [], "evidence_cards": []}


def _workflow_not_run_validator_report() -> dict:
    return {
        "approved": False,
        "final_recommendation": None,
        "blocking_issues": [
            {
                "issue": "workflow_not_ready",
                "evidence": "Clarification questions were generated before model training.",
                "required_fix": "Resolve the clarification questions and rerun the workflow.",
            }
        ],
        "blocked_recommendations": [],
        "non_blocking_warnings": [],
        "rag_support_check": "not_run",
    }


def _render_methodological_recommendation(spec: dict, diagnostics: dict, validator_report: dict) -> str:
    if not diagnostics.get("workflow_ready", True):
        questions = spec.get("clarification_questions", []) or ["Clarify the target and workflow requirements before execution."]
        return (
            "Execution stopped before model training because the workflow remained underspecified or invalid after dataset inspection. "
            f"Outstanding clarification questions: {' '.join(questions)}"
        )

    recommendation = diagnostics.get("recommendation")
    models = diagnostics.get("models", {})
    selected = models.get(recommendation, {})
    items = diagnostics.get("diagnostics", {})
    approval = "approved" if validator_report.get("approved") else "blocked"
    return " ".join(
        [
            f"Selected model family: `{recommendation}`.",
            diagnostics.get("recommendation_reason", "The held-out comparison favored this candidate."),
            (
                f"Important diagnostics: max VIF {items.get('max_vif', 0.0):.2f}, condition number {items.get('condition_number', 0.0):.2f}, "
                f"Breusch-Pagan p-value {items.get('breusch_pagan_pvalue', 1.0):.4g}."
            ),
            (
                f"Performance summary: test RMSE {selected.get('test_rmse', 0.0):.3f}, test R2 {selected.get('test_r2', 0.0):.3f}, "
                f"latency {selected.get('latency_seconds', 0.0):.3f}s."
            ),
            (
                f"Uncertainty summary: target coverage {selected.get('target_coverage', 0.0):.3f}, "
                f"empirical coverage {selected.get('empirical_coverage', 0.0):.3f}, "
                f"average interval width {selected.get('average_interval_width', 0.0):.3f}."
            ),
            f"Validator status: `{approval}`.",
        ]
    )


def _render_evidence_cards(evidence_cards: list[dict]) -> list[str]:
    if not evidence_cards:
        return ["Evidence cards were not generated because the workflow did not complete."]
    lines = ["### Evidence Cards", ""]
    for card in evidence_cards:
        lines.append(f"#### {card['title']}")
        lines.append(card["claim"])
        lines.append(
            "Provenance summary: "
            f"{_format_count_mapping(card.get('provenance_summary', {}))}; "
            f"provenance types: {_format_count_mapping(card.get('provenance_type_counts', {}))}."
        )
        lines.append(f"Source IDs: {', '.join(f'`{item}`' for item in card.get('source_ids', []))}")
        if card.get("evidence_snippets"):
            lines.append(f"Evidence snippets: {' | '.join(card['evidence_snippets'][:2])}")
        lines.append("")
    return lines


def _render_binary_mapping(evidence_cards: list[dict], diagnostics: dict) -> str:
    if not diagnostics.get("workflow_ready", True):
        return "Mappings are deferred until the workflow is fully specified and the dataset passes validation."

    lines = [
        "| Role | Python | R | Provenance | Source IDs |",
        "|---|---|---|---|---|",
    ]
    for card in evidence_cards:
        if not card.get("python_tool") and not card.get("r_tool"):
            continue
        lines.append(
            "| "
            f"{card['title']} | `{card.get('python_tool', '') or 'n/a'}` | `{card.get('r_tool', '') or 'n/a'}` | "
            f"{_format_count_mapping(card.get('provenance_summary', {}))} | "
            f"{', '.join(f'`{item}`' for item in card.get('source_ids', []))} |"
        )
    return "\n".join(lines)


def _render_limitations(spec: dict, evidence: dict, diagnostics: dict, validator_report: dict) -> list[str]:
    items = diagnostics.get("diagnostics", {})
    claims = [
        "- Do not interpret coefficients causally unless identification assumptions and research design justify it.",
        "- Do not claim external validity beyond the observed dataset.",
        "- Do not treat predictive performance as causal evidence.",
        "- Do not overinterpret high-cardinality categorical features without validation.",
    ]
    if items.get("breusch_pagan_pvalue", 1.0) < 0.05:
        claims.append("- If heteroscedasticity is present, do not rely on non-robust standard errors.")
    if items.get("max_vif", 0.0) > 10:
        claims.append("- Do not interpret individual OLS coefficients as stable when multicollinearity is severe.")
    for warning in validator_report.get("non_blocking_warnings", []):
        claims.append(f"- Validator warning: {warning}")
    for blocked in validator_report.get("blocked_recommendations", []):
        claims.append(f"- Blocked claim: {blocked.get('reason', 'Unsupported recommendation.')} ")
    for card in evidence.get("evidence_cards", []):
        for limitation in card.get("limitations", []):
            claims.append(f"- {card.get('title', 'Evidence card')}: {limitation}")
    for item in spec.get("clarification_items", []):
        claims.append(f"- Clarification required: {item.get('reason', '')}")
    return _deduplicate_preserving_order(claims)


def _format_count_mapping(values: dict[str, int]) -> str:
    if not values:
        return "none"
    return ", ".join(f"`{key}`={value}" for key, value in sorted(values.items()))


def _deduplicate_preserving_order(values: list[str]) -> list[str]:
    seen = set()
    result = []
    for value in values:
        if value not in seen:
            seen.add(value)
            result.append(value)
    return result


def _dedupe(values: list[str]) -> list[str]:
    return _deduplicate_preserving_order(values)


def _dtype_style(role: str) -> str:
    styles = {
        "numeric": "green",
        "categorical": "yellow",
        "boolean": "magenta",
        "id": "cyan",
        "time": "blue",
    }
    return styles.get(role, "white")


if __name__ == "__main__":
    raise SystemExit(main())
