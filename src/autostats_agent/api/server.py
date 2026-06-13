"""FastAPI server that exposes the local AutoStats-Agent workflow."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from ..config import Settings, get_settings
from ..llm.ollama_client import resolve_ollama_model
from scripts.demo_user_workflow import (
    DEFAULT_LLM_PROVIDER,
    DEFAULT_RETRIEVAL_BACKEND,
    DEFAULT_TARGET_COVERAGE,
    run_user_workflow,
)


DEFAULT_OLLAMA_MODEL = resolve_ollama_model()
ALLOWED_UPLOAD_SUFFIXES = {".csv", ".parquet"}
LOCAL_FRONTEND_ORIGINS = [
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
]
INTERNAL_CODE_PATTERN = re.compile(r"workflow_not_ready|clarification_required(?:_[a-z]+)*", re.IGNORECASE)

app = FastAPI(
    title="AutoStats-Agent API",
    version="0.3.0",
    description="Local API for RAG-grounded model and software recommendations.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=LOCAL_FRONTEND_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/recommend")
async def recommend(
    dataset_file: UploadFile = File(...),
    target: str = Form(...),
    question: str = Form(...),
    target_coverage: float = Form(DEFAULT_TARGET_COVERAGE),
    llm_provider: str = Form(DEFAULT_LLM_PROVIDER),
    retrieval_backend: str = Form(DEFAULT_RETRIEVAL_BACKEND),
) -> dict[str, Any]:
    settings = get_settings()
    saved_path = await save_uploaded_dataset(dataset_file, settings=settings)
    workflow_result = run_api_workflow(
        question=question,
        dataset_path=saved_path,
        target=target,
        target_coverage=target_coverage,
        llm_provider=llm_provider,
        retrieval_backend=retrieval_backend,
    )
    answer_markdown = sanitize_answer_markdown(_read_text_path(workflow_result["paths"].get("final_natural_language_answer")), workflow_result)
    artifact_paths = build_artifact_paths(workflow_result.get("paths", {}), settings=settings)
    return {
        "answer_markdown": answer_markdown,
        "recommendation": workflow_result.get("model_recommendation", {}),
        "diagnostics_summary": build_diagnostics_summary(workflow_result),
        "execution": build_execution_summary(workflow_result),
        "validator": workflow_result.get("validator_report", {}),
        "evidence_sources": build_evidence_sources(workflow_result),
        "metadata": build_response_metadata(
            workflow_result,
            llm_provider_requested=llm_provider or DEFAULT_LLM_PROVIDER,
            llm_model_requested=DEFAULT_OLLAMA_MODEL,
        ),
        "artifact_paths": artifact_paths,
        "artifact_downloads": {key: f"/api/artifact?path={value}" for key, value in artifact_paths.items()},
    }


@app.get("/api/artifact")
def download_artifact(path: str = Query(..., description="Project-relative artifact path, typically under reports/.")) -> FileResponse:
    settings = get_settings()
    relative_path = Path(path)
    if relative_path.is_absolute():
        raise HTTPException(status_code=400, detail="Artifact path must be project-relative.")
    resolved = (settings.project_root / relative_path).resolve()
    reports_dir = settings.reports_dir.resolve()
    if resolved != reports_dir and reports_dir not in resolved.parents:
        raise HTTPException(status_code=403, detail="Only files inside reports/ can be downloaded through this endpoint.")
    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Requested artifact was not found.")
    return FileResponse(resolved)


def run_api_workflow(
    *,
    question: str,
    dataset_path: str,
    target: str,
    target_coverage: float,
    llm_provider: str,
    retrieval_backend: str,
) -> dict[str, Any]:
    return run_user_workflow(
        request=question,
        dataset_path=dataset_path,
        target=target,
        llm_provider=llm_provider or DEFAULT_LLM_PROVIDER,
        retrieval_backend=retrieval_backend or DEFAULT_RETRIEVAL_BACKEND,
        target_coverage=target_coverage,
    )


async def save_uploaded_dataset(dataset_file: UploadFile, *, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    suffix = Path(dataset_file.filename or "dataset.csv").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_SUFFIXES:
        raise HTTPException(status_code=400, detail="Only CSV and Parquet uploads are supported.")
    uploads_dir = settings.data_dir / "uploads" / "api"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_stem(dataset_file.filename or "dataset")
    destination = uploads_dir / f"{stem}_{uuid4().hex[:8]}{suffix}"
    try:
        with destination.open("wb") as handle:
            shutil.copyfileobj(dataset_file.file, handle)
    finally:
        await dataset_file.close()
    return str(destination)


def build_response_metadata(
    workflow_result: dict[str, Any],
    *,
    llm_provider_requested: str,
    llm_model_requested: str,
) -> dict[str, Any]:
    final_metadata = workflow_result.get("final_answer_metadata", {})
    retrieval_metadata = workflow_result.get("diagnostics", {}).get("retrieval_backend", {})
    requested_model = final_metadata.get("requested_model") or llm_model_requested
    used_model = final_metadata.get("used_model") or requested_model
    provider_used = final_metadata.get("provider") or llm_provider_requested
    final_answer_source = final_metadata.get("final_answer_source")
    return {
        "generation_mode": final_metadata.get("generation_mode"),
        "llm_provider_requested": llm_provider_requested,
        "llm_provider_used": provider_used,
        "llm_model_requested": requested_model,
        "llm_model_used": used_model,
        "advisor_provider_requested": final_metadata.get("advisor_provider_requested"),
        "advisor_provider_used": final_metadata.get("advisor_provider_used"),
        "advisor_model_requested": final_metadata.get("advisor_model_requested"),
        "advisor_model_used": final_metadata.get("advisor_model_used"),
        "writer_provider_requested": final_metadata.get("writer_provider_requested", llm_provider_requested),
        "writer_provider_used": final_metadata.get("writer_provider_used", provider_used),
        "writer_model_requested": final_metadata.get("writer_model_requested", requested_model),
        "writer_model_used": final_metadata.get("writer_model_used", used_model),
        "intent_extraction_method": final_metadata.get("intent_extraction_method"),
        "recommendation_decision_method": final_metadata.get("recommendation_decision_method"),
        "provider_status": final_metadata.get("provider_status"),
        "final_answer_source": final_answer_source,
        "final_answer_presented": bool(final_metadata.get("final_answer_presented", final_answer_source == "llm_validated")),
        "answer_validation_status": final_metadata.get("answer_validation_status"),
        "llm_repair_loop_used": bool(final_metadata.get("llm_repair_loop_used", False)),
        "llm_attempt_count": int(final_metadata.get("llm_attempt_count", 0) or 0),
        "llm_attempts": final_metadata.get("llm_attempts", []),
        "latency_seconds": final_metadata.get("latency_seconds"),
        "provider_duration_seconds": final_metadata.get("provider_duration_seconds"),
        "token_usage": final_metadata.get("token_usage"),
        "token_usage_unavailable_reason": final_metadata.get("token_usage_unavailable_reason"),
        "cost_usd": final_metadata.get("cost_usd"),
        "cost_unavailable_reason": final_metadata.get("cost_unavailable_reason"),
        "user_visible_message": final_metadata.get("user_visible_message"),
        "retrieval_backend_requested": retrieval_metadata.get("requested_backend", DEFAULT_RETRIEVAL_BACKEND),
        "retrieval_backend_used": retrieval_metadata.get("used_backend", DEFAULT_RETRIEVAL_BACKEND),
        "retrieval_fallback_used": bool(retrieval_metadata.get("fallback_used", False)),
        "retrieval_fallback_reason": retrieval_metadata.get("fallback_reason"),
        "validator_approved": bool(workflow_result.get("validator_report", {}).get("approved", False)),
    }


def build_artifact_paths(paths: dict[str, Any], *, settings: Settings | None = None) -> dict[str, str]:
    settings = settings or get_settings()
    mapping = {
        "recommendation_json": paths.get("model_recommendation_report_json"),
        "recommendation_markdown": paths.get("model_recommendation_report_md"),
        "natural_language_answer": paths.get("final_natural_language_answer"),
        "metadata": paths.get("final_natural_language_answer_metadata"),
        "validator_report": paths.get("validator_report"),
        "evidence": paths.get("evidence"),
        "diagnostics": paths.get("diagnostics"),
    }
    relative_paths: dict[str, str] = {}
    for key, value in mapping.items():
        if not value:
            continue
        relative_paths[key] = _relative_project_path(value, settings=settings)
    return relative_paths


def build_diagnostics_summary(workflow_result: dict[str, Any]) -> dict[str, Any]:
    diagnostics = workflow_result.get("diagnostics", {})
    recommendation = workflow_result.get("model_recommendation", {})
    execution = build_execution_summary(workflow_result)
    return {
        "workflow_ready": bool(diagnostics.get("workflow_ready", False)),
        "workflow_path": diagnostics.get("workflow_path"),
        "dataset_path": diagnostics.get("dataset_path"),
        "target": diagnostics.get("target"),
        "problem_type": execution.get("problem_type"),
        "execution_mode": execution.get("mode"),
        "metrics_available": execution.get("metrics_available"),
        "metrics_reason": execution.get("metrics_reason"),
        "selected_executor_model": execution.get("selected_executor_model"),
        "selected_executor_reason": execution.get("selected_executor_reason"),
        "model_advisor_primary_family": recommendation.get("primary_model_family"),
        "model_advisor_primary_methods": recommendation.get("primary_methods", []),
        "test_rmse": execution.get("test_rmse"),
        "test_r2": execution.get("test_r2"),
        "target_coverage": execution.get("target_coverage"),
        "empirical_coverage": execution.get("empirical_coverage"),
        "average_interval_width": execution.get("average_interval_width"),
        "retrieval_backend": diagnostics.get("retrieval_backend", {}),
    }


def build_execution_summary(workflow_result: dict[str, Any]) -> dict[str, Any]:
    diagnostics = workflow_result.get("diagnostics", {})
    recommendation = diagnostics.get("recommendation")
    models = diagnostics.get("models") or {}
    workflow_ready = bool(diagnostics.get("workflow_ready", False))
    problem_type = workflow_result.get("model_recommendation", {}).get("problem_type") or workflow_result.get("workflow_spec", {}).get("problem_type")
    base = {
        "mode": "recommendation_only",
        "workflow_ready": workflow_ready,
        "problem_type": problem_type,
        "selected_executor_model": recommendation,
        "selected_executor_reason": diagnostics.get("recommendation_reason"),
        "metrics_available": False,
        "test_rmse": None,
        "test_r2": None,
        "target_coverage": None,
        "empirical_coverage": None,
        "average_interval_width": None,
        "metrics_reason": None,
    }
    if workflow_ready and recommendation and isinstance(models, dict):
        selected_metrics = models.get(recommendation)
        if isinstance(selected_metrics, dict):
            base.update(
                {
                    "mode": "executed_regression",
                    "metrics_available": True,
                    "test_rmse": _float_or_none(selected_metrics.get("test_rmse")),
                    "test_r2": _float_or_none(selected_metrics.get("test_r2")),
                    "target_coverage": _float_or_none(selected_metrics.get("target_coverage")),
                    "empirical_coverage": _float_or_none(selected_metrics.get("empirical_coverage")),
                    "average_interval_width": _float_or_none(selected_metrics.get("average_interval_width")),
                    "metrics_reason": None,
                }
            )
            return base

    if not workflow_ready:
        base["metrics_reason"] = "This workflow needs clarification before any executable model comparison can run."
    else:
        base["metrics_reason"] = "This request produced a recommendation-only workflow; no executable model comparison was run."
    return base


def build_evidence_sources(workflow_result: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = workflow_result.get("evidence", {})
    cards = evidence.get("evidence_cards", [])
    if cards:
        return [
            {
                "title": card.get("title"),
                "claim": card.get("claim"),
                "source_ids": card.get("source_ids", []),
                "provenance_summary": card.get("provenance_summary", {}),
            }
            for card in cards
        ]
    source_rows = []
    seen_ids: set[str] = set()
    for chunk in evidence.get("top_evidence", []):
        source_id = chunk.get("source_id")
        if not source_id or source_id in seen_ids:
            continue
        seen_ids.add(source_id)
        source_rows.append(
            {
                "source_id": source_id,
                "title": chunk.get("title"),
                "score": chunk.get("score"),
                "evidence_status": chunk.get("evidence_status"),
            }
        )
    return source_rows


def sanitize_answer_markdown(answer_markdown: str, workflow_result: dict[str, Any]) -> str:
    cleaned = (answer_markdown or "").strip()
    if cleaned and not INTERNAL_CODE_PATTERN.search(cleaned):
        return cleaned
    recommendation = workflow_result.get("model_recommendation", {})
    missing = recommendation.get("missing_information") or workflow_result.get("workflow_spec", {}).get("missing_information", [])
    questions = recommendation.get("clarification_questions") or workflow_result.get("workflow_spec", {}).get("clarification_questions", [])
    if missing:
        return friendly_clarification_answer(missing, questions)
    if questions:
        return questions[0]
    return cleaned or "I could not generate a recommendation yet. Please review the technical details and rerun the workflow."


def friendly_clarification_answer(missing_information: list[str], questions: list[str]) -> str:
    labels = [_friendly_missing_label(item) for item in missing_information]
    if len(labels) == 1:
        message = f"I cannot recommend a workflow yet because {labels[0]} is missing."
    else:
        message = f"I cannot recommend a workflow yet because {_natural_list(labels)} are still missing."
    if questions:
        return f"{message} {questions[0]}"
    return message


def _friendly_missing_label(value: str) -> str:
    mapping = {
        "target": "the target column",
        "dataset_path": "the dataset file",
        "time_column": "the time column",
        "event_column": "the event indicator column",
        "treatment_column": "the treatment column",
        "treatment": "the treatment definition",
        "confounders": "the confounders or adjustment variables",
        "estimand": "the causal estimand",
    }
    return mapping.get(value, value.replace("_", " "))


def _natural_list(values: list[str]) -> str:
    cleaned = [value for value in values if value]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} and {cleaned[1]}"
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}"


def _safe_stem(filename: str) -> str:
    stem = Path(filename).stem or "dataset"
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "dataset"


def _relative_project_path(path: str | Path, *, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            return str(candidate.relative_to(settings.project_root))
        except ValueError:
            return str(candidate)
    return str(candidate)


def _read_text_path(path: str | None) -> str:
    if not path:
        return ""
    candidate = Path(path)
    if not candidate.exists() or not candidate.is_file():
        return ""
    return candidate.read_text(encoding="utf-8")


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
