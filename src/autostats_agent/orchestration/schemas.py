"""Typed orchestration schemas."""

from __future__ import annotations

from autostats_agent.contracts import BaseModel, Field


class RunConfig(BaseModel):
    run_id: str = "synthetic_demo"
    objective: str = "prediction"
    generation_mode: str = "deterministic"
    llm_provider: str | None = None
    llm_model: str | None = None
    random_seed: int = 42


class WorkflowArtifacts(BaseModel):
    metrics_path: str
    validator_report_path: str
    summary_path: str
    extra_paths: list[str] = Field(default_factory=list)
