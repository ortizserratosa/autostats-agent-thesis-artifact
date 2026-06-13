"""User-request workflow specification contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from autostats_agent.contracts import BaseModel, Field, model_to_dict


class WorkflowSpec(BaseModel):
    """Serializable contract produced by Intake before execution is allowed."""

    workflow_id: str
    user_request: str
    dataset_path: str | None = None
    target: str | None = None
    objective: list[str] = Field(default_factory=list)
    problem_type: str | None = None
    time_column: str | None = None
    event_column: str | None = None
    treatment_column: str | None = None
    group_column: str | None = None
    id_columns: list[str] = Field(default_factory=list)
    leakage_suspect_columns: list[str] = Field(default_factory=list)
    preferred_ecosystem: str = "python"
    allow_external_llm: bool = False
    allow_source_discovery: bool = False
    required_diagnostics: list[str] = Field(default_factory=list)
    required_outputs: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    clarification_items: list[dict[str, str]] = Field(default_factory=list)
    workflow_ready: bool = False
    target_coverage: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return model_to_dict(self)

    def write_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


def workflow_id_for(user_request: str, dataset_path: str | None = None, target: str | None = None) -> str:
    raw = "|".join([user_request.strip(), dataset_path or "", target or ""])
    return f"wf_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:12]}"
