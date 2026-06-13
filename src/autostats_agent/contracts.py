"""Typed contracts shared by agents and orchestration."""

from __future__ import annotations

from typing import Any


try:  # pragma: no cover - exercised when pydantic is installed
    from pydantic import BaseModel, Field
except Exception:  # pragma: no cover - small runtime fallback

    def Field(default: Any = None, default_factory: Any = None, **_: Any) -> Any:
        if default_factory is not None:
            return default_factory()
        return default

    class BaseModel:
        """Tiny subset of Pydantic's API for dependency-light execution."""

        def __init__(self, **kwargs: Any) -> None:
            annotations = getattr(self, "__annotations__", {})
            for name in annotations:
                if name in kwargs:
                    value = kwargs[name]
                else:
                    default = getattr(self.__class__, name, None)
                    value = default.copy() if isinstance(default, (list, dict)) else default
                setattr(self, name, value)

        def model_dump(self) -> dict[str, Any]:
            return {
                key: _to_plain(value)
                for key, value in self.__dict__.items()
                if not key.startswith("_")
            }

        def dict(self) -> dict[str, Any]:
            return self.model_dump()


def _to_plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, list):
        return [_to_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_plain(item) for key, item in value.items()}
    return value


def model_to_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return dict(value)


class SourceRecord(BaseModel):
    source_id: str
    title: str
    authors_or_organization: str = ""
    authors_or_org: str | None = None
    year: int | str | None = None
    url: str
    source_type: str
    methodology_tags: list[str] = Field(default_factory=list)
    objective_tags: list[str] = Field(default_factory=list)
    software_ecosystem: str = "general"
    reliability_tier: str
    license_or_access_notes: str
    ingestion_status: str
    local_path: str | None = ""
    ingestion_method: str | None = "metadata_registry"
    provenance_type: str = "unclassified"
    text_representation: str = "metadata_only"
    notes: str

    @property
    def authors_label(self) -> str:
        return self.authors_or_organization or self.authors_or_org or "Unknown"


class EvidenceChunk(BaseModel):
    chunk_id: str
    source_id: str
    title: str
    text: str
    methodology_tags: list[str] = Field(default_factory=list)
    objective_tags: list[str] = Field(default_factory=list)
    software_ecosystem: str = "general"
    reliability_tier: str = "unknown"
    evidence_status: str = "metadata_only"
    local_path: str | None = ""
    provenance_type: str = "unclassified"
    text_representation: str = "metadata_only"
    source_word_count: int = 0
    chunk_word_count: int = 0
    retrieval_ready: bool = False
    score: float = 0.0


class DecisionRule(BaseModel):
    rule_id: str
    trigger: str
    recommended_action: str
    forbidden_action: str
    required_diagnostics: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    strength: str
    methodology_tags: list[str] = Field(default_factory=list)


class EvidenceRule(BaseModel):
    rule_id: str
    claim: str
    recommended_action: str
    forbidden_action: str | None = None
    required_diagnostics: list[str] = Field(default_factory=list)
    methodology_tags: list[str] = Field(default_factory=list)
    objective_tags: list[str] = Field(default_factory=list)
    software_recommendations: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    evidence_status: str = "metadata_only"
    strength: str = "medium"
    limitations: list[str] = Field(default_factory=list)


class EvidenceCard(BaseModel):
    card_id: str
    title: str
    role: str
    claim: str
    python_tool: str = ""
    r_tool: str = ""
    source_ids: list[str] = Field(default_factory=list)
    required_diagnostics: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    provenance_summary: dict[str, int] = Field(default_factory=dict)
    provenance_type_counts: dict[str, int] = Field(default_factory=dict)
    supporting_sources: list[dict[str, Any]] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ObjectiveClassification(BaseModel):
    primary_objective: str
    objective_tags: list[str] = Field(default_factory=list)
    required_diagnostics: list[str] = Field(default_factory=list)
    admissible_model_families: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: str = "medium"


class SoftwareRecommendation(BaseModel):
    objective: str
    method_family: str
    primary_python_tools: list[str] = Field(default_factory=list)
    primary_r_tools: list[str] = Field(default_factory=list)
    recommended_default: str
    implementation_notes: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    evidence_source_ids: list[str] = Field(default_factory=list)


class AlternativeConsidered(BaseModel):
    method_or_family: str
    status: str
    reason: str
    evidence_source_ids: list[str] = Field(default_factory=list)


class SoftwareWorkflow(BaseModel):
    ecosystem: str
    packages: list[str] = Field(default_factory=list)
    workflow_steps: list[str] = Field(default_factory=list)
    evidence_source_ids: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)


class UserIntentProfile(BaseModel):
    original_request: str
    task_goal: str = "unclear"
    free_text_intent_summary: str = ""
    performance_priority: str = "unclear"
    interpretability_priority: str = "unclear"
    robustness_priority: str = "unclear"
    simplicity_priority: str = "unclear"
    uncertainty_priority: str = "unclear"
    software_preference: str = "unclear"
    audience: str = "unclear"
    risk_tolerance: str = "unclear"
    requested_outputs: list[str] = Field(default_factory=list)
    constraints_preferences: list[str] = Field(default_factory=list)
    negative_preferences: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    evidence_needed: list[str] = Field(default_factory=list)
    inferred_recommendation_style: str = ""
    compact_style_label: str = ""
    confidence: float = 0.0
    clarification_needed: bool = False
    clarification_reason: str | None = None
    extraction_method: str = "heuristic_fallback"
    advisor_provider_requested: str | None = None
    advisor_model_requested: str | None = None
    advisor_provider_used: str | None = None
    advisor_model_used: str | None = None
    schema_warnings: list[str] = Field(default_factory=list)


class RecommendationDecision(BaseModel):
    user_intent_profile: UserIntentProfile | dict[str, Any]
    executor_selected_model: str = ""
    executor_selection_basis: str = ""
    executor_ranking_metric: str = "test_rmse"
    executor_leaderboard_summary: list[dict[str, Any]] = Field(default_factory=list)
    advisor_recommended_model: str = ""
    advisor_recommended_workflow: str = ""
    compact_style_label: str = ""
    performance_candidate: str | None = None
    interpretable_baseline: str | None = None
    nonlinear_benchmark: str | None = None
    software_workflow: dict[str, Any] = Field(default_factory=dict)
    rag_evidence_used_for_recommendation: list[str] = Field(default_factory=list)
    diagnostic_constraints: list[str] = Field(default_factory=list)
    trade_offs: list[str] = Field(default_factory=list)
    why_recommendation_may_differ_from_executor: str | None = None
    confidence: float = 0.0
    decision_method: str = "heuristic_fallback"
    advisor_provider_requested: str | None = None
    advisor_model_requested: str | None = None
    advisor_provider_used: str | None = None
    advisor_model_used: str | None = None
    schema_warnings: list[str] = Field(default_factory=list)


class ModelRecommendation(BaseModel):
    recommendation_id: str
    interpreted_objective: list[str] = Field(default_factory=list)
    problem_type: str = "unknown"
    primary_model_family: str
    primary_methods: list[str] = Field(default_factory=list)
    recommendation_strength: str = "medium"
    rationale: list[str] = Field(default_factory=list)
    required_diagnostics: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    alternatives_considered: list[AlternativeConsidered] = Field(default_factory=list)
    python_workflow: SoftwareWorkflow = Field(default_factory=lambda: SoftwareWorkflow(ecosystem="python"))
    r_workflow: SoftwareWorkflow = Field(default_factory=lambda: SoftwareWorkflow(ecosystem="r"))
    software_preference: str = "balanced"
    evidence_source_ids: list[str] = Field(default_factory=list)
    evidence_status: str = "insufficient"
    retrieval_backend: dict[str, Any] = Field(default_factory=dict)
    validator_status: str = "not_validated"
    user_intent_profile: dict[str, Any] = Field(default_factory=dict)
    recommendation_decision: dict[str, Any] = Field(default_factory=dict)
    advisor_metadata: dict[str, Any] = Field(default_factory=dict)


class LibrarianClaim(BaseModel):
    claim: str
    decision_rule: str
    source_ids: list[str] = Field(default_factory=list)
    method_scope: str
    known_limitations: str
    confidence_level: str
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    rules: list[DecisionRule] = Field(default_factory=list)


class BlockingIssue(BaseModel):
    issue: str
    evidence: str
    required_fix: str


class BlockedRecommendation(BaseModel):
    model: str
    reason: str
    evidence: str
    required_fix: str


class ValidatorReport(BaseModel):
    approved: bool
    final_recommendation: str | None = None
    blocking_issues: list[BlockingIssue] = Field(default_factory=list)
    blocked_recommendations: list[BlockedRecommendation] = Field(default_factory=list)
    non_blocking_warnings: list[str] = Field(default_factory=list)
    rag_support_check: str = "unknown"
