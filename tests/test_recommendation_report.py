from __future__ import annotations

import json
from pathlib import Path

from autostats_agent.agents.model_advisor import ModelAdvisorAgent
from autostats_agent.orchestration.recommendation_report import write_recommendation_reports
from autostats_agent.orchestration.workflow_spec import WorkflowSpec


def test_recommendation_report_writes_json_and_markdown_sections(tmp_path: Path) -> None:
    spec = WorkflowSpec(
        workflow_id="wf_report",
        user_request="Predict target with conformal intervals.",
        dataset_path="dataset.csv",
        target="target",
        objective=["prediction", "conformal_prediction"],
        problem_type="regression",
        workflow_ready=True,
    )
    diagnostics = {"workflow_ready": True, "diagnostics": {"max_vif": 3.0, "breusch_pagan_pvalue": 0.4}}
    recommendation = ModelAdvisorAgent().recommend(spec, diagnostics=diagnostics)
    validator_report = {
        "approved": True,
        "final_recommendation": recommendation.primary_model_family,
        "blocking_issues": [],
        "blocked_recommendations": [],
        "non_blocking_warnings": [],
        "rag_support_check": "passed",
    }

    paths = write_recommendation_reports(
        recommendation,
        spec=spec.to_dict(),
        diagnostics=diagnostics,
        validator_report=validator_report,
        evidence_payload={"source_ids": recommendation.evidence_source_ids[:2], "top_evidence": [], "evidence_cards": []},
        retrieval_metadata={"requested_backend": "auto", "used_backend": "jsonl", "fallback_used": True, "indexed_chunks": 10},
        reports_dir=tmp_path,
    )

    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    markdown = paths["markdown"].read_text(encoding="utf-8")

    assert payload["recommendation"]["primary_model_family"] == "regularized_linear_models"
    assert payload["user_intent_profile"]
    assert payload["recommendation_decision"]
    for section in [
        "## 1. Objective Interpretation",
        "## 2. User Intent Profile",
        "## 3. Recommendation Decision",
        "## 4. Primary Recommendation",
        "## 7. Python Workflow",
        "## 8. R Workflow",
        "## 10. Evidence And Provenance",
        "## 13. Clarification State",
    ]:
        assert section in markdown
