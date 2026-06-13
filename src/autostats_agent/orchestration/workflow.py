"""Higher-level workflow helpers."""

from __future__ import annotations

from autostats_agent.agents.objective_classifier import ObjectiveClassifierAgent
from autostats_agent.agents.software_recommender import SoftwareRecommenderAgent
from autostats_agent.orchestration.graph import run_synthetic_workflow
from autostats_agent.orchestration.schemas import RunConfig


def run_objective_aware_synthetic_workflow(config: RunConfig) -> dict:
    classification = ObjectiveClassifierAgent().classify(config.objective)
    result = run_synthetic_workflow(random_seed=config.random_seed)
    diagnostics = result["metrics"]["diagnostics"]
    software = SoftwareRecommenderAgent().recommend(classification, diagnostics=diagnostics)
    result["objective_classification"] = classification.model_dump()
    result["software_recommendations"] = [item.model_dump() for item in software]
    return result
