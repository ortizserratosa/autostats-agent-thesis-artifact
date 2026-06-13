"""Librarian / RAG Expert agent."""

from __future__ import annotations

from autostats_agent.contracts import LibrarianClaim
from autostats_agent.rag.decision_rules import rules_for_query
from autostats_agent.rag.retriever import Retriever


class LibrarianAgent:
    """Retrieves methodological evidence and maps it to decision rules."""

    def __init__(self, retriever: Retriever | None = None) -> None:
        self.retriever = retriever or Retriever()

    def investigate(self, problem_statement: str, top_k: int = 8) -> LibrarianClaim:
        evidence = self.retriever.query(problem_statement, top_k=top_k)
        rules = rules_for_query(problem_statement)
        source_ids = sorted(
            {
                *[chunk.source_id for chunk in evidence],
                *[source_id for rule in rules for source_id in rule.source_ids],
            }
        )
        claim = (
            "Registered methodological evidence supports split-aware validation, "
            "multicollinearity diagnostics, robust inference under heteroscedasticity, "
            "influence checks, leakage prevention, and a conservative tabular model hierarchy."
        )
        decision_rule = (
            "Run diagnostics first; block unqualified OLS interpretation under severe "
            "collinearity, heteroscedasticity, influential points, or leakage; recommend "
            "the simplest validated model with RAG support."
        )
        return LibrarianClaim(
            claim=claim,
            decision_rule=decision_rule,
            source_ids=source_ids,
            method_scope="tabular regression diagnostics and model selection",
            known_limitations=(
                "Most evidence is metadata-only until lawful excerpts are added; "
                "community and engineering-blog sources are lower-tier support."
            ),
            confidence_level="high",
            evidence=evidence,
            rules=rules,
        )

    def answer(self, query: str, top_k: int = 8) -> LibrarianClaim:
        return self.investigate(query, top_k=top_k)
