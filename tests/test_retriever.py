from __future__ import annotations

from autostats_agent.rag.retriever import Retriever


def test_retriever_finds_multicollinearity_evidence() -> None:
    results = Retriever().query("multicollinearity VIF ridge regularization", top_k=8)
    source_ids = {item.source_id for item in results}
    assert results
    assert {"ridge_hoerl_kennard", "elastic_net_zou_hastie"} & source_ids


def test_retriever_finds_leakage_evidence() -> None:
    results = Retriever().query("target leakage cross validation split", top_k=8)
    source_ids = {item.source_id for item in results}
    assert {"leakage_kaufman", "leakage_reproducibility_kapoor", "nested_cv_varma_simon"} & source_ids
