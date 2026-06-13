from __future__ import annotations


def test_frontend_module_imports_and_exposes_workflow_runner() -> None:
    import app

    assert app.DEFAULT_LLM_PROVIDER == "ollama"
    assert app.DEFAULT_RETRIEVAL_BACKEND == "chroma"
    assert app.VISIBLE_LLM_PROVIDERS == ["ollama"]
    assert app.VISIBLE_RETRIEVAL_BACKENDS == ["chroma"]
    assert "deterministic" in app.LLM_PROVIDERS
    assert "jsonl" in app.RETRIEVAL_BACKENDS
    assert "deterministic" not in app.VISIBLE_LLM_PROVIDERS
    assert "jsonl" not in app.VISIBLE_RETRIEVAL_BACKENDS
    assert callable(app.run_frontend_workflow)
    assert callable(app.build_app)
    if app.gr is not None:
        assert app.build_app() is not None
