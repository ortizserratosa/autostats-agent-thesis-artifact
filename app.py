"""Local chat-style Gradio frontend for the AutoStats-Agent final MVP."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from autostats_agent.config import Settings, get_settings
from autostats_agent.llm.ollama_client import resolve_ollama_model
from scripts.demo_user_workflow import run_user_workflow


try:  # pragma: no cover - availability depends on the local environment
    import gradio as gr
except Exception:  # pragma: no cover
    gr = None


DEFAULTS = Settings()
DEFAULT_LLM_PROVIDER = DEFAULTS.default_llm_provider
DEFAULT_RETRIEVAL_BACKEND = DEFAULTS.default_retrieval_backend
DEFAULT_TARGET_COVERAGE = DEFAULTS.default_target_coverage
DEFAULT_OLLAMA_MODEL = resolve_ollama_model()
VISIBLE_LLM_PROVIDERS = [DEFAULT_LLM_PROVIDER]
VISIBLE_RETRIEVAL_BACKENDS = [DEFAULT_RETRIEVAL_BACKEND]
ADVANCED_LLM_PROVIDERS = [DEFAULT_LLM_PROVIDER, "anthropic", "gemini", "deterministic"]
ADVANCED_RETRIEVAL_BACKENDS = [DEFAULT_RETRIEVAL_BACKEND, "auto", "jsonl"]
LLM_PROVIDERS = ADVANCED_LLM_PROVIDERS
RETRIEVAL_BACKENDS = ADVANCED_RETRIEVAL_BACKENDS
DEFAULT_CHAT_QUESTION = "Recommend a model and software workflow for predicting target with 90 percent prediction intervals."
APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Serif:wght@500;600&display=swap');

:root {
    --page-top: #f7f3ea;
    --page-bottom: #d8efe8;
    --card-bg: rgba(255, 252, 246, 0.88);
    --card-border: rgba(16, 42, 67, 0.12);
    --text-main: #102a43;
    --text-soft: #486581;
    --accent: #0f766e;
}

body, .gradio-container {
    background:
        radial-gradient(circle at top left, rgba(255, 255, 255, 0.82), transparent 32%),
        radial-gradient(circle at bottom right, rgba(15, 118, 110, 0.14), transparent 26%),
        linear-gradient(160deg, var(--page-top), var(--page-bottom));
    color: var(--text-main);
    font-family: "IBM Plex Sans", "Avenir Next", sans-serif;
}

.hero {
    background: linear-gradient(135deg, rgba(255, 250, 240, 0.94), rgba(241, 250, 247, 0.92));
    border: 1px solid var(--card-border);
    border-radius: 24px;
    padding: 1.4rem 1.5rem 1rem 1.5rem;
    box-shadow: 0 24px 60px rgba(16, 42, 67, 0.08);
}

.hero h1 {
    font-family: "IBM Plex Serif", Georgia, serif;
    font-size: 2.3rem;
    margin-bottom: 0.35rem;
}

.panel, .details-panel {
    background: var(--card-bg);
    border: 1px solid var(--card-border);
    border-radius: 24px;
    box-shadow: 0 16px 44px rgba(16, 42, 67, 0.08);
}

.panel {
    padding: 1rem;
}

.details-panel {
    padding: 0.75rem 1rem 1rem 1rem;
}

.runtime-note {
    color: var(--text-soft);
    font-size: 0.95rem;
}
"""


def run_frontend_workflow(
    uploaded_file: Any,
    dataset_path: str,
    question: str,
    target: str,
    chat_history: list[tuple[str, str]] | None,
    llm_provider: str = DEFAULT_LLM_PROVIDER,
    retrieval_backend: str = DEFAULT_RETRIEVAL_BACKEND,
    target_coverage: float = DEFAULT_TARGET_COVERAGE,
) -> tuple[list[tuple[str, str]], str, dict, dict, dict, dict, dict, dict, str | None, str | None, str]:
    dataset = _resolve_dataset(uploaded_file, dataset_path)
    normalized_question = _normalize_optional_text(question) or DEFAULT_CHAT_QUESTION
    normalized_target = _normalize_optional_text(target)
    result = run_user_workflow(
        request=normalized_question,
        dataset_path=str(dataset) if dataset else None,
        target=normalized_target,
        llm_provider=_normalize_optional_text(llm_provider) or DEFAULT_LLM_PROVIDER,
        retrieval_backend=_normalize_optional_text(retrieval_backend) or DEFAULT_RETRIEVAL_BACKEND,
        target_coverage=target_coverage or DEFAULT_TARGET_COVERAGE,
    )
    answer_path = Path(result["paths"]["final_natural_language_answer"])
    answer = answer_path.read_text(encoding="utf-8") if answer_path.exists() else "I could not generate an answer for this run."
    history = list(chat_history or [])
    history.append((normalized_question, answer))
    paths = result.get("paths", {})
    return (
        history,
        _render_technical_details(result),
        result.get("model_recommendation", {}),
        result.get("diagnostics", {}),
        result.get("evidence", {}),
        result.get("validator_report", {}),
        result.get("final_answer_metadata", {}),
        paths,
        _artifact_download_path(paths, "model_recommendation_report_json"),
        _artifact_download_path(paths, "model_recommendation_report_md"),
        "",
    )


def build_app():
    if gr is None:
        raise RuntimeError("Gradio is not installed. Install requirements.txt or run the CLI workflow instead.")

    with gr.Blocks(title="AutoStats-Agent") as demo:
        gr.Markdown(
            (
                "# AutoStats-Agent\n\n"
                "Upload a dataset, ask a modeling question, and get a grounded recommendation in plain language.\n\n"
                f"**Default runtime**: local Ollama `{DEFAULT_OLLAMA_MODEL}` with Chroma retrieval. "
                "Deterministic and JSONL remain hidden reliability fallbacks."
            ),
            elem_classes=["hero"],
        )
        with gr.Row():
            with gr.Column(scale=6, elem_classes=["panel"]):
                chatbot = gr.Chatbot(label="Chat", height=520)
                question = gr.Textbox(
                    label="Ask a modeling question",
                    value=DEFAULT_CHAT_QUESTION,
                    lines=4,
                    placeholder=DEFAULT_CHAT_QUESTION,
                )
                run_button = gr.Button("Send", variant="primary")
            with gr.Column(scale=4, elem_classes=["panel"]):
                uploaded_file = gr.File(label="Dataset upload", file_types=[".csv", ".parquet"])
                target = gr.Textbox(label="Target column", value="target", placeholder="target")
                with gr.Accordion("Use an existing dataset path instead of uploading", open=False):
                    dataset_path = gr.Textbox(label="Dataset path", placeholder="data/processed/frontend_demo_regression.csv")
                gr.Markdown(
                    (
                        f"Local LLM-first runtime: Ollama `{DEFAULT_OLLAMA_MODEL}` and Chroma retrieval are used by default. "
                        "Deterministic writing and JSONL retrieval stay available as internal fallbacks if the preferred path is unavailable."
                    ),
                    elem_classes=["runtime-note"],
                )
                with gr.Accordion("Advanced settings", open=False):
                    llm_provider = gr.Dropdown(label="LLM provider", choices=ADVANCED_LLM_PROVIDERS, value=DEFAULT_LLM_PROVIDER)
                    retrieval_backend = gr.Dropdown(
                        label="Retrieval backend",
                        choices=ADVANCED_RETRIEVAL_BACKENDS,
                        value=DEFAULT_RETRIEVAL_BACKEND,
                    )
                    target_coverage = gr.Slider(
                        label="Target coverage",
                        minimum=0.5,
                        maximum=0.99,
                        value=DEFAULT_TARGET_COVERAGE,
                        step=0.01,
                    )
        with gr.Accordion("Technical details and downloads", open=False, elem_classes=["details-panel"]):
            technical_details = gr.Markdown()
            with gr.Row():
                recommendation_report_json = gr.File(label="Download JSON recommendation")
                recommendation_report_md = gr.File(label="Download Markdown report")
            recommendation = gr.JSON(label="Structured recommendation")
            diagnostics = gr.JSON(label="Diagnostics")
            evidence = gr.JSON(label="Evidence")
            validator = gr.JSON(label="Validator report")
            final_answer_metadata = gr.JSON(label="Generation metadata")
            paths = gr.JSON(label="Artifact paths")
        run_kwargs = dict(
            fn=run_frontend_workflow,
            inputs=[uploaded_file, dataset_path, question, target, chatbot, llm_provider, retrieval_backend, target_coverage],
            outputs=[
                chatbot,
                technical_details,
                recommendation,
                diagnostics,
                evidence,
                validator,
                final_answer_metadata,
                paths,
                recommendation_report_json,
                recommendation_report_md,
                question,
            ],
        )
        run_button.click(**run_kwargs)
        question.submit(**run_kwargs)
    return demo


def _resolve_dataset(uploaded_file: Any, dataset_path: str) -> Path | None:
    source = _uploaded_source_path(uploaded_file)
    if source is not None:
        uploads_dir = get_settings().data_dir / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        target = uploads_dir / source.name
        shutil.copyfile(source, target)
        return target
    normalized_path = _normalize_optional_text(dataset_path)
    if normalized_path:
        return Path(normalized_path).expanduser()
    return None


def _normalize_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned or None


def _uploaded_source_path(uploaded_file: Any) -> Path | None:
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, Path):
        return uploaded_file
    if isinstance(uploaded_file, str):
        return Path(uploaded_file)
    if isinstance(uploaded_file, dict):
        candidate = uploaded_file.get("path") or uploaded_file.get("name")
        return Path(candidate) if candidate else None
    candidate = getattr(uploaded_file, "name", None)
    if candidate:
        return Path(candidate)
    return Path(str(uploaded_file))


def _artifact_download_path(paths: dict[str, Any], key: str) -> str | None:
    path = paths.get(key)
    if not path:
        return None
    candidate = Path(path)
    return str(candidate) if candidate.exists() else None


def _render_technical_details(result: dict[str, Any]) -> str:
    metadata = result.get("final_answer_metadata", {})
    diagnostics = result.get("diagnostics", {})
    evidence = result.get("evidence", {})
    validator = result.get("validator_report", {})
    retrieval = diagnostics.get("retrieval_backend", {})
    paths = result.get("paths", {})
    source_ids = evidence.get("source_ids", [])
    used_model = metadata.get("used_model") or "not recorded"
    answer_source = _answer_source_label(metadata.get("final_answer_source"))
    validation_status = _answer_validation_label(metadata.get("answer_validation_status"), metadata.get("llm_attempt_count", 0))
    lines = [
        "### Technical details",
        f"- LLM mode requested: `{metadata.get('generation_mode', DEFAULT_LLM_PROVIDER)}`",
        f"- Model requested: `{metadata.get('requested_model') or 'not recorded'}`",
        f"- Model used: `{used_model}`",
        f"- Answer source: `{answer_source}`",
        f"- Answer validation: `{validation_status}`",
        f"- LLM attempts: `{metadata.get('llm_attempt_count', 0)}`",
        f"- Retrieval requested: `{retrieval.get('requested_backend', 'unknown')}`",
        f"- Retrieval used: `{retrieval.get('used_backend', 'unknown')}`",
        f"- Retrieval fallback: `{retrieval.get('fallback_used', False)}`",
        f"- Validator approved: `{validator.get('approved', False)}`",
        f"- Evidence source count: `{len(source_ids)}`",
    ]
    if metadata.get("user_visible_message"):
        lines.append(f"- User-visible status: `{metadata['user_visible_message']}`")
    if retrieval.get("fallback_reason"):
        lines.append(f"- Retrieval fallback reason: `{retrieval['fallback_reason']}`")
    if source_ids:
        lines.append(f"- Source IDs: `{', '.join(source_ids[:8])}`")
    lines.extend(
        [
            "",
            "### Artifacts",
            f"- JSON report: `{paths.get('model_recommendation_report_json', '')}`",
            f"- Markdown report: `{paths.get('model_recommendation_report_md', '')}`",
            f"- Final answer: `{paths.get('final_natural_language_answer', '')}`",
            f"- Validator report: `{paths.get('validator_report', '')}`",
            f"- Evidence payload: `{paths.get('evidence', '')}`",
        ]
    )
    return "\n".join(lines)


def _answer_source_label(value: str | None) -> str:
    labels = {
        "llm_validated": "Validated local LLM answer",
        "llm_failed_validation": "LLM answer could not be safely validated",
        "provider_unavailable": "LLM provider unavailable",
        "workflow_not_ready": "Workflow needs clarification",
        "deterministic_test_mode": "Deterministic test mode",
    }
    return labels.get(value or "", "not recorded")


def _answer_validation_label(value: str | None, attempt_count: int) -> str:
    if value == "llm_draft_accepted":
        return "LLM draft accepted"
    if value == "llm_repair_loop_accepted":
        return f"LLM repair loop accepted after {attempt_count} attempts"
    if value == "llm_failed_validation":
        return "LLM answer failed validation"
    if value == "provider_unavailable":
        return "LLM provider unavailable"
    if value == "workflow_not_ready":
        return "Workflow needs clarification"
    if value == "deterministic_test_mode":
        return "Deterministic test mode"
    return "not recorded"


if __name__ == "__main__":
    build_app().launch(css=APP_CSS)
