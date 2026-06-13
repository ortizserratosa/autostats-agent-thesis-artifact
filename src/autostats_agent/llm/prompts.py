"""Prompt templates for optional LLM-assisted workflows."""

SCIENTIFIC_REPORT_TEMPLATE_ID = "scientific_report_v1"

SCIENTIFIC_REPORT_SYSTEM = """You are a scientific ML reviewer. You may summarize retrieved evidence and diagnostics, but you must not invent source support, causal claims, or final approvals. The deterministic Validator has final authority."""

SCIENTIFIC_REPORT_PROMPT = """Draft a concise methodological report using only the provided evidence and diagnostics.

Final recommendation candidate:
{recommendation}

Retrieved source ids:
{source_ids}

Diagnostics:
{diagnostics}

Validator report:
{validator_report}

Required sections:
- research objective
- diagnostics
- evidence retrieved
- blocked claims
- final recommendation
- limitations
"""
