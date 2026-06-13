# Model Knowledge Mapping

This directory connects evidence sources to model families and software ecosystems for the runtime ModelAdvisor milestone.

`source_to_model_family_map.yaml` is intentionally declarative. It does not make runtime recommendations by itself; it records which registered sources can support future recommendation rules, which objectives they apply to, and which Python/R software paths they document.

Tier meanings:

- Tier 1: core model families that should eventually support strong recommendation reports when diagnostics match.
- Tier 2: registered or cautiously supported families that may be recommended only with narrower language or future-work labels.
- Tier 3: out of scope for this corpus milestone.

Coverage is inspected with:

```bash
python scripts/inspect_model_documentation_coverage.py
```

The script writes `reports/model_documentation_coverage.json` and `reports/model_documentation_coverage.md`.
