# lifelines Documentation - Curated Local Notes

Source ID: `lifelines_docs`
Source URL: https://lifelines.readthedocs.io/en/latest/
Evidence status: ingested_text

Survival analysis is appropriate when outcomes are time-to-event and observations may be right-censored. Standard regression on observed event times is not valid when censoring is present because censored observations do not reveal the true event time.

Implementation rule: define the duration variable, event indicator, censoring summary, and survival-specific metrics. For Cox proportional hazards models, check proportional hazards assumptions and avoid claiming time-constant hazard ratios when diagnostics do not support them.

Software rule: in Python, lifelines can fit Kaplan-Meier estimates, Cox proportional hazards models, and related survival workflows. For machine-learning survival models, compare against scikit-survival and survival-specific metrics.
