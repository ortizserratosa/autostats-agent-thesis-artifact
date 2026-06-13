# R survival Package Documentation - Curated Local Notes

Source ID: `r_survival_docs`
Source URL: https://cran.r-project.org/package=survival
Evidence status: ingested_text

The R `survival` package is a mature reference implementation for right-censored survival analysis. It supports Kaplan-Meier estimation, Cox proportional hazards models, survival objects, and diagnostic workflows.

Implementation rule: survival workflows must explicitly represent duration and event status. Censored observations should be handled by survival-specific estimators rather than treated as missing labels or ordinary observed times.

Software rule: for survival analysis in R, start with `survival`; consider `rms` for richer regression-modeling workflows and `flexsurv` for parametric survival models. Always align model choice with censoring structure and diagnostics.
