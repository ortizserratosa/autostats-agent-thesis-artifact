# scikit-survival Documentation

Source type: official documentation.

Use in AutoStats-Agent: supports survival-analysis objective recognition and future demos.

Key curated points:

- Survival analysis requires both time/duration information and event/censoring indicators.
- Censored observations cannot be treated as ordinary complete regression labels.
- Cox models, survival forests, and survival metrics use data structures that preserve censoring information.
- Evaluation commonly uses concordance and time-dependent metrics rather than ordinary RMSE.
- Survival workflows need proportional hazards checks or model-specific assumptions.

AutoStats rule support: require duration and event columns before running survival workflows.
