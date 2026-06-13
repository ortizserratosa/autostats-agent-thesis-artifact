# Objective-Dependent Recommendation Demo

## prediction

- Primary objective: `prediction`
- Status: `approved`
- Model/workflow: `ridge`
- Rationale: Use the Validator-approved synthetic-demo model; describe Ridge as conservative because RMSE improvement over OLS is marginal.
- Blocked claims: causal interpretation, test-set tuning, unstable OLS coefficient interpretation

## classical_inference

- Primary objective: `classical_inference`
- Status: `partially_allowed_with_caveats`
- Model/workflow: `OLS with HC3 robust covariance for limited inference`
- Rationale: Robust covariance is appropriate when heteroscedasticity is detected, but severe multicollinearity blocks stable individual coefficient interpretation.
- Blocked claims: stable individual coefficient interpretation, classical OLS p-values, causal effects

## interpretable_ml

- Primary objective: `interpretable_ml`
- Status: `candidate_only`
- Model/workflow: `regularized linear model or GAM candidate`
- Rationale: Ridge is stable but not fully interpretable for individual effects under collinearity; a GAM may help nonlinear effect visualization but needs validation and caveats.
- Blocked claims: causal feature effects, unqualified black-box importance

## conformal_prediction

- Primary objective: `conformal_prediction`
- Status: `blocked_until_interval_workflow_is_run`
- Model/workflow: `ridge plus split conformal wrapper`
- Rationale: Conformal prediction requires a separate calibration design, target coverage, empirical coverage, interval width, and exchangeability statement.
- Blocked claims: coverage guarantee without calibration split, conditional coverage without stronger method-specific evidence
