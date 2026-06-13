"""Regression diagnostics for the synthetic MVP workflow."""

from __future__ import annotations

from pathlib import Path


def compute_design_matrix_diagnostics(
    x_design,
    y,
    feature_names: list[str],
    *,
    vif_matrix=None,
    vif_feature_names: list[str] | None = None,
) -> dict:
    import numpy as np
    import pandas as pd
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import het_breuschpagan
    from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

    design = np.asarray(x_design, dtype=float)
    if design.ndim == 1:
        design = design.reshape(-1, 1)
    if design.shape[1] == 0:
        raise ValueError("Design matrix must include at least one feature.")

    y_array = np.asarray(y, dtype=float)
    x_const = sm.add_constant(design, has_constant="add")
    ols = sm.OLS(y_array, x_const).fit()
    robust = ols.get_robustcov_results(cov_type="HC3")

    bp_stat, bp_pvalue, _, _ = het_breuschpagan(ols.resid, x_const)
    influence = OLSInfluence(ols)
    cooks = influence.cooks_distance[0]
    leverage = influence.hat_matrix_diag
    cooks_threshold = 4 / len(y_array)
    leverage_threshold = 2 * x_const.shape[1] / len(y_array)

    vif_input = np.asarray(vif_matrix if vif_matrix is not None else design, dtype=float)
    if vif_input.ndim == 1:
        vif_input = vif_input.reshape(-1, 1)
    vif_labels = list(vif_feature_names or feature_names)
    vif_rows = []
    for index, label in enumerate(vif_labels[: vif_input.shape[1]]):
        if vif_input.shape[1] == 1:
            value = 1.0
        else:
            try:
                value = variance_inflation_factor(vif_input, index)
            except Exception:
                value = 1e12
        if not np.isfinite(value):
            value = 1e12
        vif_rows.append({"feature": label, "vif": float(value)})
    vif_frame = pd.DataFrame(vif_rows).sort_values("vif", ascending=False)

    correlation_matrix = pd.DataFrame(vif_input, columns=vif_labels[: vif_input.shape[1]]).corr()
    if correlation_matrix.shape[0] > 1:
        upper = correlation_matrix.abs().where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
        stacked = upper.stack()
        max_pair = stacked.idxmax()
        max_pair_corr = float(stacked.max())
        max_pair_list = list(max_pair)
    else:
        max_pair_corr = 0.0
        max_pair_list = []

    return {
        "n_observations": int(len(y_array)),
        "features": list(feature_names),
        "max_vif": float(vif_frame["vif"].max()) if not vif_frame.empty else 1.0,
        "vif": vif_frame.to_dict(orient="records"),
        "condition_number": float(ols.condition_number),
        "breusch_pagan_statistic": float(bp_stat),
        "breusch_pagan_pvalue": float(bp_pvalue),
        "heteroscedasticity_detected": bool(bp_pvalue < 0.05),
        "max_abs_pairwise_correlation": max_pair_corr,
        "max_abs_pairwise_correlation_pair": max_pair_list,
        "max_cooks_distance": float(cooks.max()),
        "cooks_threshold": float(cooks_threshold),
        "high_influence_count": int((cooks > cooks_threshold).sum()),
        "max_leverage": float(leverage.max()),
        "leverage_threshold": float(leverage_threshold),
        "high_leverage_count": int((leverage > leverage_threshold).sum()),
        "ols_r_squared": float(ols.rsquared),
        "ols_adj_r_squared": float(ols.rsquared_adj),
        "largest_classical_pvalue": float(max(ols.pvalues)),
        "largest_hc3_pvalue": float(max(robust.pvalues)),
        "hc3_required": bool(bp_pvalue < 0.05),
        "diagnostic_feature_space": "numeric_only" if vif_matrix is not None else "design_matrix",
    }


def compute_regression_diagnostics(df, feature_names: list[str], target_name: str, reports_dir: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns
    import statsmodels.api as sm

    x = df[feature_names]
    y = df[target_name]
    x_const = sm.add_constant(x, has_constant="add")
    ols = sm.OLS(y, x_const).fit()
    corr = x.corr()
    corr_path = reports_dir / "synthetic_correlation_matrix.csv"
    corr.to_csv(corr_path)
    heatmap_path = reports_dir / "synthetic_correlation_heatmap.png"
    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, vmin=-1, vmax=1, cmap="vlag", annot=True, fmt=".2f")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=150)
    plt.close()

    residual_path = reports_dir / "synthetic_residuals_vs_fitted.png"
    plt.figure(figsize=(7, 5))
    plt.scatter(ols.fittedvalues, ols.resid, alpha=0.65, s=24)
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("Fitted values")
    plt.ylabel("Residuals")
    plt.tight_layout()
    plt.savefig(residual_path, dpi=150)
    plt.close()

    diagnostics = compute_design_matrix_diagnostics(
        x.values,
        y.to_numpy(),
        feature_names,
        vif_matrix=x.values,
        vif_feature_names=feature_names,
    )
    diagnostics.update(
        {
            "correlation_matrix_path": str(corr_path),
            "correlation_heatmap_path": str(heatmap_path),
            "residual_plot_path": str(residual_path),
        }
    )
    return diagnostics


def scan_for_leakage(df, target_name: str, threshold: float = 0.9995) -> list[str]:
    numeric = df.select_dtypes(include="number")
    correlations = numeric.corr()[target_name].abs().drop(labels=[target_name])
    candidates = []
    for column, value in correlations.items():
        lower_name = column.lower()
        if "leak" in lower_name or "target" in lower_name or value >= threshold:
            candidates.append(column)
    return sorted(set(candidates))
