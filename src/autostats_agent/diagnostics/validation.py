"""Validation metrics and model comparison helpers."""

from __future__ import annotations


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def cross_validated_rmse(model, x, y, cv) -> dict[str, float]:
    import numpy as np
    from sklearn.model_selection import cross_val_score

    scores = cross_val_score(model, x, y, cv=cv, scoring="neg_mean_squared_error")
    rmses = np.sqrt(-scores)
    return {
        "cv_rmse_mean": float(rmses.mean()),
        "cv_rmse_std": float(rmses.std(ddof=1)) if len(rmses) > 1 else 0.0,
    }


def summarize_model_metrics(train_metrics: dict, test_metrics: dict, cv_metrics: dict) -> dict:
    train_rmse = train_metrics["rmse"]
    test_rmse = test_metrics["rmse"]
    gap = (test_rmse - train_rmse) / test_rmse if test_rmse else 0.0
    return {
        "train_rmse": train_rmse,
        "train_mae": train_metrics["mae"],
        "train_r2": train_metrics["r2"],
        "test_rmse": test_rmse,
        "test_mae": test_metrics["mae"],
        "test_r2": test_metrics["r2"],
        "generalization_gap": float(gap),
        **cv_metrics,
    }
