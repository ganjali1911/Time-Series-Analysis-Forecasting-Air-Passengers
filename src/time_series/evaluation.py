"""Evaluation metrics and model comparison tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_mae(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Compute Mean Absolute Error (MAE) in original target units."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}.")
    if y_t.size == 0:
        raise ValueError("Cannot compute MAE on empty arrays.")
    return float(mean_absolute_error(y_t, y_p))


def calculate_rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Compute Root Mean Squared Error (RMSE) in original target units."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}.")
    if y_t.size == 0:
        raise ValueError("Cannot compute RMSE on empty arrays.")
    return float(np.sqrt(mean_squared_error(y_t, y_p)))


def evaluate_forecast(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str,
    strategy: str,
) -> dict[str, object]:
    """Evaluate a forecast Series against ground truth and tag its horizon strategy."""
    if not y_true.index.equals(y_pred.index):
        raise ValueError(
            f"Index mismatch between y_true and y_pred for {model_name} ({strategy})."
        )

    return {
        "Model": model_name,
        "Forecasting_Strategy": strategy,
        "Horizon_Months": len(y_true),
        "MAE": calculate_mae(y_true, y_pred),
        "RMSE": calculate_rmse(y_true, y_pred),
    }


def build_comparison_table(evaluations: list[dict[str, object]]) -> pd.DataFrame:
    """Convert evaluation dictionaries into a clean comparison DataFrame."""
    return pd.DataFrame(evaluations)
