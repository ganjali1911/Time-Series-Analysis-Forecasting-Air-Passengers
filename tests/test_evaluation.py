"""Unit tests for MAE, RMSE, and model comparison evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from time_series.evaluation import (
    build_comparison_table,
    calculate_mae,
    calculate_rmse,
    evaluate_forecast,
)


def test_calculate_mae_and_rmse_exact_values() -> None:
    """Verify MAE and RMSE against hand-calculated reference values."""
    y_true = np.array([100.0, 200.0, 300.0])
    y_pred = np.array([110.0, 180.0, 310.0])
    # Errors: +10, -20, +10 -> |e| = [10, 20, 10] -> MAE = 40/3
    # Squared errors: [100, 400, 100] -> MSE = 200 -> RMSE = sqrt(200)
    assert calculate_mae(y_true, y_pred) == pytest.approx(40.0 / 3.0)
    assert calculate_rmse(y_true, y_pred) == pytest.approx(np.sqrt(200.0))


def test_metric_shape_mismatch_raises() -> None:
    """Mismatched prediction and target lengths must raise ValueError."""
    with pytest.raises(ValueError, match="Shape mismatch"):
        calculate_mae(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="Shape mismatch"):
        calculate_rmse(np.array([1.0, 2.0]), np.array([1.0]))


def test_evaluate_forecast_and_comparison_table() -> None:
    """evaluate_forecast must enforce aligned dates and build a tidy summary table."""
    idx = pd.date_range("1959-01-01", periods=3, freq="MS")
    y_true = pd.Series([350.0, 340.0, 400.0], index=idx)
    y_pred = pd.Series([355.0, 335.0, 410.0], index=idx)

    entry = evaluate_forecast(y_true, y_pred, model_name="SARIMA", strategy="Multi-Step")
    table = build_comparison_table([entry])

    assert list(table.columns) == [
        "Model",
        "Forecasting_Strategy",
        "Horizon_Months",
        "MAE",
        "RMSE",
    ]
    assert table.loc[0, "MAE"] == pytest.approx((5.0 + 5.0 + 10.0) / 3.0)


def test_evaluate_forecast_rejects_index_mismatch() -> None:
    """Evaluating predictions with unaligned timestamps must raise ValueError."""
    idx1 = pd.date_range("1959-01-01", periods=2, freq="MS")
    idx2 = pd.date_range("1959-02-01", periods=2, freq="MS")
    with pytest.raises(ValueError, match="Index mismatch"):
        evaluate_forecast(
            pd.Series([100.0, 110.0], index=idx1),
            pd.Series([100.0, 110.0], index=idx2),
            model_name="XGBoost",
            strategy="One-Step",
        )
