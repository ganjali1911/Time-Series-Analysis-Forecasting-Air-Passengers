"""Forecasting routines supporting both multi-step and one-step-ahead strategies."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAXResultsWrapper
from xgboost import XGBRegressor

from config.config import LAG_PERIODS, ROLLING_WINDOWS
from time_series.preprocessing import invert_log_transform


def forecast_sarima_multistep(
    sarima_result: SARIMAXResultsWrapper,
    test_index: pd.DatetimeIndex,
) -> pd.Series:
    """Generate a fixed-origin multi-step SARIMA forecast over ``test_index``.

    No test-period actuals are observed; all steps are forecasted solely from
    the fitted training state and inverted back from log scale.
    """
    forecast_log = sarima_result.forecast(steps=len(test_index))
    forecast_values = invert_log_transform(np.asarray(forecast_log))
    return pd.Series(forecast_values, index=test_index, name="SARIMA_MultiStep")


def forecast_sarima_onestep(
    sarima_result: SARIMAXResultsWrapper,
    full_log_series: pd.Series,
    test_index: pd.DatetimeIndex,
) -> pd.Series:
    """Generate rolling one-step-ahead SARIMA predictions without refitting.

    Applies the already-trained SARIMA parameters across ``full_log_series``
    and extracts the one-step-ahead filtered predictions (``dynamic=False``)
    over ``test_index`` so SARIMA can be compared fairly against one-step-ahead
    lagged ML models.
    """
    filtered_result = sarima_result.apply(full_log_series)
    prediction = filtered_result.get_prediction(
        start=test_index[0],
        end=test_index[-1],
        dynamic=False,
    )
    pred_values = invert_log_transform(prediction.predicted_mean.loc[test_index])
    return pd.Series(pred_values.values, index=test_index, name="SARIMA_OneStep")


def forecast_xgboost_onestep(
    xgb_model: XGBRegressor,
    X_test: pd.DataFrame,
) -> pd.Series:
    """Generate one-step-ahead XGBoost predictions using actual prior-month lags."""
    preds = xgb_model.predict(X_test)
    return pd.Series(preds, index=X_test.index, name="XGBoost_OneStep")


def forecast_xgboost_recursive(
    xgb_model: XGBRegressor,
    train_history: pd.Series,
    test_index: pd.DatetimeIndex,
    feature_columns: Sequence[str] | None = None,
    lags: Sequence[int] = LAG_PERIODS,
    windows: Sequence[int] = ROLLING_WINDOWS,
) -> pd.Series:
    """Generate a fixed-origin multi-step XGBoost forecast via recursive feeding.

    Starting strictly from ``train_history`` (no test observations allowed),
    predicts one month at a time and appends each prediction to the working
    history to compute lags and rolling statistics for subsequent months.
    """
    max_required = max(max(lags), max(windows))
    if len(train_history) < max_required:
        raise ValueError(
            f"train_history needs at least {max_required} observations; "
            f"got {len(train_history)}."
        )

    history = train_history.copy().astype(float)
    predictions: list[float] = []

    for timestamp in test_index:
        row: dict[str, float | int] = {}
        for lag in lags:
            row[f"lag_{lag}"] = float(history.iloc[-lag])

        for window in windows:
            recent = history.iloc[-window:]
            row[f"rolling_mean_{window}"] = float(recent.mean())
            row[f"rolling_std_{window}"] = float(recent.std(ddof=1))

        row["month"] = int(timestamp.month)
        row["year"] = int(timestamp.year)

        ordered_cols = list(feature_columns) if feature_columns is not None else list(row.keys())
        X_step = pd.DataFrame([[row[col] for col in ordered_cols]], columns=ordered_cols)
        y_hat = float(xgb_model.predict(X_step)[0])
        predictions.append(y_hat)
        history.loc[timestamp] = y_hat

    return pd.Series(predictions, index=test_index, name="XGBoost_MultiStep")
