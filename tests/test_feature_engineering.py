"""Unit tests for lag, rolling, and calendar feature engineering and leakage prevention."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from time_series.feature_engineering import (
    build_supervised_dataset,
    create_calendar_features,
    create_lag_features,
    create_rolling_features,
    split_features_and_target,
)
from time_series.forecasting import forecast_xgboost_recursive
from time_series.model_training import train_xgboost_model


def _make_synthetic_df(n_months: int = 24) -> pd.DataFrame:
    dates = pd.date_range("1950-01-01", periods=n_months, freq="MS")
    values = np.arange(1, n_months + 1, dtype=float) * 10.0
    return pd.DataFrame({"Passengers": values}, index=dates)


def test_lag_features_match_exact_offsets() -> None:
    """Lag features must shift strictly backward without using current or future values."""
    df = _make_synthetic_df(15)
    lags = create_lag_features(df["Passengers"], lags=(1, 2, 12))

    assert pd.isna(lags.loc["1950-01-01", "lag_1"])
    assert lags.loc["1950-02-01", "lag_1"] == 10.0
    assert lags.loc["1950-03-01", "lag_2"] == 10.0
    assert lags.loc["1951-01-01", "lag_12"] == 10.0


def test_rolling_features_are_shifted_to_prevent_leakage() -> None:
    """Rolling statistics at time t must only aggregate t-1..t-w (never t)."""
    df = _make_synthetic_df(10)
    rolling = create_rolling_features(df["Passengers"], windows=(3,))

    # At index 3 (April 1950, value=40), 3-month shifted window is [10, 20, 30]
    apr = pd.Timestamp("1950-04-01")
    expected_mean = np.mean([10.0, 20.0, 30.0])
    expected_std = np.std([10.0, 20.0, 30.0], ddof=1)

    assert rolling.loc[apr, "rolling_mean_3"] == pytest.approx(expected_mean)
    assert rolling.loc[apr, "rolling_std_3"] == pytest.approx(expected_std)
    assert pd.isna(rolling.iloc[2]["rolling_mean_3"])


def test_calendar_features_extract_month_and_year() -> None:
    """Calendar features should extract integer month (1-12) and year."""
    dates = pd.date_range("1955-11-01", periods=3, freq="MS")
    cal = create_calendar_features(dates)

    assert list(cal["month"]) == [11, 12, 1]
    assert list(cal["year"]) == [1955, 1955, 1956]


def test_no_future_leakage_in_features_or_recursive_forecast() -> None:
    """Changing future observations must not alter past features or recursive predictions."""
    df_orig = _make_synthetic_df(30)
    df_perturbed = df_orig.copy()
    cutoff = pd.Timestamp("1952-01-01")
    # Drastically alter target values in the test period
    df_perturbed.loc[df_perturbed.index >= cutoff, "Passengers"] = 99999.0

    feat_orig = build_supervised_dataset(df_orig)
    feat_pert = build_supervised_dataset(df_perturbed)

    train_orig = feat_orig.loc[feat_orig.index < cutoff]
    train_pert = feat_pert.loc[feat_pert.index < cutoff]
    pd.testing.assert_frame_equal(train_orig, train_pert)

    # Recursive multi-step forecast depends strictly on train_history, not test actuals
    X_train, y_train = split_features_and_target(train_orig)
    model = train_xgboost_model(X_train, y_train, params={"n_estimators": 20})

    test_index = df_orig.loc[df_orig.index >= cutoff].index
    pred_orig = forecast_xgboost_recursive(
        model, df_orig.loc[df_orig.index < cutoff, "Passengers"], test_index, list(X_train.columns)
    )
    pred_pert = forecast_xgboost_recursive(
        model, df_perturbed.loc[df_perturbed.index < cutoff, "Passengers"], test_index, list(X_train.columns)
    )
    pd.testing.assert_series_equal(pred_orig, pred_pert)
