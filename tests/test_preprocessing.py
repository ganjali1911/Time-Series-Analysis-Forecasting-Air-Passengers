"""Unit tests for preprocessing, transformations, and chronological splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from time_series.feature_engineering import build_supervised_dataset
from time_series.preprocessing import (
    apply_differencing,
    apply_log_transform,
    chronological_train_test_split,
    handle_missing_values,
    invert_log_transform,
    prepare_modeling_datasets,
)


def _make_monthly_df(n_months: int = 36) -> pd.DataFrame:
    dates = pd.date_range("1950-01-01", periods=n_months, freq="MS")
    values = np.linspace(100, 200, n_months)
    return pd.DataFrame({"Passengers": values}, index=dates)


def test_handle_missing_values_ffill_and_drop() -> None:
    """Forward-fill uses only prior observations; drop removes NaN rows."""
    dates = pd.date_range("1950-01-01", periods=4, freq="MS")
    df = pd.DataFrame({"Passengers": [100.0, np.nan, 120.0, 130.0]}, index=dates)

    ffilled = handle_missing_values(df, method="ffill")
    assert ffilled.loc[dates[1], "Passengers"] == 100.0

    dropped = handle_missing_values(df, method="drop")
    assert len(dropped) == 3


def test_log_transform_and_inverse_roundtrip() -> None:
    """Log transformation and exponentiation should round-trip accurately."""
    s = pd.Series([100.0, 250.0, 400.0], name="Passengers")
    log_s = apply_log_transform(s)
    restored = invert_log_transform(log_s)
    np.testing.assert_allclose(restored.values, s.values, rtol=1e-10)


def test_log_transform_rejects_non_positive() -> None:
    """Zero or negative values cannot be log-transformed."""
    with pytest.raises(ValueError, match="strictly positive"):
        apply_log_transform(pd.Series([10.0, 0.0, 20.0]))


def test_apply_differencing_first_order() -> None:
    """First-order differencing computes y_t - y_{t-1}."""
    s = pd.Series([10.0, 13.0, 18.0, 15.0])
    diff = apply_differencing(s, order=1)
    assert pd.isna(diff.iloc[0])
    np.testing.assert_allclose(diff.dropna().values, [3.0, 5.0, -3.0])


def test_chronological_split_has_no_overlap() -> None:
    """Train dates must be strictly earlier than all test dates."""
    df = _make_monthly_df(36)
    train, test = chronological_train_test_split(df, test_start_date="1952-01-01")

    assert len(train) == 24
    assert len(test) == 12
    assert train.index.max() < test.index.min()
    assert test.index.min() == pd.Timestamp("1952-01-01")


def test_prepare_modeling_datasets_aligns_test_dates() -> None:
    """Raw series and supervised features must share identical test timestamps."""
    df = _make_monthly_df(48)
    df_feat = build_supervised_dataset(df)
    splits = prepare_modeling_datasets(df, df_feat, test_start_date="1953-01-01")

    assert splits["test_raw"].index.equals(splits["test_features"].index)
    assert splits["test_log"].index.equals(splits["test_raw"].index)
