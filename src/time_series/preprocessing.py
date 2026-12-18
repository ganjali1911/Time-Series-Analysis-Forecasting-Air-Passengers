"""Preprocessing, transformations, and chronological train/test splitting."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
import pandas as pd

from config.config import SEASONAL_PERIOD, TARGET_COLUMN, TEST_START_DATE

DataT = TypeVar("DataT", pd.DataFrame, pd.Series)


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Return missing-value counts per column in ``df``."""
    return df.isna().sum()


def handle_missing_values(
    df: pd.DataFrame,
    method: str = "ffill",
) -> pd.DataFrame:
    """Handle missing values in a chronologically ordered DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Time-indexed DataFrame sorted chronologically.
    method : str
        Strategy to resolve missing entries:
        - ``"ffill"``: forward-fill using only prior observations (avoids leakage),
          dropping any leading NaNs if present.
        - ``"interpolate"``: time-aware linear interpolation.
        - ``"drop"``: drop rows containing missing values.

    Returns
    -------
    pd.DataFrame
        Cleaned copy of the DataFrame.
    """
    cleaned = df.copy()
    if not cleaned.isna().any().any():
        return cleaned

    if method == "ffill":
        cleaned = cleaned.ffill().dropna()
    elif method == "interpolate":
        cleaned = cleaned.interpolate(method="time").dropna()
    elif method == "drop":
        cleaned = cleaned.dropna()
    else:
        raise ValueError(
            f"Unsupported missing-value method '{method}'. "
            "Choose from 'ffill', 'interpolate', or 'drop'."
        )
    return cleaned


def apply_log_transform(series: pd.Series) -> pd.Series:
    """Apply natural logarithm transformation to stabilize variance.

    Parameters
    ----------
    series : pd.Series
        Strictly positive numeric time series.

    Returns
    -------
    pd.Series
        Log-transformed series preserving the original index.
    """
    if (series <= 0).any():
        raise ValueError(
            "Log transformation requires strictly positive values (> 0)."
        )
    transformed = np.log(series)
    transformed.name = f"log_{series.name}" if series.name else "log_series"
    return transformed


def invert_log_transform(values: pd.Series | np.ndarray) -> pd.Series | np.ndarray:
    """Invert a natural logarithm transformation via exponentiation."""
    return np.exp(values)


def apply_differencing(
    series: pd.Series,
    order: int = 1,
    seasonal_period: int | None = None,
) -> pd.Series:
    """Apply non-seasonal and optional seasonal differencing to remove trends.

    Parameters
    ----------
    series : pd.Series
        Input time series.
    order : int
        Number of first-order differences (default 1). Must be >= 0.
    seasonal_period : int | None
        Optional seasonal lag period (e.g., 12 for monthly seasonality).

    Returns
    -------
    pd.Series
        Differenced series with initial NaN values retained for alignment
        (call ``.dropna()`` before statistical tests).
    """
    if order < 0:
        raise ValueError("Differencing order must be non-negative.")

    diff_series = series.copy()
    for _ in range(order):
        diff_series = diff_series.diff(1)

    if seasonal_period is not None:
        if seasonal_period <= 0:
            raise ValueError("seasonal_period must be a positive integer.")
        diff_series = diff_series.diff(seasonal_period)

    return diff_series


def chronological_train_test_split(
    data: DataT,
    test_start_date: str | pd.Timestamp = TEST_START_DATE,
) -> tuple[DataT, DataT]:
    """Split a time-indexed DataFrame or Series strictly by chronological cutoff.

    Observations strictly before ``test_start_date`` belong to ``train``;
    observations on or after ``test_start_date`` belong to ``test``.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Time-series object with a sorted ``DatetimeIndex``.
    test_start_date : str | pd.Timestamp
        Inclusive start timestamp for the test period.

    Returns
    -------
    tuple[DataT, DataT]
        ``(train, test)`` subsets with non-overlapping chronological indices.
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("chronological_train_test_split requires a DatetimeIndex.")

    if not data.index.is_monotonic_increasing:
        data = data.sort_index()

    cutoff = pd.Timestamp(test_start_date)
    train = data.loc[data.index < cutoff].copy()
    test = data.loc[data.index >= cutoff].copy()

    if len(train) == 0 or len(test) == 0:
        raise ValueError(
            f"Chronological split at '{cutoff.date()}' produced an empty partition "
            f"(train={len(train)}, test={len(test)})."
        )

    return train, test


def prepare_modeling_datasets(
    df: pd.DataFrame,
    df_features: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    test_start_date: str | pd.Timestamp = TEST_START_DATE,
) -> dict[str, object]:
    """Create aligned train/test splits for both SARIMA and ML models.

    Both models are evaluated on the exact same test dates starting at
    ``test_start_date``, preventing index-offset mismatches caused by
    dropped lag rows.
    """
    log_series = apply_log_transform(df[target_col])
    train_raw, test_raw = chronological_train_test_split(df[target_col], test_start_date)
    train_log, test_log = chronological_train_test_split(log_series, test_start_date)
    train_feat, test_feat = chronological_train_test_split(df_features, test_start_date)

    if not test_raw.index.equals(test_feat.index):
        raise AssertionError(
            "Test period index mismatch between raw series and supervised features."
        )

    return {
        "train_raw": train_raw,
        "test_raw": test_raw,
        "train_log": train_log,
        "test_log": test_log,
        "train_features": train_feat,
        "test_features": test_feat,
        "full_log": log_series,
        "test_start_date": pd.Timestamp(test_start_date),
        "seasonal_period": SEASONAL_PERIOD,
    }
