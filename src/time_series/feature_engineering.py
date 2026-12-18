"""Leakage-free feature engineering for supervised time-series forecasting."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from config.config import LAG_PERIODS, ROLLING_WINDOWS, TARGET_COLUMN


def create_lag_features(
    series: pd.Series,
    lags: Sequence[int] = LAG_PERIODS,
) -> pd.DataFrame:
    """Create lagged observation columns ``lag_<k>`` using past values only.

    Parameters
    ----------
    series : pd.Series
        Target time series ordered chronologically.
    lags : Sequence[int]
        Positive integer lag offsets (e.g., 1, 2, 3, 6, 12).

    Returns
    -------
    pd.DataFrame
        DataFrame indexed like ``series`` containing ``lag_<k>`` columns.
    """
    lag_df = pd.DataFrame(index=series.index)
    for lag in lags:
        if lag <= 0:
            raise ValueError(f"Lag offsets must be positive integers; got {lag}.")
        lag_df[f"lag_{lag}"] = series.shift(lag)
    return lag_df


def create_rolling_features(
    series: pd.Series,
    windows: Sequence[int] = ROLLING_WINDOWS,
) -> pd.DataFrame:
    """Create shifted rolling mean and standard deviation features.

    Critically, ``series.shift(1)`` is applied BEFORE ``.rolling(window)`` so
    the target value at time ``t`` is never included in its own predictors
    (preventing look-ahead bias).
    """
    rolling_df = pd.DataFrame(index=series.index)
    shifted = series.shift(1)
    for window in windows:
        if window <= 1:
            raise ValueError(
                f"Rolling window size must be > 1 for std calculation; got {window}."
            )
        roller = shifted.rolling(window=window)
        rolling_df[f"rolling_mean_{window}"] = roller.mean()
        rolling_df[f"rolling_std_{window}"] = roller.std()
    return rolling_df


def create_calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Extract calendar features (``month``, ``year``) from a DatetimeIndex."""
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("create_calendar_features requires a pd.DatetimeIndex.")
    return pd.DataFrame(
        {
            "month": index.month,
            "year": index.year,
        },
        index=index,
    )


def build_supervised_dataset(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    lags: Sequence[int] = LAG_PERIODS,
    windows: Sequence[int] = ROLLING_WINDOWS,
    dropna: bool = True,
) -> pd.DataFrame:
    """Transform a univariate time series into a supervised ML feature table.

    Parameters
    ----------
    df : pd.DataFrame
        Chronologically sorted DataFrame with a ``DatetimeIndex``.
    target_col : str
        Name of the target column (default ``"Passengers"``).
    lags : Sequence[int]
        Lag offsets to generate.
    windows : Sequence[int]
        Rolling window widths to generate.
    dropna : bool
        If ``True``, drops initial rows containing NaN values introduced by
        lagging and rolling operations.

    Returns
    -------
    pd.DataFrame
        DataFrame containing ``target_col`` alongside lag, rolling, and calendar
        predictor columns.
    """
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()

    series = df[target_col]
    lag_df = create_lag_features(series, lags=lags)
    rolling_df = create_rolling_features(series, windows=windows)
    calendar_df = create_calendar_features(df.index)

    supervised = pd.concat(
        [df[[target_col]], lag_df, rolling_df, calendar_df],
        axis=1,
    )

    if dropna:
        supervised = supervised.dropna().copy()

    return supervised


def split_features_and_target(
    df_feat: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictor matrix ``X`` and target vector ``y``."""
    feature_cols = [col for col in df_feat.columns if col != target_col]
    return df_feat[feature_cols].copy(), df_feat[target_col].copy()
