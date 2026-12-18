"""Seasonal decomposition helpers for trend, seasonal, and residual analysis."""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.seasonal import DecomposeResult, seasonal_decompose

from config.config import SEASONAL_PERIOD


def decompose_series(
    series: pd.Series,
    model: str = "multiplicative",
    period: int = SEASONAL_PERIOD,
) -> DecomposeResult:
    """Decompose a time series into observed, trend, seasonal, and residual components.

    Parameters
    ----------
    series : pd.Series
        Time series indexed chronologically.
    model : str
        ``"multiplicative"`` (default for Air Passengers, where seasonal amplitude
        scales with trend) or ``"additive"``.
    period : int
        Number of observations per seasonal cycle (12 for monthly data).

    Returns
    -------
    DecomposeResult
        Statsmodels decomposition result object.
    """
    if model not in {"additive", "multiplicative"}:
        raise ValueError("model must be 'additive' or 'multiplicative'.")
    if model == "multiplicative" and (series <= 0).any():
        raise ValueError(
            "Multiplicative decomposition requires strictly positive values."
        )
    if len(series.dropna()) < 2 * period:
        raise ValueError(
            f"Series must contain at least {2 * period} observations for period={period}."
        )

    return seasonal_decompose(series, model=model, period=period)


def summarize_decomposition(result: DecomposeResult) -> dict[str, float]:
    """Summarize component ranges and seasonal amplitude from a decomposition."""
    trend = result.trend.dropna()
    seasonal = result.seasonal.dropna()
    resid = result.resid.dropna()

    return {
        "trend_start": float(trend.iloc[0]),
        "trend_end": float(trend.iloc[-1]),
        "seasonal_min": float(seasonal.min()),
        "seasonal_max": float(seasonal.max()),
        "residual_mean": float(resid.mean()),
        "residual_std": float(resid.std()),
    }
