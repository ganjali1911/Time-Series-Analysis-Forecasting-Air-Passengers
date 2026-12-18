"""Stationarity testing utilities using the Augmented Dickey-Fuller (ADF) test."""

from __future__ import annotations

import pandas as pd
from statsmodels.tsa.stattools import adfuller

from time_series.preprocessing import apply_differencing, apply_log_transform


def run_adf_test(
    series: pd.Series,
    label: str = "Series",
    significance_level: float = 0.05,
) -> dict[str, object]:
    """Run the Augmented Dickey-Fuller test and return interpretable metrics.

    Parameters
    ----------
    series : pd.Series
        One-dimensional time series (NaNs are dropped prior to testing).
    label : str
        Human-readable label describing the series variant tested.
    significance_level : float
        Alpha threshold for rejecting the unit-root null hypothesis (default 0.05).

    Returns
    -------
    dict[str, object]
        Dictionary containing ADF statistic, p-value, lag order, observation count,
        critical values, boolean stationarity decision, and plain-text interpretation.
    """
    clean_series = series.dropna()
    if len(clean_series) < 10:
        raise ValueError(
            f"Series '{label}' has too few non-null observations ({len(clean_series)}) "
            "for a reliable ADF test."
        )

    try:
        adf_stat, p_value, used_lag, n_obs, critical_values, _ = adfuller(
            clean_series, autolag="AIC", result_object=False
        )
    except TypeError:
        adf_stat, p_value, used_lag, n_obs, critical_values, _ = adfuller(
            clean_series, autolag="AIC"
        )
    is_stationary = bool(p_value < significance_level)

    if is_stationary:
        interpretation = (
            f"Stationary at alpha={significance_level:.2f} "
            f"(p={p_value:.4f} < {significance_level:.2f}; reject H0 of unit root)."
        )
    else:
        interpretation = (
            f"Non-stationary at alpha={significance_level:.2f} "
            f"(p={p_value:.4f} >= {significance_level:.2f}; fail to reject H0 of unit root)."
        )

    return {
        "label": label,
        "adf_statistic": float(adf_stat),
        "p_value": float(p_value),
        "used_lag": int(used_lag),
        "n_obs": int(n_obs),
        "critical_values": {k: float(v) for k, v in critical_values.items()},
        "is_stationary": is_stationary,
        "interpretation": interpretation,
    }


def format_adf_report(result: dict[str, object]) -> str:
    """Format an ADF test result dictionary into a readable multi-line report."""
    crit = result["critical_values"]
    lines = [
        f"ADF Test on: {result['label']}",
        f"  ADF Statistic : {result['adf_statistic']:.4f}",
        f"  p-value       : {result['p_value']:.4f}",
        f"  Lags Used     : {result['used_lag']} (n={result['n_obs']})",
        "  Critical Values:",
    ]
    for level, val in crit.items():
        lines.append(f"    {level}: {val:.4f}")
    lines.append(f"  Conclusion    : {result['interpretation']}")
    return "\n".join(lines)


def compare_stationarity_transformations(
    series: pd.Series,
    seasonal_period: int = 12,
) -> pd.DataFrame:
    """Run ADF tests across original, log, and differenced series variants."""
    log_series = apply_log_transform(series)
    log_diff_1 = apply_differencing(log_series, order=1)
    log_diff_1_seasonal = apply_differencing(
        log_series, order=1, seasonal_period=seasonal_period
    )

    candidates = [
        ("Original Series", series),
        ("Log-Transformed Series", log_series),
        ("Log + 1st Difference", log_diff_1),
        (f"Log + 1st + Seasonal (m={seasonal_period}) Difference", log_diff_1_seasonal),
    ]

    rows = []
    for label, s in candidates:
        res = run_adf_test(s, label=label)
        rows.append(
            {
                "Series": res["label"],
                "ADF_Statistic": res["adf_statistic"],
                "p_value": res["p_value"],
                "Critical_5pct": res["critical_values"]["5%"],
                "Stationary_5pct": res["is_stationary"],
                "Observations": res["n_obs"],
            }
        )

    return pd.DataFrame(rows)
