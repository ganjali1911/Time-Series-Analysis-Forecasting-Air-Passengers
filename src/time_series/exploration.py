"""Exploratory data analysis helpers for descriptive and seasonal summaries."""

from __future__ import annotations

import pandas as pd

from config.config import TARGET_COLUMN

MONTH_NAMES: tuple[str, ...] = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def compute_descriptive_stats(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> dict[str, float]:
    """Compute core summary statistics for the target time series."""
    series = df[target_col]
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "q25": float(series.quantile(0.25)),
        "median": float(series.median()),
        "q75": float(series.quantile(0.75)),
        "max": float(series.max()),
        "growth_ratio": float(series.iloc[-1] / series.iloc[0]),
    }


def compute_yearly_summary(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Aggregate monthly passenger counts into yearly statistics."""
    grouped = df.groupby(df.index.year)[target_col].agg(
        ["mean", "min", "max", "sum", "count"]
    )
    grouped.index.name = "Year"
    grouped = grouped.rename(
        columns={
            "mean": "Mean_Passengers",
            "min": "Min_Passengers",
            "max": "Max_Passengers",
            "sum": "Total_Passengers",
            "count": "Months",
        }
    )
    return grouped


def compute_monthly_seasonality(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Compute average and spread across calendar months (1..12)."""
    monthly = df.groupby(df.index.month)[target_col].agg(["mean", "std", "min", "max"])
    monthly.index.name = "Month_Num"
    monthly["Month_Name"] = [MONTH_NAMES[m - 1] for m in monthly.index]
    monthly = monthly[["Month_Name", "mean", "std", "min", "max"]].rename(
        columns={
            "mean": "Mean_Passengers",
            "std": "Std_Passengers",
            "min": "Min_Passengers",
            "max": "Max_Passengers",
        }
    )
    return monthly


def generate_eda_summary(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> dict[str, object]:
    """Produce a consolidated EDA summary dictionary."""
    yearly = compute_yearly_summary(df, target_col=target_col)
    monthly = compute_monthly_seasonality(df, target_col=target_col)
    stats = compute_descriptive_stats(df, target_col=target_col)

    peak_month_row = monthly.loc[monthly["Mean_Passengers"].idxmax()]
    trough_month_row = monthly.loc[monthly["Mean_Passengers"].idxmin()]

    return {
        "start_date": str(df.index.min().date()),
        "end_date": str(df.index.max().date()),
        "missing_values": int(df[target_col].isna().sum()),
        "stats": stats,
        "yearly_summary": yearly,
        "monthly_seasonality": monthly,
        "peak_month": str(peak_month_row["Month_Name"]),
        "peak_month_avg": float(peak_month_row["Mean_Passengers"]),
        "trough_month": str(trough_month_row["Month_Name"]),
        "trough_month_avg": float(trough_month_row["Mean_Passengers"]),
    }
