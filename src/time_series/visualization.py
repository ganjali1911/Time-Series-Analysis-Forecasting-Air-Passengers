"""Reusable publication-quality Matplotlib visualisations for time series analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import DecomposeResult

from config.config import COLOR_PALETTE, FIGURE_DPI, FIGURES_DIR, TARGET_COLUMN
from time_series.exploration import compute_monthly_seasonality, compute_yearly_summary


def _save_figure(fig: plt.Figure, save_path: Path | str | None, show: bool = False) -> None:
    """Save figure to disk if ``save_path`` is provided, and manage display/closing."""
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def _format_date_axis(ax: plt.Axes) -> None:
    """Apply clean year-based date ticks on time series axes."""
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def plot_original_series(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    save_path: Path | str | None = FIGURES_DIR / "01_original_time_series.png",
    show: bool = False,
) -> plt.Figure:
    """Plot the monthly Air Passengers time series (1949-1960)."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(df.index, df[target_col], color=COLOR_PALETTE["primary"], linewidth=1.8)
    ax.set_title("Monthly International Airline Passengers (1949–1960)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date (Year)")
    ax.set_ylabel("Passengers (Thousands)")
    _format_date_axis(ax)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_passenger_distribution(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    save_path: Path | str | None = FIGURES_DIR / "02_passenger_distribution.png",
    show: bool = False,
) -> plt.Figure:
    """Plot a histogram of monthly passenger counts."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(df[target_col], bins=20, color=COLOR_PALETTE["secondary"], edgecolor="white", alpha=0.9)
    mean_val = df[target_col].mean()
    median_val = df[target_col].median()
    ax.axvline(mean_val, color=COLOR_PALETTE["danger"], linestyle="--", linewidth=1.5, label=f"Mean ({mean_val:.1f})")
    ax.axvline(median_val, color=COLOR_PALETTE["accent"], linestyle=":", linewidth=1.8, label=f"Median ({median_val:.1f})")
    ax.set_title("Distribution of Monthly Passenger Counts (1949–1960)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Passengers (Thousands)")
    ax.set_ylabel("Frequency (Months)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_yearly_average(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    save_path: Path | str | None = FIGURES_DIR / "03_yearly_average_passengers.png",
    show: bool = False,
) -> plt.Figure:
    """Plot annual average passenger volume across years."""
    yearly = compute_yearly_summary(df, target_col=target_col)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.bar(yearly.index.astype(str), yearly["Mean_Passengers"], color=COLOR_PALETTE["accent"], edgecolor="white")
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 5, f"{height:.0f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_title("Average Monthly Passengers by Year (1949–1960)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Passengers (Thousands)")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_monthly_seasonality(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
    save_path: Path | str | None = FIGURES_DIR / "04_monthly_seasonal_pattern.png",
    show: bool = False,
) -> plt.Figure:
    """Plot average passenger counts by calendar month to reveal seasonal peaks."""
    monthly = compute_monthly_seasonality(df, target_col=target_col)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(monthly["Month_Name"], monthly["Mean_Passengers"], marker="o", color=COLOR_PALETTE["danger"], linewidth=2, label="Monthly Mean")
    ax.fill_between(
        monthly["Month_Name"],
        monthly["Mean_Passengers"] - monthly["Std_Passengers"],
        monthly["Mean_Passengers"] + monthly["Std_Passengers"],
        color=COLOR_PALETTE["danger"],
        alpha=0.12,
        label="±1 Std. Dev.",
    )
    ax.set_title("Average Monthly Seasonal Pattern (1949–1960)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Calendar Month")
    ax.set_ylabel("Passengers (Thousands)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_original_vs_log(
    original: pd.Series,
    log_series: pd.Series,
    save_path: Path | str | None = FIGURES_DIR / "05_original_vs_log.png",
    show: bool = False,
) -> plt.Figure:
    """Compare original series and log-transformed series side-by-side vertically."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(original.index, original, color=COLOR_PALETTE["primary"], linewidth=1.6)
    axes[0].set_title("Original Series (Growing Seasonal Variance)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Passengers (Thousands)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(log_series.index, log_series, color=COLOR_PALETTE["secondary"], linewidth=1.6)
    axes[1].set_title("Log-Transformed Series (Stabilized Variance)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Date (Year)")
    axes[1].set_ylabel("Log(Passengers)")
    _format_date_axis(axes[1])
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Variance Stabilization via Log Transformation", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_differenced_series(
    log_diff: pd.Series,
    save_path: Path | str | None = FIGURES_DIR / "06_differenced_series.png",
    show: bool = False,
) -> plt.Figure:
    """Plot the first-order differenced log series."""
    clean = log_diff.dropna()
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(clean.index, clean, color=COLOR_PALETTE["accent"], linewidth=1.5, label="1st Diff of Log(Passengers)")
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, label="Zero Mean Reference")
    ax.set_title("First-Order Differenced Log Series (Trend Removed)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date (Year)")
    ax.set_ylabel("Δ Log(Passengers)")
    _format_date_axis(ax)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_adf_transformation_comparison(
    original: pd.Series,
    log_series: pd.Series,
    log_diff: pd.Series,
    adf_table: pd.DataFrame,
    save_path: Path | str | None = FIGURES_DIR / "07_adf_transformation_comparison.png",
    show: bool = False,
) -> plt.Figure:
    """Visualize the 3-step stationarity transformation alongside ADF p-values."""
    p_map = dict(zip(adf_table["Series"], adf_table["p_value"]))
    stat_map = dict(zip(adf_table["Series"], adf_table["ADF_Statistic"]))

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    axes[0].plot(original.index, original, color=COLOR_PALETTE["primary"], linewidth=1.5)
    axes[0].set_title(
        f"1. Original Series — ADF={stat_map.get('Original Series', float('nan')):.2f}, "
        f"p={p_map.get('Original Series', float('nan')):.4f}",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[0].set_ylabel("Passengers (Thousands)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(log_series.index, log_series, color=COLOR_PALETTE["secondary"], linewidth=1.5)
    axes[1].set_title(
        f"2. Log-Transformed — ADF={stat_map.get('Log-Transformed Series', float('nan')):.2f}, "
        f"p={p_map.get('Log-Transformed Series', float('nan')):.4f}",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_ylabel("Log(Passengers)")
    axes[1].grid(True, alpha=0.3)

    clean_diff = log_diff.dropna()
    axes[2].plot(clean_diff.index, clean_diff, color=COLOR_PALETTE["accent"], linewidth=1.5)
    axes[2].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[2].set_title(
        f"3. Log + 1st Difference — ADF={stat_map.get('Log + 1st Difference', float('nan')):.2f}, "
        f"p={p_map.get('Log + 1st Difference', float('nan')):.4f}",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[2].set_xlabel("Date (Year)")
    axes[2].set_ylabel("Δ Log(Passengers)")
    _format_date_axis(axes[2])
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("ADF Stationarity Transformation Comparison", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_decomposition(
    decomposition: DecomposeResult,
    save_path: Path | str | None = FIGURES_DIR / "08_time_series_decomposition.png",
    show: bool = False,
) -> plt.Figure:
    """Plot observed, trend, seasonal, and residual decomposition components."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)

    axes[0].plot(decomposition.observed.index, decomposition.observed, color=COLOR_PALETTE["primary"], linewidth=1.5)
    axes[0].set_title("Observed Series", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Passengers (Thousands)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(decomposition.trend.index, decomposition.trend, color=COLOR_PALETTE["danger"], linewidth=2.0)
    axes[1].set_title("Trend Component", fontsize=11.5, fontweight="bold")
    axes[1].set_ylabel("Trend (Thousands)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(decomposition.seasonal.index, decomposition.seasonal, color=COLOR_PALETTE["warning"], linewidth=1.5)
    axes[2].set_title("Seasonal Component (Multiplicative Factor)", fontsize=11.5, fontweight="bold")
    axes[2].set_ylabel("Seasonal Factor")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(decomposition.resid.index, decomposition.resid, color=COLOR_PALETTE["neutral"], linewidth=1.2)
    axes[3].axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    axes[3].set_title("Residual (Irregular) Component", fontsize=11.5, fontweight="bold")
    axes[3].set_xlabel("Date (Year)")
    axes[3].set_ylabel("Residual Factor")
    _format_date_axis(axes[3])
    axes[3].grid(True, alpha=0.3)

    fig.suptitle("Multiplicative Seasonal Decomposition (Period = 12 Months)", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_acf_pacf(
    stationary_series: pd.Series,
    lags: int = 36,
    save_path: Path | str | None = FIGURES_DIR / "09_acf_pacf.png",
    show: bool = False,
) -> plt.Figure:
    """Plot Autocorrelation (ACF) and Partial Autocorrelation (PACF) diagnostics."""
    clean = stationary_series.dropna()
    max_lags = min(lags, len(clean) // 2 - 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    plot_acf(clean, lags=max_lags, ax=axes[0], color=COLOR_PALETTE["primary"])
    axes[0].set_title("Autocorrelation Function (ACF)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Lag (Months)")
    axes[0].set_ylabel("Correlation")
    axes[0].grid(True, alpha=0.3)

    plot_pacf(clean, lags=max_lags, ax=axes[1], color=COLOR_PALETTE["danger"], method="ywm")
    axes[1].set_title("Partial Autocorrelation Function (PACF)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Lag (Months)")
    axes[1].set_ylabel("Partial Correlation")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("ACF & PACF on Log-Differenced Air Passengers Series", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_train_test_split(
    train: pd.Series,
    test: pd.Series,
    save_path: Path | str | None = FIGURES_DIR / "10_train_test_split.png",
    show: bool = False,
) -> plt.Figure:
    """Plot the chronological training and test split boundary."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(train.index, train, color=COLOR_PALETTE["primary"], linewidth=1.8, label=f"Train ({len(train)} months)")
    ax.plot(test.index, test, color=COLOR_PALETTE["danger"], linewidth=2.0, label=f"Test ({len(test)} months)")
    ax.axvline(test.index[0], color="black", linestyle="--", linewidth=1.2, label=f"Cutoff ({test.index[0].strftime('%Y-%m')})")
    ax.set_title("Chronological Train / Test Split — Air Passengers", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date (Year)")
    ax.set_ylabel("Passengers (Thousands)")
    _format_date_axis(ax)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_model_forecast(
    train_actual: pd.Series,
    test_actual: pd.Series,
    predictions: dict[str, pd.Series],
    title: str,
    save_path: Path | str | None,
    show: bool = False,
) -> plt.Figure:
    """Plot actual series against one or more forecast series for a given model."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train_actual.index, train_actual, color=COLOR_PALETTE["primary"], linewidth=1.5, label="Training Actuals")
    ax.plot(test_actual.index, test_actual, color=COLOR_PALETTE["accent"], linewidth=2.2, label="Test Actuals")

    styles = [
        (COLOR_PALETTE["danger"], "--"),
        (COLOR_PALETTE["warning"], ":"),
        (COLOR_PALETTE["secondary"], "-."),
    ]
    for (label, pred), (color, ls) in zip(predictions.items(), styles):
        ax.plot(pred.index, pred, color=color, linestyle=ls, linewidth=2.0, label=label)

    ax.axvline(test_actual.index[0], color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Date (Year)")
    ax.set_ylabel("Passengers (Thousands)")
    _format_date_axis(ax)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_feature_importance(
    importance: pd.Series,
    save_path: Path | str | None = FIGURES_DIR / "13_xgboost_feature_importance.png",
    show: bool = False,
) -> plt.Figure:
    """Plot horizontal bar chart of XGBoost feature importance scores."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    importance.plot(kind="barh", color=COLOR_PALETTE["secondary"], ax=ax, edgecolor="white")
    ax.set_title("XGBoost Feature Importance (Gain / Split Weight)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Relative Importance Score")
    ax.set_ylabel("Engineered Feature")
    ax.grid(True, alpha=0.3, axis="x")
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_metric_comparison(
    comparison_df: pd.DataFrame,
    metric_col: str,
    title: str,
    save_path: Path | str | None,
    show: bool = False,
) -> plt.Figure:
    """Plot a horizontal or grouped bar chart comparing MAE or RMSE across strategies."""
    labels = [
        f"{row['Model']}\n({row['Forecasting_Strategy']})"
        for _, row in comparison_df.iterrows()
    ]
    values = comparison_df[metric_col].tolist()
    colors = [
        COLOR_PALETTE["primary"] if "SARIMA" in str(m) else COLOR_PALETTE["warning"]
        for m in comparison_df["Model"]
    ]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(labels, values, color=colors, edgecolor="white", width=0.55)
    offset = max(values) * 0.02 if values else 0.5
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + offset,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=9.5,
        )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Model & Evaluation Strategy")
    ax.set_ylabel(f"{metric_col} (Thousands of Passengers)")
    ax.set_ylim(0, max(values) * 1.18 if values else 1)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig


def plot_combined_forecasts(
    train_actual: pd.Series,
    test_actual: pd.Series,
    forecast_map: dict[str, pd.Series],
    save_path: Path | str | None = FIGURES_DIR / "16_combined_forecast_comparison.png",
    show: bool = False,
) -> plt.Figure:
    """Plot all forecasts together against actual test passenger counts."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(train_actual.index, train_actual, color=COLOR_PALETTE["primary"], linewidth=1.4, alpha=0.8, label="Training Data")
    ax.plot(test_actual.index, test_actual, color=COLOR_PALETTE["accent"], linewidth=2.6, label="Actual (Test)")

    palette = [
        (COLOR_PALETTE["danger"], "--"),
        (COLOR_PALETTE["secondary"], "-."),
        (COLOR_PALETTE["warning"], ":"),
        ("#0EA5E9", (0, (3, 1, 1, 1))),
    ]
    for (label, pred), (color, ls) in zip(forecast_map.items(), palette):
        ax.plot(pred.index, pred, color=color, linestyle=ls, linewidth=2.0, label=label)

    ax.axvline(test_actual.index[0], color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title("SARIMA vs XGBoost — Combined Forecast Comparison (1959–1960)", fontsize=13.5, fontweight="bold")
    ax.set_xlabel("Date (Year)")
    ax.set_ylabel("Passengers (Thousands)")
    _format_date_axis(ax)
    ax.legend(fontsize=9.5)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_figure(fig, save_path, show=show)
    return fig
