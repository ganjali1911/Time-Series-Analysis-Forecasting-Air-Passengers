"""Execute the end-to-end exploratory, stationarity, decomposition, and feature pipeline.

Run from the repository root:
    python scripts/run_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure repository root and src/ are importable when invoked directly
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for path_entry in (str(REPO_ROOT), str(SRC_DIR)):
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

from config.config import (
    FIGURES_DIR,
    PROCESSED_FEATURES_PATH,
    RESULTS_DIR,
    SEASONAL_PERIOD,
    TARGET_COLUMN,
)
from time_series.data_loader import load_air_passengers
from time_series.decomposition import decompose_series, summarize_decomposition
from time_series.exploration import generate_eda_summary
from time_series.feature_engineering import build_supervised_dataset
from time_series.preprocessing import (
    apply_differencing,
    apply_log_transform,
    check_missing_values,
)
from time_series.stationarity import compare_stationarity_transformations
from time_series.visualization import (
    plot_acf_pacf,
    plot_adf_transformation_comparison,
    plot_decomposition,
    plot_differenced_series,
    plot_monthly_seasonality,
    plot_original_series,
    plot_original_vs_log,
    plot_passenger_distribution,
    plot_yearly_average,
)


def main() -> int:
    """Run data loading, EDA, stationarity testing, decomposition, and feature engineering."""
    print("=== Time Series Analysis Pipeline ===")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)

    try:
        print("[1/6] Loading and validating Air Passengers dataset...")
        df = load_air_passengers()
        print(
            f"      Loaded {len(df)} monthly records "
            f"({df.index.min().date()} to {df.index.max().date()})."
        )
        missing = check_missing_values(df)
        print(f"      Missing values: {int(missing.sum())}")

        print("[2/6] Running exploratory data analysis...")
        eda = generate_eda_summary(df)
        eda["yearly_summary"].to_csv(RESULTS_DIR / "yearly_summary.csv")
        eda["monthly_seasonality"].to_csv(RESULTS_DIR / "monthly_seasonality.csv")

        eda_json = {
            "start_date": eda["start_date"],
            "end_date": eda["end_date"],
            "missing_values": eda["missing_values"],
            "stats": eda["stats"],
            "peak_month": eda["peak_month"],
            "peak_month_avg": eda["peak_month_avg"],
            "trough_month": eda["trough_month"],
            "trough_month_avg": eda["trough_month_avg"],
        }
        (RESULTS_DIR / "eda_summary.json").write_text(
            json.dumps(eda_json, indent=2), encoding="utf-8"
        )
        print(
            f"      Mean: {eda['stats']['mean']:.2f}k | "
            f"Peak month: {eda['peak_month']} ({eda['peak_month_avg']:.2f}k) | "
            f"Trough month: {eda['trough_month']} ({eda['trough_month_avg']:.2f}k)"
        )

        print("[3/6] Generating EDA visualisations...")
        plot_original_series(df)
        plot_passenger_distribution(df)
        plot_yearly_average(df)
        plot_monthly_seasonality(df)

        print("[4/6] Testing stationarity and applying transformations...")
        log_series = apply_log_transform(df[TARGET_COLUMN])
        log_diff = apply_differencing(log_series, order=1)
        adf_table = compare_stationarity_transformations(
            df[TARGET_COLUMN], seasonal_period=SEASONAL_PERIOD
        )
        adf_table.to_csv(RESULTS_DIR / "adf_results.csv", index=False)
        print(adf_table.to_string(index=False))

        plot_original_vs_log(df[TARGET_COLUMN], log_series)
        plot_differenced_series(log_diff)
        plot_adf_transformation_comparison(
            df[TARGET_COLUMN], log_series, log_diff, adf_table
        )

        print("[5/6] Performing seasonal decomposition and ACF/PACF diagnostics...")
        decomposition = decompose_series(
            df[TARGET_COLUMN], model="multiplicative", period=SEASONAL_PERIOD
        )
        decomp_summary = summarize_decomposition(decomposition)
        (RESULTS_DIR / "decomposition_summary.json").write_text(
            json.dumps(decomp_summary, indent=2), encoding="utf-8"
        )
        plot_decomposition(decomposition)
        plot_acf_pacf(log_diff, lags=36)

        print("[6/6] Building supervised ML feature dataset...")
        df_features = build_supervised_dataset(df)
        df_features.to_csv(PROCESSED_FEATURES_PATH)
        print(
            f"      Saved {len(df_features)} rows x {df_features.shape[1]} columns "
            f"to {PROCESSED_FEATURES_PATH}"
        )
        print(f"      Analysis figures saved to {FIGURES_DIR}")
        print("=== Analysis Pipeline Complete ===")
        return 0

    except Exception as exc:
        print(f"ERROR: Analysis pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
