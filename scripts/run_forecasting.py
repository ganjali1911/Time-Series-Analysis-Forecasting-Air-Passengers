"""Execute the end-to-end SARIMA and XGBoost forecasting & evaluation pipeline.

Run from the repository root:
    python scripts/run_forecasting.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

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
    SARIMA_ORDER,
    SARIMA_SEASONAL_ORDER,
    TARGET_COLUMN,
    TEST_START_DATE,
)
from time_series.data_loader import load_air_passengers
from time_series.evaluation import build_comparison_table, evaluate_forecast
from time_series.feature_engineering import (
    build_supervised_dataset,
    split_features_and_target,
)
from time_series.forecasting import (
    forecast_sarima_multistep,
    forecast_sarima_onestep,
    forecast_xgboost_onestep,
    forecast_xgboost_recursive,
)
from time_series.model_training import (
    get_xgboost_feature_importance,
    train_sarima_model,
    train_xgboost_model,
)
from time_series.preprocessing import prepare_modeling_datasets
from time_series.visualization import (
    plot_combined_forecasts,
    plot_feature_importance,
    plot_metric_comparison,
    plot_model_forecast,
    plot_train_test_split,
)


def main() -> int:
    """Run data preparation, model training, forecasting, evaluation, and plotting."""
    print("=== Time Series Forecasting Pipeline ===")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)

    try:
        print("[1/6] Loading dataset and engineering supervised features...")
        df = load_air_passengers()
        df_features = build_supervised_dataset(df)
        df_features.to_csv(PROCESSED_FEATURES_PATH)

        print(f"[2/6] Creating aligned chronological split (test >= {TEST_START_DATE})...")
        splits = prepare_modeling_datasets(
            df, df_features, target_col=TARGET_COLUMN, test_start_date=TEST_START_DATE
        )
        train_raw = splits["train_raw"]
        test_raw = splits["test_raw"]
        train_log = splits["train_log"]
        full_log = splits["full_log"]
        train_feat = splits["train_features"]
        test_feat = splits["test_features"]

        print(
            f"      SARIMA train: {len(train_raw)} months "
            f"({train_raw.index.min().date()} to {train_raw.index.max().date()})"
        )
        print(
            f"      XGBoost train: {len(train_feat)} months "
            f"({train_feat.index.min().date()} to {train_feat.index.max().date()})"
        )
        print(
            f"      Shared test horizon: {len(test_raw)} months "
            f"({test_raw.index.min().date()} to {test_raw.index.max().date()})"
        )
        plot_train_test_split(train_raw, test_raw)

        print(
            f"[3/6] Training SARIMA{SARIMA_ORDER}x{SARIMA_SEASONAL_ORDER} "
            "(via statsmodels SARIMAX)..."
        )
        sarima_result = train_sarima_model(
            train_log,
            order=SARIMA_ORDER,
            seasonal_order=SARIMA_SEASONAL_ORDER,
        )
        sarima_multistep = forecast_sarima_multistep(sarima_result, test_raw.index)
        sarima_onestep = forecast_sarima_onestep(
            sarima_result, full_log, test_raw.index
        )

        print("[4/6] Training XGBoost Regressor on engineered features...")
        X_train, y_train = split_features_and_target(train_feat, target_col=TARGET_COLUMN)
        X_test, y_test = split_features_and_target(test_feat, target_col=TARGET_COLUMN)

        xgb_model = train_xgboost_model(X_train, y_train)
        xgb_onestep = forecast_xgboost_onestep(xgb_model, X_test)
        xgb_multistep = forecast_xgboost_recursive(
            xgb_model,
            train_history=train_raw,
            test_index=test_raw.index,
            feature_columns=list(X_train.columns),
        )
        importance = get_xgboost_feature_importance(xgb_model, X_train.columns)
        importance.to_csv(
            RESULTS_DIR / "xgboost_feature_importance.csv",
            header=["Importance"],
            index_label="Feature",
        )

        print("[5/6] Evaluating models under comparable forecasting strategies...")
        evaluations = [
            evaluate_forecast(
                test_raw,
                sarima_multistep,
                model_name="SARIMA",
                strategy="Fixed-Origin Multi-Step",
            ),
            evaluate_forecast(
                y_test,
                xgb_multistep,
                model_name="XGBoost",
                strategy="Fixed-Origin Multi-Step (Recursive)",
            ),
            evaluate_forecast(
                test_raw,
                sarima_onestep,
                model_name="SARIMA",
                strategy="One-Step-Ahead Rolling",
            ),
            evaluate_forecast(
                y_test,
                xgb_onestep,
                model_name="XGBoost",
                strategy="One-Step-Ahead Rolling",
            ),
        ]
        comparison_df = build_comparison_table(evaluations)
        comparison_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

        forecasts_df = pd.DataFrame(
            {
                "Actual": test_raw,
                "SARIMA_MultiStep": sarima_multistep,
                "XGBoost_MultiStep": xgb_multistep,
                "SARIMA_OneStep": sarima_onestep,
                "XGBoost_OneStep": xgb_onestep,
            },
            index=test_raw.index,
        )
        forecasts_df.to_csv(RESULTS_DIR / "forecasts.csv", index_label="Month")

        print("\nModel Evaluation Summary:")
        print(comparison_df.to_string(index=False))

        print("\n[6/6] Saving forecast and evaluation visualisations...")
        plot_model_forecast(
            train_raw,
            test_raw,
            {
                "SARIMA Multi-Step": sarima_multistep,
                "SARIMA One-Step-Ahead": sarima_onestep,
            },
            title="SARIMA Forecast vs Actual Passengers (1959–1960)",
            save_path=FIGURES_DIR / "11_sarima_forecast_vs_actual.png",
        )
        plot_model_forecast(
            train_feat[TARGET_COLUMN],
            y_test,
            {
                "XGBoost One-Step-Ahead": xgb_onestep,
                "XGBoost Multi-Step (Recursive)": xgb_multistep,
            },
            title="XGBoost Forecast vs Actual Passengers (1959–1960)",
            save_path=FIGURES_DIR / "12_xgboost_forecast_vs_actual.png",
        )
        plot_feature_importance(importance)
        plot_metric_comparison(
            comparison_df,
            metric_col="MAE",
            title="Model Comparison — Mean Absolute Error (MAE)",
            save_path=FIGURES_DIR / "14_mae_comparison.png",
        )
        plot_metric_comparison(
            comparison_df,
            metric_col="RMSE",
            title="Model Comparison — Root Mean Squared Error (RMSE)",
            save_path=FIGURES_DIR / "15_rmse_comparison.png",
        )
        plot_combined_forecasts(
            train_raw,
            test_raw,
            {
                "SARIMA (Multi-Step)": sarima_multistep,
                "XGBoost (Multi-Step Recursive)": xgb_multistep,
                "SARIMA (One-Step-Ahead)": sarima_onestep,
                "XGBoost (One-Step-Ahead)": xgb_onestep,
            },
        )
        print(f"      Results saved to {RESULTS_DIR}")
        print(f"      Figures saved to {FIGURES_DIR}")
        print("=== Forecasting Pipeline Complete ===")
        return 0

    except Exception as exc:
        print(f"ERROR: Forecasting pipeline failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
