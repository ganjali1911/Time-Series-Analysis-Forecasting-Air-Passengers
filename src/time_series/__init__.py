"""Reusable modules for the Air Passengers Time Series Analysis & Forecasting project."""

from time_series.data_loader import load_air_passengers, download_air_passengers, validate_raw_dataframe
from time_series.preprocessing import (
    apply_differencing,
    apply_log_transform,
    check_missing_values,
    chronological_train_test_split,
    handle_missing_values,
    invert_log_transform,
)
from time_series.exploration import (
    compute_descriptive_stats,
    compute_monthly_seasonality,
    compute_yearly_summary,
    generate_eda_summary,
)
from time_series.stationarity import (
    compare_stationarity_transformations,
    format_adf_report,
    run_adf_test,
)
from time_series.decomposition import decompose_series, summarize_decomposition
from time_series.feature_engineering import (
    build_supervised_dataset,
    create_calendar_features,
    create_lag_features,
    create_rolling_features,
    split_features_and_target,
)
from time_series.model_training import (
    get_xgboost_feature_importance,
    train_sarima_model,
    train_xgboost_model,
)
from time_series.forecasting import (
    forecast_sarima_multistep,
    forecast_sarima_onestep,
    forecast_xgboost_onestep,
    forecast_xgboost_recursive,
)
from time_series.evaluation import (
    build_comparison_table,
    calculate_mae,
    calculate_rmse,
    evaluate_forecast,
)

__all__ = [
    "apply_differencing",
    "apply_log_transform",
    "build_comparison_table",
    "build_supervised_dataset",
    "calculate_mae",
    "calculate_rmse",
    "check_missing_values",
    "chronological_train_test_split",
    "compare_stationarity_transformations",
    "compute_descriptive_stats",
    "compute_monthly_seasonality",
    "compute_yearly_summary",
    "create_calendar_features",
    "create_lag_features",
    "create_rolling_features",
    "decompose_series",
    "download_air_passengers",
    "evaluate_forecast",
    "forecast_sarima_multistep",
    "forecast_sarima_onestep",
    "forecast_xgboost_onestep",
    "forecast_xgboost_recursive",
    "format_adf_report",
    "generate_eda_summary",
    "get_xgboost_feature_importance",
    "handle_missing_values",
    "invert_log_transform",
    "load_air_passengers",
    "run_adf_test",
    "split_features_and_target",
    "summarize_decomposition",
    "train_sarima_model",
    "train_xgboost_model",
    "validate_raw_dataframe",
]
