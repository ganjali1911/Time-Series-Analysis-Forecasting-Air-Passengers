# Changelog

All notable changes to this project are documented in this file.

## [1.0.0] - 2026-12-18

### Added
- Structured repository layout (`config/`, `data/`, `src/time_series/`, `scripts/`, `notebooks/`, `reports/`, `docs/`, `tests/`).
- Reusable `time_series` Python package covering data loading & validation, preprocessing, EDA, ADF stationarity testing, multiplicative seasonal decomposition, leakage-free feature engineering, SARIMA and XGBoost training, multi-step and one-step-ahead forecasting, MAE/RMSE evaluation, and Matplotlib visualisations.
- Executable CLI scripts `scripts/run_analysis.py` and `scripts/run_forecasting.py`.
- Five connected educational Jupyter notebooks (`01_Time_Series_Exploration.ipynb` through `05_Model_Evaluation_and_Comparison.ipynb`).
- Comprehensive documentation suite (`README.md`, `USAGE.md`, `docs/THEORY_AND_CONCEPTS.md`, `docs/PROJECT_OVERVIEW.md`, `docs/METHODOLOGY.md`, `docs/DATASET_DOCUMENTATION.md`, `docs/MODEL_DOCUMENTATION.md`, `docs/TROUBLESHOOTING.md`, and `reports/analysis_report.md`).
- Automated `pytest` unit test suite covering data validation, preprocessing, chronological alignment, leakage prevention, and evaluation metrics.

### Fixed (Relative to Original Prototype Notebook)
- Aligned chronological train/test cutoff (`TEST_START_DATE = 1959-01-01`) across SARIMA and XGBoost instead of index-offset fragility from dropped lag rows.
- Separated fixed-origin multi-step forecasting from one-step-ahead rolling forecasting so SARIMA and XGBoost are compared fairly under identical information regimes.
- Replaced deprecated Pandas `"Y"` resampling with year-based grouping.
- Clarified SARIMA vs. ARIMA terminology (`SARIMAX` without exogenous variables).
- Removed unused `MinMaxScaler` import and added robust offline/error handling for dataset loading.
