# Project Overview

## Purpose

The **Time Series Analysis & Forecasting** project transforms theoretical time-series concepts and an exploratory notebook into a clean, modular, reproducible, and GitHub-ready Data Science repository. Using the classic **Air Passengers** benchmark dataset (monthly international airline passenger counts from January 1949 to December 1960), it demonstrates how historical temporal data is explored, tested for stationarity, decomposed, engineered into leakage-free supervised features, forecasted with both statistical and machine learning models, and evaluated fairly.

## Key Objectives

1. **Bridge Theory and Practice:** Pair clear explanations of time-series principles ([THEORY_AND_CONCEPTS.md](THEORY_AND_CONCEPTS.md)) with modular Python code and five guided Jupyter notebooks.
2. **Enforce Rigorous Time-Series Discipline:**
   - Strict chronological train/test alignment across all models (`TEST_START_DATE = 1959-01-01`).
   - Leakage-free feature engineering (`shift(1)` prior to rolling aggregations).
   - Apples-to-apples evaluation distinguishing **fixed-origin multi-step forecasting** from **one-step-ahead rolling forecasting**.
3. **Compare Complementary Paradigms:**
   - **SARIMA** `(2, 1, 2)(1, 1, 1, 12)` on log-transformed passenger counts (implemented via `statsmodels` `SARIMAX`).
   - **XGBoost Regressor** trained on engineered lag, rolling, and calendar features.
4. **Ensure Reproducibility and Portfolio Quality:** Provide unit tests (`pytest`), executable CLI scripts (`scripts/run_analysis.py`, `scripts/run_forecasting.py`), automated figure and metric outputs, and thorough documentation.

## End-to-End Workflow

```text
Raw CSV (airline-passengers.csv)
   │
   ▼
[1. Data Loader & Validation]  ──► Chronological DatetimeIndex, duplicate/missing checks
   │
   ├──► [2. EDA & Decomposition] ──► Yearly/monthly patterns, multiplicative decomposition
   │
   ├──► [3. Stationarity & Diagnostics] ──► Log transform, 1st differencing, ADF, ACF/PACF
   │
   └──► [4. Feature Engineering] ──► Lags (1,2,3,6,12), shifted rolling (3,6), month/year
           │
           ▼
[5. Aligned Chronological Split (Train < 1959-01-01 | Test >= 1959-01-01)]
           │
     ┌─────┴──────────────────────────┐
     ▼                                ▼
[SARIMA (Log Scale)]            [XGBoost (Tabular Features)]
 • Fixed-origin multi-step       • Recursive multi-step
 • One-step-ahead rolling        • One-step-ahead rolling
     └─────┬──────────────────────────┘
           ▼
[6. Evaluation, Plots & Reports] ──► MAE, RMSE, figures/ & analysis_report.md
```
