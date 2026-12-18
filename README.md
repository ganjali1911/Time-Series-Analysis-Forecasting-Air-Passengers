# Time Series Analysis & Forecasting — Air Passengers

An end-to-end, reproducible Data Science and Machine Learning project demonstrating time series exploration, stationarity testing, seasonal decomposition, leakage-free feature engineering, and forecasting comparison between **SARIMA** and **XGBoost** on the classic **Air Passengers (1949–1960)** dataset.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Description](#4-dataset-description)
5. [Technologies and Libraries](#5-technologies-and-libraries)
6. [Project Structure](#6-project-structure)
7. [Time Series Concepts Covered](#7-time-series-concepts-covered)
8. [Methodology](#8-methodology)
9. [Exploratory Data Analysis](#9-exploratory-data-analysis)
10. [Stationarity Testing](#10-stationarity-testing)
11. [Feature Engineering](#11-feature-engineering)
12. [Forecasting Models](#12-forecasting-models)
13. [Model Evaluation](#13-model-evaluation)
14. [Results and Comparison](#14-results-and-comparison)
15. [Visualisation Gallery](#15-visualisation-gallery)
16. [Installation Instructions](#16-installation-instructions)
17. [Usage Instructions](#17-usage-instructions)
18. [How to Run the Notebooks](#18-how-to-run-the-notebooks)
19. [How to Run the Python Scripts](#19-how-to-run-the-python-scripts)
20. [Repository Outputs](#20-repository-outputs)
21. [Limitations](#21-limitations)
22. [Future Improvements](#22-future-improvements)
23. [References and Dataset Attribution](#23-references-and-dataset-attribution)
24. [Licence Information](#24-licence-information)

---

## 1. Project Overview

This repository transforms foundational time-series theory and an exploratory prototype into a modular, tested, portfolio-ready Python project. It combines:
- A reusable Python package ([src/time_series/](src/time_series/)) with clean separation between ingestion, preprocessing, stationarity testing, decomposition, feature engineering, modeling, forecasting, evaluation, and plotting.
- Five connected, self-contained Jupyter notebooks ([notebooks/](notebooks/)).
- Two CLI pipeline scripts ([scripts/run_analysis.py](scripts/run_analysis.py) and [scripts/run_forecasting.py](scripts/run_forecasting.py)).
- Comprehensive technical and theoretical documentation ([docs/](docs/)) and automated `pytest` unit tests ([tests/](tests/)).

---

## 2. Problem Statement

Monthly airline passenger demand exhibits strong long-term growth and recurring annual seasonality. Standard machine learning workflows that randomly shuffle observations or compute unshifted rolling statistics introduce **look-ahead bias** and fail in real forecasting scenarios. Furthermore, comparing statistical multi-step forecasts directly against one-step-ahead machine learning predictions without distinguishing their forecasting horizons produces misleading conclusions.

This project addresses how to rigorously explore, transform, model, and fairly evaluate historical univariate time series data across both statistical (**SARIMA**) and machine learning (**XGBoost**) paradigms.

---

## 3. Objectives

- Validate and load chronological time series data reliably with informative offline error handling.
- Quantify trend, seasonality, and non-stationarity using decomposition, ADF tests, and ACF/PACF plots.
- Engineer lag, shifted rolling, and calendar features without data leakage.
- Align chronological train/test boundaries identically (`TEST_START_DATE = 1959-01-01`) across statistical and ML pipelines.
- Compare **SARIMA** and **XGBoost** fairly under both **Fixed-Origin Multi-Step** and **One-Step-Ahead Rolling** evaluation strategies using MAE and RMSE.

---

## 4. Dataset Description

- **Name:** International Airline Passengers (Air Passengers)
- **Time Span:** January 1949 – December 1960 (144 monthly observations, 0 missing values)
- **Columns:** `Month` (`YYYY-MM`) and `Passengers` (thousands of international passengers)
- **Source:** [`airline-passengers.csv`](https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv) (Box & Jenkins, 1976)

See [docs/DATASET_DOCUMENTATION.md](docs/DATASET_DOCUMENTATION.md) and [data/README.md](data/README.md) for schema details and manual placement instructions.

---

## 5. Technologies and Libraries

- **Language:** Python 3.10+ (verified on Python 3.12.2)
- **Data & Numerics:** `numpy`, `pandas`
- **Statistical Modeling:** `statsmodels` (`adfuller`, `seasonal_decompose`, `SARIMAX`, `plot_acf`, `plot_pacf`)
- **Machine Learning & Metrics:** `xgboost`, `scikit-learn`
- **Visualisation:** `matplotlib`
- **Notebooks & Testing:** `jupyter`, `notebook`, `ipykernel`, `nbformat`, `nbconvert`, `pytest`

---

## 6. Project Structure

```text
01_Time_Series_Analysis/
├── README.md
├── LICENSE
├── USAGE.md
├── CONTRIBUTING.md
├── CHANGELOG.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── .gitattributes
├── config/
│   └── config.py
├── data/
│   ├── README.md
│   ├── raw/
│   ├── processed/
│   └── external/
├── notebooks/
│   ├── 01_Time_Series_Exploration.ipynb
│   ├── 02_Stationarity_and_Decomposition.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Time_Series_Forecasting.ipynb
│   └── 05_Model_Evaluation_and_Comparison.ipynb
├── src/
│   └── time_series/
│       ├── __init__.py
│       ├── data_loader.py
│       ├── preprocessing.py
│       ├── exploration.py
│       ├── stationarity.py
│       ├── decomposition.py
│       ├── feature_engineering.py
│       ├── model_training.py
│       ├── forecasting.py
│       ├── evaluation.py
│       └── visualization.py
├── scripts/
│   ├── run_analysis.py
│   └── run_forecasting.py
├── reports/
│   ├── figures/
│   ├── results/
│   └── analysis_report.md
├── docs/
│   ├── PROJECT_OVERVIEW.md
│   ├── THEORY_AND_CONCEPTS.md
│   ├── METHODOLOGY.md
│   ├── DATASET_DOCUMENTATION.md
│   ├── MODEL_DOCUMENTATION.md
│   └── TROUBLESHOOTING.md
└── tests/
    ├── __init__.py
    ├── test_data_loader.py
    ├── test_preprocessing.py
    ├── test_feature_engineering.py
    └── test_evaluation.py
```

*(Note: Original reference source files `Time Series_Document.docx` and `Time_Series_Analysis.ipynb` remain preserved and unmodified at the workspace root.)*

---

## 7. Time Series Concepts Covered

Full theoretical explanations with mathematical formulas and numerical examples are provided in [docs/THEORY_AND_CONCEPTS.md](docs/THEORY_AND_CONCEPTS.md), covering:
- Time series vs. i.i.d. tabular machine learning
- Trend, seasonality, cyclical patterns, and irregular noise
- Stationarity, Augmented Dickey-Fuller (ADF) testing, log transforms, and differencing
- Sliding window supervised transformation (`100, 110, 105, 115, 120` grocery sales example)
- Lag features, shifted rolling statistics, and calendar features
- Statistical (ARIMA, SARIMA, ETS), ML (Random Forest, XGBoost, LightGBM), and Deep Learning (LSTM, Transformers) models
- Chronological splitting, data leakage, look-ahead bias, MAE, and RMSE
- Real-world applications in retail, finance, energy, and IoT/manufacturing

---

## 8. Methodology

All stages from data validation to aligned evaluation are documented in [docs/METHODOLOGY.md](docs/METHODOLOGY.md) and [docs/PROJECT_OVERVIEW.md](docs/PROJECT_OVERVIEW.md). Key methodological safeguards include:
1. Strict chronological sorting and duplicate-date validation on load.
2. Explicit date-based split (`TEST_START_DATE = "1959-01-01"`) ensuring SARIMA (120 train rows) and XGBoost (108 supervised train rows) are evaluated on the exact same **24 test months** (`1959-01` to `1960-12`).
3. Shifted rolling windows (`series.shift(1).rolling(w)`) so current target values never leak into predictors.
4. Separate apples-to-apples evaluation for **Fixed-Origin Multi-Step** and **One-Step-Ahead Rolling** horizons.

---

## 9. Exploratory Data Analysis

From `scripts/run_analysis.py` and [01_Time_Series_Exploration.ipynb](notebooks/01_Time_Series_Exploration.ipynb):
- **Range & Spread:** Min **104.00k** (Nov 1949), Max **622.00k** (Jul 1960), Mean **280.30k**, Median **265.50k**, Std **119.97k**.
- **Growth:** Annual average passengers rose from **126.67k** in 1949 to **476.17k** in 1960 (**3.86x** end-to-end growth from Jan 1949 to Dec 1960).
- **Seasonality:** Consistent summer peaks in **July (351.33k avg)** and **August (351.08k avg)**, with troughs in **November (232.83k avg)** and **February (235.00k avg)**.

---

## 10. Stationarity Testing

| Series Variant | ADF Statistic | p-value | 5% Critical Value | Stationary ($\alpha=0.05$)? |
| :--- | :---: | :---: | :---: | :---: |
| Original Series | `0.8154` | `0.9919` | `-2.8840` | No |
| Log-Transformed Series | `-1.7170` | `0.4224` | `-2.8840` | No |
| Log + 1st Difference | `-2.7171` | `0.0711` | `-2.8844` | No |
| Log + 1st + Seasonal ($m=12$) Difference | `-4.4433` | `0.0002` | `-2.8864` | **Yes** |

Log transformation stabilizes multiplicative variance, while combining first-order and 12-month seasonal differencing achieves decisive stationarity ($p = 0.0002$).

---

## 11. Feature Engineering

For XGBoost, [03_Feature_Engineering.ipynb](notebooks/03_Feature_Engineering.ipynb) builds 11 leakage-free features:
- **Lags:** `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`
- **Shifted Rolling Statistics:** `rolling_mean_3`, `rolling_std_3`, `rolling_mean_6`, `rolling_std_6`
- **Calendar:** `month`, `year`

Dropping the initial 12 months (`1949`) yields **132 complete supervised rows** (`1950-01` to `1960-12`), saved to `data/processed/air_passengers_features.csv`.

---

## 12. Forecasting Models

See [docs/MODEL_DOCUMENTATION.md](docs/MODEL_DOCUMENTATION.md) for full details:
- **SARIMA `(2, 1, 2)(1, 1, 1, 12)`:** Implemented via `statsmodels` `SARIMAX` (no exogenous variables) on $\ln(\text{Passengers})$ during training (`1949–1958`), exponentiated back via $\exp(\cdot)$.
- **XGBoost Regressor:** `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`, trained on `1950–1958` engineered features.

---

## 13. Model Evaluation

Both models are evaluated over the identical 24-month test period (`1959-01` to `1960-12`) under two distinct regimes:
1. **Fixed-Origin Multi-Step:** Models predict all 24 months from the Dec 1958 cutoff without seeing test actuals (SARIMA via `.forecast(24)`, XGBoost via recursive step-by-step feedback).
2. **One-Step-Ahead Rolling:** Frozen training parameters predict each month $t$ using observed actuals up to $t-1$.

---

## 14. Results and Comparison

Actual calculated metrics saved in [reports/results/model_comparison.csv](reports/results/model_comparison.csv) and analyzed in [reports/analysis_report.md](reports/analysis_report.md):

| Model | Forecasting Strategy | Horizon (Months) | MAE | RMSE |
| :--- | :--- | :---: | :---: | :---: |
| **SARIMA** | Fixed-Origin Multi-Step | 24 | **53.65** | **58.56** |
| **XGBoost** | Fixed-Origin Multi-Step (Recursive) | 24 | 56.21 | 63.64 |
| **SARIMA** | One-Step-Ahead Rolling | 24 | **13.27** | **17.06** |
| **XGBoost** | One-Step-Ahead Rolling | 24 | 46.00 | 60.52 |

**Key Insight:** **SARIMA** outperforms **XGBoost** across both evaluation strategies on this dataset. Because decision-tree leaves average historical training targets (capped at 505k in 1958), XGBoost cannot extrapolate upward to the 1959–1960 summer peaks (559k and 622k), whereas SARIMA's differencing terms project growth naturally on log scale.

---

## 15. Visualisation Gallery

All 16 figures are generated automatically into `reports/figures/`:

| Figure | Description |
| :--- | :--- |
| [01_original_time_series.png](reports/figures/01_original_time_series.png) | Monthly Air Passengers series (1949–1960) |
| [02_passenger_distribution.png](reports/figures/02_passenger_distribution.png) | Histogram with mean and median markers |
| [03_yearly_average_passengers.png](reports/figures/03_yearly_average_passengers.png) | Annual average monthly passenger counts |
| [04_monthly_seasonal_pattern.png](reports/figures/04_monthly_seasonal_pattern.png) | Calendar-month mean and $\pm 1\sigma$ seasonal profile |
| [05_original_vs_log.png](reports/figures/05_original_vs_log.png) | Original vs. log-transformed series |
| [06_differenced_series.png](reports/figures/06_differenced_series.png) | First-order differenced log series |
| [07_adf_transformation_comparison.png](reports/figures/07_adf_transformation_comparison.png) | Step-by-step transformation with ADF p-values |
| [08_time_series_decomposition.png](reports/figures/08_time_series_decomposition.png) | Multiplicative decomposition (Observed, Trend, Seasonal, Residual) |
| [09_acf_pacf.png](reports/figures/09_acf_pacf.png) | ACF and PACF diagnostic plots up to lag 36 |
| [10_train_test_split.png](reports/figures/10_train_test_split.png) | Chronological train/test boundary (`1959-01`) |
| [11_sarima_forecast_vs_actual.png](reports/figures/11_sarima_forecast_vs_actual.png) | SARIMA multi-step & one-step forecasts vs. actuals |
| [12_xgboost_forecast_vs_actual.png](reports/figures/12_xgboost_forecast_vs_actual.png) | XGBoost one-step & recursive forecasts vs. actuals |
| [13_xgboost_feature_importance.png](reports/figures/13_xgboost_feature_importance.png) | XGBoost relative feature importance ranking |
| [14_mae_comparison.png](reports/figures/14_mae_comparison.png) | MAE comparison across models and strategies |
| [15_rmse_comparison.png](reports/figures/15_rmse_comparison.png) | RMSE comparison across models and strategies |
| [16_combined_forecast_comparison.png](reports/figures/16_combined_forecast_comparison.png) | Combined SARIMA vs. XGBoost forecast trajectories |

---

## 16. Installation Instructions

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

See [USAGE.md](USAGE.md) for detailed Windows, macOS, Linux, Jupyter, and VS Code setup instructions.

---

## 17. Usage Instructions

- Run automated unit tests (offline, synthetic data):
  ```bash
  python -m pytest
  ```
- Run complete analysis and forecasting pipelines from the repository root (see sections below).

---

## 18. How to Run the Notebooks

Launch Jupyter from the repository root and run the notebooks sequentially:

```bash
jupyter notebook
```

1. [notebooks/01_Time_Series_Exploration.ipynb](notebooks/01_Time_Series_Exploration.ipynb)
2. [notebooks/02_Stationarity_and_Decomposition.ipynb](notebooks/02_Stationarity_and_Decomposition.ipynb)
3. [notebooks/03_Feature_Engineering.ipynb](notebooks/03_Feature_Engineering.ipynb)
4. [notebooks/04_Time_Series_Forecasting.ipynb](notebooks/04_Time_Series_Forecasting.ipynb)
5. [notebooks/05_Model_Evaluation_and_Comparison.ipynb](notebooks/05_Model_Evaluation_and_Comparison.ipynb)

---

## 19. How to Run the Python Scripts

```bash
python scripts/run_analysis.py
python scripts/run_forecasting.py
```

---

## 20. Repository Outputs

- **Figures:** `reports/figures/*.png` (16 PNG charts)
- **Metrics & Forecasts:** `reports/results/model_comparison.csv`, `forecasts.csv`, `adf_results.csv`, `xgboost_feature_importance.csv`, `eda_summary.json`, `decomposition_summary.json`, `yearly_summary.csv`, `monthly_seasonality.csv`
- **Processed Dataset:** `data/processed/air_passengers_features.csv`
- **Analysis Report:** [reports/analysis_report.md](reports/analysis_report.md)

---

## 21. Limitations

- **Small Sample Size:** 144 monthly observations (108 supervised training rows) limit complex ML generalization.
- **Tree Extrapolation Limit:** Tree ensembles (XGBoost) trained on raw levels cannot extrapolate above the maximum historical training value (`505k`).
- **Univariate Scope:** No macroeconomic, ticket-price, or fleet-capacity covariates are available.

---

## 22. Future Improvements

- Train XGBoost on **log-differenced or detrended targets** so tree models can extrapolate linear/exponential growth after inverting differences.
- Add **walk-forward expanding-window cross-validation** across multiple historical cutoff years.
- Benchmark additional statistical baselines such as **Exponential Smoothing (ETS / Holt-Winters)** alongside SARIMA.

---

## 23. References and Dataset Attribution

- Box, G. E. P., and Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*. Holden-Day, San Francisco.
- Air Passengers CSV mirror: `https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv`
- Hyndman, R. J., and Athanasopoulos, G. *Forecasting: Principles and Practice* (OTexts).
- Statsmodels & XGBoost official documentation.

---

## 24. Licence Information

Original code, scripts, notebooks, tests, and documentation in this repository are licensed under the **MIT License** — see [LICENSE](LICENSE). The third-party Air Passengers dataset remains subject to its own attribution and upstream terms and is not covered by the repository's MIT License.
