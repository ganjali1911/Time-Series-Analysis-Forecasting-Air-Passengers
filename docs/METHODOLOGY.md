# Technical Methodology

This document details every technical stage of the Air Passengers analysis and forecasting pipeline implemented in `src/time_series/`, `scripts/`, and `notebooks/`.

---

## 1. Data Ingestion and Validation

- **Source:** `airline-passengers.csv` (`Month`, `Passengers`), loaded via `time_series.data_loader.load_air_passengers()`.
- **Validation checks:**
  1. Verifies the file is non-empty and contains both `Month` and `Passengers`.
  2. Parses `Month` into `datetime64[ns]` and rejects unparseable or missing dates.
  3. Rejects duplicate timestamps.
  4. Validates numeric passenger values and sorts chronologically before attaching a `DatetimeIndex` with inferred monthly frequency (`MS`).
- **Failure Policy:** Never fabricates synthetic data when offline; raises an informative `RuntimeError` with manual placement instructions for `data/raw/airline-passengers.csv`.

## 2. Exploratory Data Analysis (EDA)

- Computes summary statistics (count, mean, std, quartiles, min, max, total growth factor).
- Computes annual passenger averages (`compute_yearly_summary`) to inspect long-term trend.
- Computes calendar-month averages and standard deviations (`compute_monthly_seasonality`) to quantify annual seasonality.

## 3. Stationarity Testing and Transformations

1. **Augmented Dickey-Fuller (ADF) Test:** Tests $H_0$ (unit root / non-stationary) at $\alpha = 0.05$ with `autolag="AIC"`.
2. **Variance Stabilization:** Applies natural log transformation $z_t = \ln(y_t)$ because seasonal amplitude grows proportionally with the trend.
3. **Trend Removal:** Applies first-order differencing $\Delta z_t = z_t - z_{t-1}$ (and compares against combined seasonal differencing $\Delta_{12}\Delta z_t$).
4. **ACF & PACF Diagnostics:** Inspects autocorrelation and partial autocorrelation up to lag 36 on $\Delta z_t$ to justify AR/MA and seasonal lags.

## 4. Seasonal Decomposition

- Applies **multiplicative decomposition** (`seasonal_decompose(..., model="multiplicative", period=12)`):
  $$y_t = T_t \times S_t \times \varepsilon_t$$
- Multiplicative form is selected over additive because peak-to-trough seasonal swings widen from $\sim 44\text{k}$ in 1949 to $\sim 232\text{k}$ in 1960.

## 5. Leakage-Free Feature Engineering

Implemented in `time_series.feature_engineering.build_supervised_dataset()`:

- **Lag features:** `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`.
- **Shifted rolling statistics:** `rolling_mean_3`, `rolling_std_3`, `rolling_mean_6`, `rolling_std_6`, always computed on `series.shift(1)` so $y_t$ never enters its own predictors.
- **Calendar features:** `month` ($1\text{–}12$) and `year`.
- **Missing-row handling:** Drops the initial 12 rows (`1949-01` to `1949-12`) required to populate `lag_12`, yielding 132 complete supervised rows (`1950-01` to `1960-12`).

## 6. Chronological Train/Test Alignment

To eliminate index-offset misalignment between the full 144-row series and the 132-row supervised matrix, both branches split at an explicit chronological boundary defined in `config/config.py`:

$$\text{TEST\_START\_DATE} = \text{1959-01-01}$$

- **Test set (shared across all models):** Jan 1959 – Dec 1960 (**24 months**, two complete seasonal cycles).
- **SARIMA training set:** Jan 1949 – Dec 1958 (**120 months**).
- **XGBoost training set:** Jan 1950 – Dec 1958 (**108 months** after dropping initial 12 lag rows).

Using `test_raw.index.equals(test_features.index)` guarantees every metric compares predictions over the exact same 24 test months.

## 7. Fair Model Evaluation Protocol

Forecasting models can be evaluated under two distinct operational regimes. Comparing a multi-step model directly to a one-step-ahead lagged model without distinguishing them introduces an unfair informational advantage. Therefore, this project evaluates **both models under both strategies**:

1. **Fixed-Origin Multi-Step Forecast (24-month horizon):**
   - **SARIMA:** `sarima_result.forecast(steps=24)` followed by $\exp(\cdot)$ inversion. No test-period actuals are ever observed.
   - **XGBoost (Recursive):** Starting strictly from the training history ending Dec 1958, predicts Jan 1959, feeds the predicted value into `lag_1` and rolling windows, and steps forward recursively through Dec 1960.
2. **One-Step-Ahead Rolling Forecast:**
   - **SARIMA:** Applies the frozen training-fit parameters via `sarima_result.apply(full_log)` and generates one-step-ahead filtered forecasts (`dynamic=False`) across 1959–1960 without refitting parameters.
   - **XGBoost:** Predicts `X_test` where each row `t` uses true historical values up to `t - 1`.

All forecasts are evaluated in original passenger units (thousands) using **MAE** and **RMSE**.
