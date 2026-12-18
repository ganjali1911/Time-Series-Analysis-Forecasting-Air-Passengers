# Model Documentation

This repository implements and compares two forecasting models representing classical statistical time-series modeling and supervised machine learning.

---

## 1. SARIMA (Seasonal AutoRegressive Integrated Moving Average)

### Mathematical Specification

$$\text{SARIMA}(p, d, q)(P, D, Q)_m$$

- **Non-seasonal order $(p, d, q) = (2, 1, 2)$:**
  - $p = 2$: 2 autoregressive lag terms
  - $d = 1$: 1st-order non-seasonal differencing to remove trend
  - $q = 2$: 2 moving-average error terms
- **Seasonal order $(P, D, Q, m) = (1, 1, 1, 12)$:**
  - $P = 1$: 1 seasonal autoregressive lag at $t - 12$
  - $D = 1$: 1st-order seasonal differencing ($z_t - z_{t-12}$)
  - $Q = 1$: 1 seasonal moving-average term
  - $m = 12$: 12-month annual seasonality

### Implementation Details

- **Class Used:** `statsmodels.tsa.statespace.sarimax.SARIMAX` without exogenous features (`exog=None`), which estimates a pure SARIMA model.
- **Target Scale:** Fit on $\ln(\text{Passengers})$ to stabilize multiplicative variance; forecasts are exponentiated back to passenger counts ($\exp(\hat{z}_t)$).
- **Estimation Settings:** `enforce_stationarity=False`, `enforce_invertibility=False`, fit strictly on training observations (`1949-01` to `1958-12`, 120 months).
- **Forecasting Modes:**
  1. **Fixed-Origin Multi-Step:** `sarima_result.forecast(steps=24)` forecasts all 24 months of 1959–1960 without seeing any test actuals.
  2. **One-Step-Ahead Rolling:** `sarima_result.apply(full_log).get_prediction(..., dynamic=False)` uses frozen training parameters while updating the Kalman filter state with each observed prior month $y_{t-1}$.

---

## 2. XGBoost Regressor

### Architecture & Hyperparameters

Implemented via `xgboost.XGBRegressor` (`src/time_series/model_training.py`) using fixed, reproducible settings from `config/config.py`:

| Parameter | Value | Role |
| :--- | :---: | :--- |
| `n_estimators` | `300` | Number of boosting trees |
| `max_depth` | `4` | Maximum depth per tree (limits overfitting on 108 training rows) |
| `learning_rate` | `0.05` | Step shrinkage for stable gradient updates |
| `subsample` | `0.8` | Row subsampling per tree |
| `colsample_bytree` | `0.8` | Feature subsampling per tree |
| `random_state` | `42` | Reproducible seed |

### Predictor Features (11 Columns)

- **Lags:** `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`
- **Shifted Rolling Statistics:** `rolling_mean_3`, `rolling_std_3`, `rolling_mean_6`, `rolling_std_6`
- **Calendar:** `month`, `year`

### Forecasting Modes & Trend Extrapolation Behavior

1. **One-Step-Ahead Rolling:** Uses actual lagged passenger counts from `X_test` to predict $y_t$.
2. **Fixed-Origin Multi-Step (Recursive):** Starts strictly from training history ending Dec 1958 and feeds each predicted $\hat{y}_t$ back into subsequent lag/rolling windows.

> **Important Behavioral Limitation:** Decision-tree ensembles predict piecewise-constant averages of training targets inside leaf nodes. Consequently, **XGBoost cannot extrapolate above the maximum passenger count observed in training** ($\approx 505\text{k}$ in August 1958), even when `year` increases to 1959–1960 (where summer peaks reach $559\text{k}$ and $622\text{k}$). By contrast, SARIMA's integrated differencing terms ($d=1, D=1$) naturally project upward linear/exponential growth on log scale.

---

## 3. Evaluation Metrics

- **MAE:** $\frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$ (average error in thousands of passengers).
- **RMSE:** $\sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$ (root mean squared error in thousands of passengers; penalizes peak misses more heavily).
