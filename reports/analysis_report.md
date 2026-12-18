# Time Series Analysis & Forecasting — Results Report

**Dataset:** Air Passengers (`1949-01-01` to `1960-12-01`, 144 monthly observations)  
**Test Window:** `1959-01-01` to `1960-12-01` (24 months, aligned across all models)

---

## 1. Dataset Observations & EDA Findings

- **Coverage & Integrity:** 144 monthly observations with **0 missing values** and no duplicate timestamps.
- **Descriptive Statistics (Thousands of Passengers):**
  - Mean: **280.30** | Standard Deviation: **119.97**
  - Minimum: **104.00** (Nov 1949) | Median: **265.50** | Maximum: **622.00** (Jul 1960)
  - End-to-End Growth Factor (Dec 1960 / Jan 1949): **3.86x** (432k vs. 112k)
- **Yearly Trend:** Annual mean monthly passengers climbed monotonically from **126.67k** in 1949 to **476.17k** in 1960, with a slight growth moderation in 1958 (**381.00k**, up +3.4% from 1957's **368.42k**) before accelerating again in 1959 (**428.33k**, +12.4%) and 1960 (**476.17k**, +11.2%).
- **Monthly Seasonality:** Across all 12 years, travel peaks in **July** (mean **351.33k**) and **August** (mean **351.08k**) and reaches its annual trough in **November** (mean **232.83k**) and **February** (mean **235.00k**).

---

## 2. Stationarity Test Results (ADF)

Evaluated using the Augmented Dickey-Fuller test (`autolag="AIC"`, $\alpha = 0.05$):

| Series Variant | ADF Statistic | p-value | 5% Critical Value | Stationary ($\alpha = 0.05$)? | Effective Obs. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Original Series | `0.8154` | `0.9919` | `-2.8840` | No | 130 |
| Log-Transformed Series | `-1.7170` | `0.4224` | `-2.8840` | No | 130 |
| Log + 1st Difference | `-2.7171` | `0.0711` | `-2.8844` | No | 128 |
| Log + 1st + Seasonal ($m=12$) Difference | `-4.4433` | `0.0002` | `-2.8864` | **Yes** | 118 |

**Interpretation:** Taking the natural log stabilizes the expanding multiplicative variance, and first-order differencing removes the upward drift. However, because strong 12-month seasonal autocorrelation remains after first-order differencing alone ($p = 0.0711$), adding seasonal differencing ($D = 1, m = 12$) achieves clear stationarity ($p = 0.0002$). This justifies the seasonal differencing term in SARIMA.

---

## 3. Multiplicative Decomposition Observations

Decomposing `Passengers` with `model="multiplicative"` and `period=12`:
- **Trend:** Increases smoothly from **126.79k** (mid-1949 centered trend) to **475.04k** (mid-1960 centered trend).
- **Seasonal Factor:** Ranges from **0.8012** (~20% below trend in trough months) to **1.2266** (~23% above trend in peak summer months).
- **Residual Factor:** Mean **0.9982**, standard deviation **0.0334**—tightly clustered around 1.0, confirming that multiplicative trend and seasonality account for nearly all structured variation.

---

## 4. Feature Engineering Summary

- **Engineered Features (11 predictors):**
  - Lags: `lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`
  - Shifted Rolling Statistics (using `.shift(1)` before `.rolling()`): `rolling_mean_3`, `rolling_std_3`, `rolling_mean_6`, `rolling_std_6`
  - Calendar: `month`, `year`
- **Sample Alignment:** Dropping the initial 12 months (`1949`) required by `lag_12` leaves **132 supervised rows** (`1950-01` to `1960-12`).
- **Chronological Split:** Both models use the exact same test start boundary `1959-01-01` (**24 test months**: `1959-01` to `1960-12`), with **120 training months** for SARIMA (`1949–1958`) and **108 training months** for XGBoost (`1950–1958`).

---

## 5. Model Configurations

- **SARIMA `(2, 1, 2)(1, 1, 1, 12)`:** Implemented via `statsmodels` `SARIMAX` (no exogenous variables) on $\ln(\text{Passengers})$, `enforce_stationarity=False`, `enforce_invertibility=False`, `maxiter=300` (converged cleanly; $\text{AIC} = -330.97$). Predictions inverted back to passenger counts via $\exp(\cdot)$.
- **XGBoost Regressor:** `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`.

---

## 6. Calculated Model Evaluation & Comparison

Metrics computed in original units (**thousands of passengers**) over `1959-01-01` to `1960-12-01` ($N = 24$):

| Model | Forecasting Strategy | Horizon (Months) | MAE | RMSE |
| :--- | :--- | :---: | :---: | :---: |
| **SARIMA** | Fixed-Origin Multi-Step | 24 | **53.65** | **58.56** |
| **XGBoost** | Fixed-Origin Multi-Step (Recursive) | 24 | 56.21 | 63.64 |
| **SARIMA** | One-Step-Ahead Rolling | 24 | **13.27** | **17.06** |
| **XGBoost** | One-Step-Ahead Rolling | 24 | 46.00 | 60.52 |

### XGBoost Feature Importance

| Feature | Importance Score |
| :--- | :---: |
| `lag_12` | `0.4547` |
| `rolling_mean_3` | `0.2450` |
| `lag_1` | `0.1552` |
| `year` | `0.0852` |
| `rolling_mean_6` | `0.0341` |
| `lag_3`, `month`, `rolling_std_6`, `lag_6`, `rolling_std_3`, `lag_2` | `< 0.006` each |

---

## 7. Interpretation & Limitations

1. **SARIMA Outperforms XGBoost Under Both Strategies:**
   - In **one-step-ahead rolling mode**, SARIMA achieves **MAE = 13.27** and **RMSE = 17.06**, outperforming XGBoost (**MAE = 46.00**, **RMSE = 60.52**) by over 70% in MAE.
   - In **24-month fixed-origin multi-step mode**, SARIMA (**MAE = 53.65**, **RMSE = 58.56**) also beats recursive XGBoost (**MAE = 56.21**, **RMSE = 63.64**). Notably, SARIMA's multi-step error stems from the 1958 growth slowdown right before the split causing conservative 2-year projections (e.g., predicting `520.1k` vs. actual `622k` in Jul 1960), which immediately corrects when one-step-ahead observations are fed into the filter (`612.5k` vs. `622k`).
2. **Why XGBoost Struggles on Raw Trending Levels:** Decision-tree leaves average historical training targets (`1950–1958`, max = **505k**). Consequently, XGBoost never predicts above ~**495k**, leaving large peak misses in Jul–Aug 1959 (`548k`, `559k`) and Jul–Aug 1960 (`622k`, `606k`) even when `year` and `lag_1` signal upward growth.
3. **Small Dataset Limitation:** With 144 monthly observations (108 supervised training rows), complex nonlinear ML models have limited historical cycles compared to parsimonious seasonal state-space models.
