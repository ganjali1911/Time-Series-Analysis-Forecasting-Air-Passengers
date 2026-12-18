# Time Series Theory and Core Concepts

This guide provides a structured, accessible reference for the theoretical foundations of Time Series Analysis and Forecasting. It expands upon the concepts introduced in `Time Series_Document.docx` with formal definitions, mathematical formulas, step-by-step numerical examples, and practical guidance.

> **Implementation Scope Note:** While this document surveys statistical, machine learning, and deep learning forecasting families for completeness, **this repository implements two representative models**: **SARIMA** (a classical seasonal statistical model, built via `statsmodels`' `SARIMAX` class) and **XGBoost** (a supervised gradient-boosted tree model). Other models such as Exponential Smoothing (ETS), Random Forest, LightGBM, LSTM, and Transformers are discussed theoretically for architectural context.

---

## Table of Contents

- [A. Introduction to Time Series](#a-introduction-to-time-series)
- [B. Components of Time Series](#b-components-of-time-series)
- [C. Stationarity and Transformations](#c-stationarity-and-transformations)
- [D. Transforming Time Series into Supervised Learning](#d-transforming-time-series-into-supervised-learning)
- [E. Feature Engineering for Time Series](#e-feature-engineering-for-time-series)
- [F. Forecasting Models](#f-forecasting-models)
- [G. Model Evaluation and Leakage Prevention](#g-model-evaluation-and-leakage-prevention)
- [H. Real-World Applications](#h-real-world-applications)

---

## A. Introduction to Time Series

### What Is Time Series Data?

- **Definition:** A time series is an ordered sequence of numerical observations recorded at successive points in time, typically at uniform intervals (hourly, daily, monthly, quarterly, or yearly):
  $$\{y_t\}_{t=1}^{T} = (y_1, y_2, \dots, y_T)$$
- **Explanation:** Unlike static snapshots (such as a table of customer profiles), every row in a time series is anchored to a timestamp $t$, and each observation $y_t$ carries information about how the system evolved up to that moment.
- **Simple Numerical Example:** Monthly passenger counts (in thousands) for the first four months of 1949:
  - $t=1$ (Jan 1949): $112$
  - $t=2$ (Feb 1949): $118$
  - $t=3$ (Mar 1949): $132$
  - $t=4$ (Apr 1949): $129$
- **Practical Application:** Tracking monthly airline demand, hourly electrical grid load, or daily retail store revenue.
- **Why It Matters in Forecasting:** Because observations arrive sequentially, forecasting relies on uncovering temporal dependence—how yesterday's and last year's values inform tomorrow's value.

### How Time Series Differs from Standard Machine Learning

- **Definition:** Standard tabular machine learning typically assumes observations are **independent and identically distributed (i.i.d.)**, whereas time series observations exhibit **serial dependence (autocorrelation)**.
- **Explanation:** In tabular loan-default prediction, Customer A's outcome does not depend on Customer B's row position, so rows can be shuffled freely. In a time series, today's temperature or passenger demand depends strongly on yesterday's value and the same month last year.
- **Why Chronological Order Matters:** Shuffling a time series destroys temporal structure, mixes past and future observations, and invalidates both lag relationships and evaluation splits.

---

## B. Components of Time Series

Real-world time series are commonly modeled as combinations of four underlying components. Depending on whether seasonal swings remain constant in magnitude or grow proportionally with the level, series are decomposed **additively** or **multiplicatively**:

$$y_t = T_t + S_t + C_t + \varepsilon_t \quad \text{(Additive)}$$
$$y_t = T_t \times S_t \times C_t \times \varepsilon_t \quad \text{(Multiplicative)}$$

where $T_t$ is trend, $S_t$ is seasonality, $C_t$ is cyclical behavior, and $\varepsilon_t$ is irregular noise. (Standard 3-way seasonal decomposition merges long-term trend and multi-year cycles into a single trend-cycle component $T_t$.)

### 1. Trend ($T_t$)

- **Definition:** The long-term upward, downward, or flat trajectory of the series over an extended horizon.
- **Explanation:** Trend reflects persistent structural growth or decline rather than short-term fluctuations.
- **Numerical Example:** Annual average passengers rising from $126.7\text{k}$ in 1949 to $476.2\text{k}$ in 1960 demonstrates a strong positive linear/exponential trend.
- **Practical Application:** Capacity planning for airport terminals and fleet purchases over a 5–10 year horizon.
- **Why It Matters in Forecasting:** Statistical models like ARIMA must remove trend (via differencing) before estimating correlations, while tree-based ML models struggle to extrapolate an unbounded trend above historical training maxima unless trend is explicitly modeled.

### 2. Seasonality ($S_t$)

- **Definition:** Predictable, repeating fluctuations occurring over a fixed, known calendar period $m$ (e.g., $m=7$ for weekly patterns in daily data, $m=12$ for annual patterns in monthly data).
- **Explanation:** Seasonality is tied strictly to calendar cycles such as summer travel peaks, December retail spikes, or weekday vs. weekend traffic.
- **Numerical Example:** Every year in the Air Passengers dataset, July and August record peak travel (e.g., $20\%$–$25\%$ above the annual average), while November dips below average.
- **Practical Application:** Staffing airline crews and scheduling seasonal inventory ahead of predictable peak months.
- **Why It Matters in Forecasting:** Capturing the seasonal period $m=12$ enables SARIMA's seasonal terms and lag-12 / calendar month features in XGBoost to anticipate recurring peaks.

### 3. Cyclical Patterns ($C_t$)

- **Definition:** Multi-year rises and falls that lack a fixed calendar period or constant duration.
- **Explanation:** Unlike seasonality (which repeats every 12 months like clockwork), business cycles, recessions, and housing expansions vary in both length (e.g., 2 to 10 years) and amplitude.
- **Numerical Example:** A 4-year economic expansion followed by an 18-month recession that depresses business travel across multiple years before recovery.
- **Practical Application:** Macroeconomic risk modeling and long-horizon capital allocation.
- **Why It Matters in Forecasting:** Because cycles do not repeat at a fixed period $m$, standard seasonal lags cannot mechanically predict turning points; external macroeconomic indicators are often needed.

### 4. Noise / Irregularity ($\varepsilon_t$)

- **Definition:** Random, unpredictable short-term variation remaining after trend, seasonality, and cycles are accounted for.
- **Explanation:** Caused by one-off shocks (severe weather, strikes, measurement noise) that carry no repeatable signal.
- **Numerical Example:** An unexpected snowstorm cutting Tuesday store sales from an expected $110$ units to $78$ units ($\varepsilon_t = -32$).
- **Practical Application:** Separating signal from noise prevents models from **overfitting** one-time anomalies.
- **Why It Matters in Forecasting:** Forecast error cannot be driven below the irreducible variance of $\varepsilon_t$; residual diagnostics verify whether any systematic pattern was missed.

---

## C. Stationarity and Transformations

### Stationary vs. Non-Stationary Data

- **Definition:** A time series is **(weakly) stationary** if its mean, variance, and autocovariance structure do not change over time:
  $$\mathbb{E}[y_t] = \mu, \quad \operatorname{Var}(y_t) = \sigma^2, \quad \operatorname{Cov}(y_t, y_{t-k}) = \gamma(k)$$
- **Explanation:** Visually, a stationary series fluctuates around a constant horizontal level with roughly constant vertical spread. A series with an upward trend (changing mean) or expanding seasonal swings (changing variance / heteroscedasticity) is **non-stationary**.
- **Numerical Example:**
  - Non-stationary: $[112, 118, 132, \dots, 432, 461, 622]$ (mean climbs continuously, seasonal spread widens from $\sim 44$ in 1949 to $\sim 232$ in 1960).
  - Stationary: Monthly log returns fluctuating around $0.008$ with stable spread $\pm 0.12$.
- **Why It Matters in Forecasting:** Classical ARIMA models assume the differenced series is stationary so that a single set of autoregressive and moving-average coefficients holds across the entire timeline.

### Augmented Dickey-Fuller (ADF) Test

- **Definition:** A formal hypothesis test for the presence of a unit root (non-stationarity) in a univariate time series.
- **Hypotheses:**
  - **Null Hypothesis ($H_0$):** The series has a unit root (is **non-stationary**).
  - **Alternative Hypothesis ($H_1$):** The series has no unit root (is **stationary**).
- **Test Equation:**
  $$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t$$
  where testing $H_0: \gamma = 0$ yields the ADF test statistic.
- **p-Value Interpretation:**
  - If $p < 0.05$ (and ADF statistic is more negative than the 5% critical value), **reject $H_0$** and treat the series as stationary.
  - If $p \ge 0.05$, **fail to reject $H_0$**; transformations such as differencing are required.
- **Practical Application:** Verifying whether $d=1$ differencing suffices before fitting SARIMA.

### Log Transformation

- **Definition:** Replacing $y_t$ with its natural logarithm $z_t = \ln(y_t)$ (for strictly positive $y_t > 0$).
- **Formula:**
  $$z_t = \ln(y_t), \qquad \hat{y}_t = \exp(\hat{z}_t)$$
- **Numerical Example:** In 1949, passengers range from $104$ to $148$ (spread $= 44$; $\ln(148) - \ln(104) = 0.353$). In 1960, passengers range from $390$ to $622$ (spread $= 232$; $\ln(622) - \ln(390) = 0.467$). The log transform compresses the $5\times$ amplitude growth into a nearly uniform spread!
- **Why It Matters in Forecasting:** Stabilizes multiplicative variance so linear statistical models (like SARIMA) treat early and late years with equal residual scale.

### First-Order Differencing

- **Definition:** Computing the period-to-period change between consecutive observations to remove a linear trend.
- **Formula:**
  $$\Delta y_t = y_t - y_{t-1}$$
  Combined with log transformation, $\Delta \ln(y_t) = \ln(y_t) - \ln(y_{t-1}) \approx \frac{y_t - y_{t-1}}{y_{t-1}}$ approximates the **month-over-month percentage growth rate**.
- **Seasonal Differencing Formula (for period $m=12$):**
  $$\Delta_{12} y_t = y_t - y_{t-12}$$
- **Numerical Example:** For $\ln(y) = [4.718, 4.771, 4.883]$, first-order differencing gives:
  - $\Delta z_2 = 4.771 - 4.718 = +0.053$ ($\approx +5.4\%$ growth)
  - $\Delta z_3 = 4.883 - 4.771 = +0.112$ ($\approx +11.9\%$ growth)
- **Why It Matters in Forecasting:** Eliminates trend drift so the transformed series fluctuates around a stable mean.

---

## D. Transforming Time Series into Supervised Learning

### The Sliding Window Approach

- **Definition:** Restructuring a sequential 1D time series into tabular `(X, y)` supervised pairs where a fixed window of $w$ past observations serves as predictor features $X_t$ and the next step $y_t$ is the target.
- **Explanation:** Standard ML models like XGBoost or Random Forest treat each row as a feature vector; they have no built-in notion of row ordering. The sliding window explicitly encodes recent history as columns.
- **Original Grocery Store Sales Example (Window Size $w = 3$):**
  Suppose daily sales are:
  `Day 1: 100, Day 2: 110, Day 3: 105, Day 4: 115, Day 5: 120`.

  | Sample Row | `Sales (t-3)` | `Sales (t-2)` | `Sales (t-1)` | Target `Sales (t)` |
  | :--- | :---: | :---: | :---: | :---: |
  | Row 1 (predicting Day 4) | 100 | 110 | 105 | **115** |
  | Row 2 (predicting Day 5) | 110 | 105 | 115 | **120** |

- **Practical Application:** Converting monthly airline passenger counts into tabular rows so gradient-boosted trees can predict $y_t$ from past months.
- **Why It Matters in Forecasting:** Bridges sequential data and tabular ML algorithms, though it reduces the usable sample count by the maximum lag/window length (e.g., 12 rows dropped when using `lag_12`).

---

## E. Feature Engineering for Time Series

### 1. Lag Features

- **Definition:** Explicit shifted copies of past target values at offset $k$:
  $$\text{lag}_k(t) = y_{t-k}$$
- **Numerical Example:** To predict March 1950 ($y = 141$): `lag_1` $= 126$ (Feb 1950), `lag_2` $= 115$ (Jan 1950), `lag_12` $= 132$ (Mar 1949).
- **Why It Matters:** `lag_1` captures short-term momentum while `lag_12` directly feeds the same month from one year earlier.

### 2. Rolling Window Statistics

- **Definition:** Summary aggregations computed over the **preceding** $w$ observations ending at $t-1$ (shifted by 1 to avoid including $y_t$ itself!):
  - **Rolling Mean:** $\bar{y}_{t-1}^{(w)} = \frac{1}{w} \sum_{i=1}^{w} y_{t-i}$
  - **Rolling Sum:** $S_{t-1}^{(w)} = \sum_{i=1}^{w} y_{t-i}$
  - **Rolling Maximum / Minimum:** $\max_{1 \le i \le w} y_{t-i}$, $\min_{1 \le i \le w} y_{t-i}$
  - **Rolling Standard Deviation:** $s_{t-1}^{(w)} = \sqrt{\frac{1}{w - 1} \sum_{i=1}^{w} \left(y_{t-i} - \bar{y}_{t-1}^{(w)}\right)^2}$
- **Numerical Example ($w = 3$ for `[100, 110, 105]` predicting Day 4):**
  - Rolling Mean $= (100 + 110 + 105) / 3 = 105.0$
  - Rolling Sum $= 315.0$
  - Rolling Max $= 110.0$, Rolling Min $= 100.0$
  - Rolling Std $= \sqrt{\frac{(100-105)^2 + (110-105)^2 + (105-105)^2}{2}} = 5.0$
- **Why Past Observations Only Must Be Used:** Calling `.rolling(w)` without `.shift(1)` includes $y_t$ inside its own predictor features—a severe form of target leakage that makes training errors artificially near zero while failing completely in live forecasting.

### 3. Calendar Features

- **Definition:** Deterministic time attributes extracted directly from the timestamp $t$ (e.g., `month`, `year`, day of week, hour, weekend/holiday flags).
- **Numerical Example:** Timestamp `1958-07-01` yields `month = 7`, `year = 1958`.
- **Why It Matters:** `month` tells the model where we are in the annual seasonal cycle, while `year` provides coarse trend context (though tree models still cannot extrapolate beyond the highest `year` seen during training).

---

## F. Forecasting Models

Forecasting algorithms span three major paradigms. In this project, **SARIMA** and **XGBoost** are implemented and evaluated; the remaining methods are outlined for comparative context.

| Paradigm | Model | Implemented in This Project? | Primary Strengths | Key Limitations |
| :--- | :--- | :---: | :--- | :--- |
| **Statistical** | **SARIMA** (via `SARIMAX`) | **Yes** | Explicit trend & seasonal differencing; extrapolates trends cleanly; strong on small univariate series | Assumes linear dynamics & stationarity after differencing |
| Statistical | ARIMA (non-seasonal) | No (extended to SARIMA) | Captures AR/I/MA structure on non-seasonal series | Cannot model fixed seasonal cycles without seasonal terms |
| Statistical | Exponential Smoothing (ETS) | No (theory only) | Weights recent observations exponentially; intuitive level/trend/seasonal state space | Limited multivariate feature integration |
| **Machine Learning** | **XGBoost** | **Yes** | Captures nonlinear feature interactions; fast; handles rich tabular features | Requires lag/rolling engineering; tree splits cannot extrapolate upward trends beyond training range |
| Machine Learning | Random Forest | No (theory only) | Robust bagging ensemble; low variance on noisy features | Same tree-based trend extrapolation limit as XGBoost |
| Machine Learning | LightGBM | No (theory only) | Fast histogram-based boosting; scales well to millions of rows | Requires careful tuning on tiny datasets ($< 200$ rows) |
| Deep Learning | LSTM | No (theory only) | Learns long-range sequential dependencies automatically | Data-hungry; prone to overfitting on 144 monthly points |
| Deep Learning | Transformers | No (theory only) | Self-attention attends across arbitrary context windows | High compute & data requirements; overkill for small univariate data |

### A. Classical Statistical Models

1. **ARIMA $(p, d, q)$:** Combines **AutoRegressive** lags of order $p$, **Integrated** differencing of order $d$, and **Moving Average** past error terms of order $q$:
   $$\left(1 - \sum_{i=1}^{p} \phi_i L^i\right)(1 - L)^d y_t = c + \left(1 + \sum_{j=1}^{q} \theta_j L^j\right)\varepsilon_t$$
   where $L$ is the backshift operator ($L y_t = y_{t-1}$).
2. **SARIMA $(p, d, q)(P, D, Q)_m$:** Extends ARIMA with seasonal autoregressive ($P$), seasonal differencing ($D$), and seasonal moving-average ($Q$) components at seasonal period $m$ (e.g., $m=12$). In `statsmodels`, pure SARIMA is fit via the `SARIMAX` class with no exogenous predictors.
3. **Exponential Smoothing (ETS):** Models Error, Trend, and Seasonality by assigning exponentially decaying weights $\alpha(1-\alpha)^k$ to older observations, prioritizing recent history.

### B. Machine Learning Models

1. **Random Forest:** Builds an ensemble of independent decision trees on bootstrapped samples and averages predictions; excels at variance reduction on tabular lag matrices.
2. **XGBoost (Extreme Gradient Boosting):** Sequentially fits regularized regression trees to the residual gradients of prior trees. Given engineered lags, rolling statistics, and calendar features, it learns nonlinear rules such as high summer seasonality combined with recent growth.
3. **LightGBM:** Uses leaf-wise tree growth and histogram binning for high throughput on large tabular forecasting datasets.

### C. Deep Learning Models

1. **LSTM (Long Short-Term Memory):** Recurrent neural network architecture using input, forget, and output gates to retain long-range sequence memory across hundreds or thousands of steps.
2. **Transformers:** Sequence architectures built on multi-head self-attention, enabling parallel modeling of distant temporal dependencies across long multivariate histories—best suited to large-scale industrial forecasting datasets rather than 144-row series.

---

## G. Model Evaluation and Leakage Prevention

### Time-Based Train/Test Splitting

- **Definition:** Partitioning the dataset at a strict chronological cutoff date $t_{\text{split}}$ so all training rows satisfy $t < t_{\text{split}}$ and all test rows satisfy $t \ge t_{\text{split}}$.
- **Why Random Splitting Fails:** Random $80/20$ shuffling places future months (e.g., August 1960) inside the training set while testing on earlier months (e.g., July 1959).

### Data Leakage and Look-Ahead Bias

- **Definition:** **Data leakage** occurs when information from outside the training boundary—or from the future target itself—influences feature construction, scaling, or model fitting. **Look-ahead bias** is the temporal form of leakage where future observations inform past predictions.
- **Examples to Guard Against:**
  1. Random train/test splitting.
  2. Computing rolling statistics without `.shift(1)` (leaks $y_t$ into $X_t$).
  3. Fitting a global scaler (min/max or mean/std) across train + test combined before splitting.
  4. Comparing a **fixed-origin multi-step** forecast (where a model predicts 24 months blindly) directly against a **one-step-ahead** forecast (where a model observes actual $y_{t-1}$ at each test month) without clearly labeling the difference.

### Evaluation Metrics: MAE and RMSE

Given $N$ test observations with actual values $y_i$ and forecasts $\hat{y}_i$:

1. **Mean Absolute Error (MAE):** Average absolute error in original units (thousands of passengers):
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$
2. **Root Mean Squared Error (RMSE):** Square root of average squared errors; penalizes large misses more heavily than MAE:
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$

- **Numerical Example:** Suppose actuals are $[400, 450, 500]$ and predictions are $[410, 430, 510]$.
  - Errors: $[-10, +20, -10]$, absolute errors: $[10, 20, 10]$.
  - $\text{MAE} = \frac{10 + 20 + 10}{3} = 13.33$ thousand passengers.
  - $\text{RMSE} = \sqrt{\frac{10^2 + 20^2 + 10^2}{3}} = \sqrt{\frac{600}{3}} = \sqrt{200} \approx 14.14$ thousand passengers.
  Notice $\text{RMSE} \ge \text{MAE}$ always; a wide gap between RMSE and MAE indicates occasional large forecast spikes.

---

## H. Real-World Applications

- **Retail and E-Commerce:** Forecasting SKU-level daily or weekly demand to optimize safety stock, prevent stockouts during holiday peaks, and minimize perishable waste.
- **Finance:** Modeling market volatility, monitoring transaction fraud sequences, forecasting cash flows, and assessing credit risk trajectories.
- **Energy Management:** Predicting hourly electricity load and renewable generation using historical consumption and weather patterns to balance power grids and prevent outages.
- **IoT and Manufacturing:** Monitoring continuous sensor streams (vibration, temperature, pressure) from industrial equipment for predictive maintenance before mechanical failure occurs.
