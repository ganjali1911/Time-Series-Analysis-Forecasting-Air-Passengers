# Dataset Documentation: Air Passengers

## Overview

| Attribute | Details |
| :--- | :--- |
| **Dataset Name** | International Airline Passengers (Air Passengers) |
| **Source URL** | `https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv` |
| **Original Publication** | Box, G. E. P., and Jenkins, G. M. (1976). *Time Series Analysis: Forecasting and Control*. Holden-Day, San Francisco. |
| **Observation Frequency** | Monthly (Monthly-Start, `MS`) |
| **Time Span** | January 1949 to December 1960 (12 full years) |
| **Record Count** | 144 observations |
| **Missing Values** | 0 |
| **Local Storage Path** | `data/raw/airline-passengers.csv` |

## Schema

| Column | Raw Type | Processed Role & Type | Units / Range | Description |
| :--- | :--- | :--- | :--- | :--- |
| `Month` | String (`YYYY-MM`) | Index (`DatetimeIndex`, freq=`MS`) | `1949-01-01` to `1960-12-01` | Month-start timestamp for each monthly aggregate |
| `Passengers` | Integer | Target (`int64` / `float64`) | Thousands of passengers (min `104`, max `622`) | Total international airline passengers carried during the month |

## Key Characteristics

1. **Strong Upward Trend:** Passenger traffic more than quadruples over the 12-year span (from an average of ~127k/month in 1949 to ~476k/month in 1960).
2. **Multiplicative Annual Seasonality:** Travel peaks consistently in July and August (Northern Hemisphere summer) and troughs in November and February. Importantly, the amplitude of seasonal swings grows in proportion to the trend level.
3. **Small Sample Size:** With only 144 total observations (120 training / 24 test), the dataset is well suited to classical seasonal state-space models (SARIMA) and illustrates important limitations of tree-based ML regressors (XGBoost) on trending series with small sample counts.

## Attribution & Licensing

The project code and documentation are released under the repository's [MIT License](../LICENSE). The Air Passengers dataset itself is a classic historical benchmark series from Box & Jenkins (1976) retrieved from the upstream mirror above; third-party dataset attribution and terms remain separate from the repository's MIT License.

## Limitations

- **Univariate:** No external covariates (ticket prices, GDP, jet-age fleet expansion, fuel shocks) are included.
- **Historical Era:** Reflects post-war commercial aviation growth (1949–1960), not modern aviation disruptions.
- **Sample Size:** 144 points is too small for data-intensive deep learning models (e.g., Transformers) without severe overfitting risk.
