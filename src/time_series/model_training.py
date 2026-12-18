"""Model training wrappers for SARIMA (via SARIMAX) and XGBoost."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResultsWrapper
from xgboost import XGBRegressor

from config.config import SARIMA_ORDER, SARIMA_SEASONAL_ORDER, XGBOOST_PARAMS


def train_sarima_model(
    train_log_series: pd.Series,
    order: tuple[int, int, int] = SARIMA_ORDER,
    seasonal_order: tuple[int, int, int, int] = SARIMA_SEASONAL_ORDER,
    enforce_stationarity: bool = False,
    enforce_invertibility: bool = False,
    maxiter: int = 300,
) -> SARIMAXResultsWrapper:
    """Fit a Seasonal ARIMA (SARIMA) model on log-transformed training data.

    Uses statsmodels' ``SARIMAX`` class without exogenous variables, which
    estimates a pure SARIMA(p, d, q)(P, D, Q, m) specification.
    """
    model = SARIMAX(
        train_log_series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=enforce_stationarity,
        enforce_invertibility=enforce_invertibility,
    )
    return model.fit(disp=False, maxiter=maxiter)


def train_xgboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, object] | None = None,
) -> XGBRegressor:
    """Fit an ``XGBRegressor`` on supervised lag, rolling, and calendar features."""
    model_params = dict(XGBOOST_PARAMS)
    if params:
        model_params.update(params)

    model = XGBRegressor(**model_params)
    model.fit(X_train, y_train)
    return model


def get_xgboost_feature_importance(
    model: XGBRegressor,
    feature_names: Sequence[str],
) -> pd.Series:
    """Return sorted feature importance scores from a fitted XGBoost model."""
    importance = pd.Series(model.feature_importances_, index=list(feature_names))
    return importance.sort_values(ascending=True)
