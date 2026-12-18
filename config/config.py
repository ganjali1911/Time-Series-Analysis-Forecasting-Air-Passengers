"""Central configuration for the Time Series Analysis & Forecasting project."""

from pathlib import Path

# Project paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
RESULTS_DIR: Path = REPORTS_DIR / "results"

# Dataset settings
DATASET_URL: str = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
)
RAW_DATASET_FILENAME: str = "airline-passengers.csv"
RAW_DATASET_PATH: Path = RAW_DATA_DIR / RAW_DATASET_FILENAME
PROCESSED_FEATURES_PATH: Path = PROCESSED_DATA_DIR / "air_passengers_features.csv"

DATE_COLUMN: str = "Month"
TARGET_COLUMN: str = "Passengers"
EXPECTED_COLUMNS: tuple[str, str] = (DATE_COLUMN, TARGET_COLUMN)
SEASONAL_PERIOD: int = 12

# Chronological train/test split boundary
# Using 1959-01-01 as test start gives two complete calendar years (24 months:
# Jan 1959 - Dec 1960) for testing, aligned identically across SARIMA and XGBoost.
TEST_START_DATE: str = "1959-01-01"

# Feature engineering parameters
LAG_PERIODS: tuple[int, ...] = (1, 2, 3, 6, 12)
ROLLING_WINDOWS: tuple[int, ...] = (3, 6)

# SARIMA model configuration (implemented via statsmodels SARIMAX without exogenous vars)
SARIMA_ORDER: tuple[int, int, int] = (2, 1, 2)
SARIMA_SEASONAL_ORDER: tuple[int, int, int, int] = (1, 1, 1, 12)

# XGBoost model configuration
RANDOM_SEED: int = 42
XGBOOST_PARAMS: dict[str, object] = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "verbosity": 0,
}

# Plotting defaults
FIGURE_DPI: int = 150
COLOR_PALETTE: dict[str, str] = {
    "primary": "#2563EB",
    "secondary": "#7C3AED",
    "accent": "#059669",
    "warning": "#F59E0B",
    "danger": "#DC2626",
    "neutral": "#6B7280",
}
