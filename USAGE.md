# Usage Guide

Step-by-step instructions to set up, execute, and explore the **Time Series Analysis & Forecasting** project on Windows, macOS, and Linux.

---

## 1. Prerequisites

- **Python:** Version 3.10 or higher (`python --version`)
- **Git:** Optional, for cloning the repository (`git --version`)
- **Editor (optional):** VS Code with the Python and Jupyter extensions, or JupyterLab / Jupyter Notebook

## 2. Installing Python

If Python 3.10+ is not installed:
- **Windows:** Download the installer from [python.org/downloads](https://www.python.org/downloads/) and check **"Add Python to PATH"** during setup.
- **macOS:** `brew install python@3.12` (or download from python.org).
- **Linux (Ubuntu/Debian):** `sudo apt update && sudo apt install python3 python3-venv python3-pip`.

## 3. Getting the Repository

Clone via Git or extract the downloaded archive, then move into the project root directory:

```bash
cd path/to/01_Time_Series_Analysis
```

All commands below assume your terminal working directory is the **repository root**.

## 4. Creating a Virtual Environment

Create an isolated Python environment named `.venv`:

```bash
python -m venv .venv
```

## 5. Activating the Environment

### Windows (PowerShell)

```powershell
.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once, or use `.venv\Scripts\activate.bat` in Command Prompt.)*

### macOS / Linux (bash / zsh)

```bash
source .venv/bin/activate
```

Confirm your prompt shows `(.venv)` and `python --version` resolves to the virtual environment.

## 6. Installing Dependencies

Install all required packages and register the local `time_series` package:

```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## 7. Downloading or Placing the Dataset

By default, running any script or notebook automatically downloads `airline-passengers.csv` to `data/raw/airline-passengers.csv`.

If you prefer manual setup or are working offline:
1. Download the CSV from:
   `https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv`
2. Place it at:
   `data/raw/airline-passengers.csv`

## 8. Running the Python Scripts

### Exploratory, Stationarity, Decomposition & Feature Pipeline

```bash
python scripts/run_analysis.py
```

This prints EDA and ADF test summaries, exports `data/processed/air_passengers_features.csv`, saves summary tables in `reports/results/`, and generates figures `01_` through `09_` in `reports/figures/`.

### Forecasting & Model Evaluation Pipeline

```bash
python scripts/run_forecasting.py
```

This trains SARIMA and XGBoost on the aligned training period (`< 1959-01-01`), evaluates both multi-step and one-step-ahead forecasts over `1959-01` to `1960-12`, prints the comparison table, saves `reports/results/model_comparison.csv` and `forecasts.csv`, and generates figures `10_` through `16_` in `reports/figures/`.

## 9. Running the Jupyter Notebooks

### Option A: Classic Jupyter Notebook / JupyterLab

1. Register the virtual environment kernel (optional, recommended):
   ```bash
   python -m ipykernel install --user --name time-series-env --display-name "Python (Time Series)"
   ```
2. Launch Jupyter from the repository root:
   ```bash
   jupyter notebook
   ```
3. Open `notebooks/` and run the notebooks in order:
   1. `01_Time_Series_Exploration.ipynb`
   2. `02_Stationarity_and_Decomposition.ipynb`
   3. `03_Feature_Engineering.ipynb`
   4. `04_Time_Series_Forecasting.ipynb`
   5. `05_Model_Evaluation_and_Comparison.ipynb`

### Option B: VS Code

1. Open the repository folder in VS Code (`code .`).
2. Open any `.ipynb` file under `notebooks/`.
3. Click **Select Kernel** (top right) -> **Python Environments** -> choose `.venv`.
4. Click **Run All**.

## 10. Running Automated Tests

Verify the entire test suite (runs offline using synthetic data):

```bash
python -m pytest
```

## 11. Finding Generated Outputs

- **Figures (`.png`):** `reports/figures/`
- **Evaluation metrics & forecasts (`.csv` / `.json`):** `reports/results/`
- **Processed supervised features:** `data/processed/air_passengers_features.csv`
- **Results report:** `reports/analysis_report.md`

## 12. Troubleshooting

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for solutions to offline dataset download errors, path/import issues, Windows/macOS XGBoost runtime errors, and Jupyter kernel mismatches.
