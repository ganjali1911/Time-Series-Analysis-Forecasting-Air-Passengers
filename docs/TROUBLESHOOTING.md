# Troubleshooting Guide

Common setup, data, notebook, and execution issues and how to resolve them.

---

## 1. Dataset Download Fails (Offline / Firewall / Proxy)

**Symptom:**
`RuntimeError: Failed to download the Air Passengers dataset from 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv'`

**Solution:**
1. Open the URL in a browser on an internet-connected machine and download `airline-passengers.csv`.
2. Place the file at:
   ```text
   data/raw/airline-passengers.csv
   ```
3. Verify it contains two columns (`Month,Passengers`) and 144 monthly rows (`1949-01` to `1960-12`).
4. Re-run `python scripts/run_analysis.py` or `python scripts/run_forecasting.py`. The loader automatically detects the local CSV and skips downloading.

---

## 2. `ModuleNotFoundError: No module named 'time_series'` or `'config'`

**Symptom:** Importing `time_series` fails when running Python scripts or notebooks from a subdirectory.

**Solution:**
- Run scripts from the **repository root**:
  ```bash
  python scripts/run_analysis.py
  python scripts/run_forecasting.py
  ```
- Install the project in editable mode inside your active virtual environment:
  ```bash
  pip install -e .
  ```
- In notebooks, make sure the Jupyter kernel selected is the project `.venv` kernel and that the notebook starts with the repository root path cell.

---

## 3. `ValueError` During `resample("Y")` in Older vs. Newer Pandas

**Symptom:** `Invalid frequency: Y` or `FutureWarning: 'Y' is deprecated` when running old Pandas snippets.

**Cause:** Pandas 2.2+ replaced `"Y"` with `"YE"` (year-end). Our refactored `src/time_series/exploration.py` uses `df.groupby(df.index.year)` so it works cleanly across all Pandas 2.x versions without deprecation errors.

---

## 4. `xgboost` Fails to Load on Windows or macOS

**Symptom:** `XGBoostError` or missing OpenMP runtime (`libomp.dylib` on macOS, VC++ Redistributable on Windows).

**Solution:**
- **Windows:** Install the Microsoft Visual C++ Redistributable (x64) and reinstall `xgboost>=2.0.0`.
- **macOS:** Run `brew install libomp` and then `pip install --force-reinstall xgboost`.

---

## 5. Jupyter Notebook Uses the Wrong Python Environment

**Symptom:** `ImportError` inside Jupyter even though `pip install -r requirements.txt` succeeded.

**Solution:** Register your `.venv` as an IPython kernel:
```bash
python -m ipykernel install --user --name time-series-env --display-name "Python (Time Series)"
```
Then select **Python (Time Series)** in Jupyter or VS Code's kernel picker.

---

## 6. `pytest` Cannot Find Tests or Modules

**Symptom:** `ModuleNotFoundError` when running `pytest`.

**Solution:** Ensure you run `pytest` from the repository root using the virtual environment's Python (`python -m pytest`). `pyproject.toml` sets `pythonpath = ["src", "."]` automatically for `pytest`.
