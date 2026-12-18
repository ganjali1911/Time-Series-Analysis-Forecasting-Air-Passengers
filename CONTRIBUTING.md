# Contributing Guidelines

Thank you for your interest in improving the **Time Series Analysis & Forecasting** project!

## Development Setup

1. Clone or download the repository and navigate to the project root.
2. Create and activate a Python 3.10+ virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. Install dependencies and editable package:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

## Code Quality Standards

- Follow **PEP 8** formatting and naming conventions.
- Use **Python 3.10+** type hints and `pathlib.Path` for file paths.
- Document every public function with clear NumPy-style docstrings.
- Never introduce data leakage (e.g., always shift before rolling aggregations, never fit scalers or models on test data, never use random splits for time series).
- Keep reusable logic in `src/time_series/` rather than duplicating code across notebooks or scripts.

## Testing Requirements

Before submitting any change, verify that all automated checks pass from the repository root:

```bash
python -m pytest
python scripts/run_analysis.py
python scripts/run_forecasting.py
```

Add unit tests in `tests/` using small synthetic datasets (do not make unit tests depend on network access or downloading the real dataset).
