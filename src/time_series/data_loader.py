"""Dataset downloading, loading, parsing, and validation utilities."""

from __future__ import annotations

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import pandas as pd

from config.config import (
    DATASET_URL,
    DATE_COLUMN,
    EXPECTED_COLUMNS,
    RAW_DATASET_PATH,
    TARGET_COLUMN,
)


def download_air_passengers(
    url: str = DATASET_URL,
    save_path: Path | str = RAW_DATASET_PATH,
    timeout: int = 15,
) -> Path:
    """Download the Air Passengers CSV dataset to ``save_path``.

    Parameters
    ----------
    url : str
        Source URL of the Air Passengers CSV file.
    save_path : Path | str
        Destination path in ``data/raw/``.
    timeout : int
        Network request timeout in seconds.

    Returns
    -------
    Path
        Path to the saved CSV file.

    Raises
    ------
    RuntimeError
        If the download fails due to network, HTTP, or filesystem issues.
    """
    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    try:
        with urlopen(url, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise RuntimeError(
                    f"Unexpected HTTP status {status} while downloading {url}."
                )
            content = response.read()
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download the Air Passengers dataset from '{url}'.\n"
            f"Reason: {exc}\n\n"
            "Manual download instructions:\n"
            f"1. Download the CSV manually from: {url}\n"
            f"2. Save it to: {destination}\n"
            "3. Ensure it contains 'Month' and 'Passengers' columns."
        ) from exc

    if not content.strip():
        raise RuntimeError(f"Downloaded file from '{url}' is empty.")

    destination.write_bytes(content)
    return destination


def validate_raw_dataframe(df: pd.DataFrame) -> None:
    """Validate structure, column names, date parsing, and duplicates of raw data.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe loaded from CSV before setting the datetime index.

    Raises
    ------
    ValueError
        If the dataset fails any structural or data-integrity check.
    """
    if df.empty:
        raise ValueError("Dataset is empty; expected monthly Air Passengers records.")

    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected columns: {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    if df[DATE_COLUMN].isna().any():
        raise ValueError(f"Column '{DATE_COLUMN}' contains missing values.")

    parsed_dates = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if parsed_dates.isna().any():
        bad_values = df.loc[parsed_dates.isna(), DATE_COLUMN].tolist()[:5]
        raise ValueError(
            f"Column '{DATE_COLUMN}' contains unparseable date values: {bad_values}"
        )

    if parsed_dates.duplicated().any():
        dupes = parsed_dates[parsed_dates.duplicated()].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Dataset contains duplicate dates: {dupes[:5]}")

    numeric_target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
    non_null_mask = df[TARGET_COLUMN].notna()
    if numeric_target[non_null_mask].isna().any():
        raise ValueError(
            f"Column '{TARGET_COLUMN}' contains non-numeric values."
        )


def load_air_passengers(
    file_path: Path | str = RAW_DATASET_PATH,
    url: str = DATASET_URL,
    download_if_missing: bool = True,
) -> pd.DataFrame:
    """Load, validate, and chronologically index the Air Passengers dataset.

    Parameters
    ----------
    file_path : Path | str
        Local CSV path to read.
    url : str
        Remote URL used only if ``file_path`` does not exist and
        ``download_if_missing`` is ``True``.
    download_if_missing : bool
        Whether to attempt downloading the CSV if ``file_path`` is missing.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame indexed by chronological ``DatetimeIndex`` named
        ``Month`` with numeric column ``Passengers``.

    Raises
    ------
    FileNotFoundError
        If the local file is absent and ``download_if_missing`` is ``False``.
    ValueError
        If dataset validation fails.
    """
    path = Path(file_path)

    if not path.exists():
        if download_if_missing:
            download_air_passengers(url=url, save_path=path)
        else:
            raise FileNotFoundError(
                f"Dataset file not found at '{path}'.\n"
                f"Please download it from '{url}' and place it at '{path}', "
                "or call load_air_passengers(download_if_missing=True)."
            )

    raw_df = pd.read_csv(path)
    validate_raw_dataframe(raw_df)

    df = raw_df[[DATE_COLUMN, TARGET_COLUMN]].copy()
    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN])
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise")

    # Ensure strictly chronological ordering regardless of file row order
    df = df.sort_values(by=DATE_COLUMN).set_index(DATE_COLUMN)
    df.index.name = DATE_COLUMN

    # Attach monthly-start frequency when the index forms a regular MS grid
    inferred_freq = pd.infer_freq(df.index)
    if inferred_freq:
        freq_str = getattr(inferred_freq, "freqstr", inferred_freq)
        df = df.asfreq(freq_str)

    return df
