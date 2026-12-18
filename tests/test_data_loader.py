"""Unit tests for dataset loading, date parsing, sorting, and validation."""

from __future__ import annotations

from pathlib import Path
from urllib.error import URLError

import pandas as pd
import pytest

from time_series.data_loader import (
    download_air_passengers,
    load_air_passengers,
    validate_raw_dataframe,
)


def test_load_air_passengers_sorts_chronologically(tmp_path: Path) -> None:
    """Unsorted valid CSV rows should be sorted chronologically with a DatetimeIndex."""
    csv_path = tmp_path / "air.csv"
    csv_path.write_text(
        "Month,Passengers\n1949-03,132\n1949-01,112\n1949-02,118\n",
        encoding="utf-8",
    )

    df = load_air_passengers(file_path=csv_path, download_if_missing=False)

    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.name == "Month"
    assert df.index.is_monotonic_increasing
    assert list(df["Passengers"]) == [112, 118, 132]


def test_load_missing_file_raises_when_download_disabled(tmp_path: Path) -> None:
    """Missing CSV with download_if_missing=False should raise FileNotFoundError."""
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_air_passengers(file_path=missing, download_if_missing=False)


def test_validate_rejects_missing_columns() -> None:
    """DataFrame without required columns must raise ValueError."""
    bad_df = pd.DataFrame({"Date": ["1949-01"], "Count": [112]})
    with pytest.raises(ValueError, match="missing expected columns"):
        validate_raw_dataframe(bad_df)


def test_validate_rejects_duplicate_dates() -> None:
    """Duplicate Month timestamps must raise ValueError."""
    dupe_df = pd.DataFrame(
        {"Month": ["1949-01", "1949-01", "1949-02"], "Passengers": [112, 115, 118]}
    )
    with pytest.raises(ValueError, match="duplicate dates"):
        validate_raw_dataframe(dupe_df)


def test_validate_rejects_unparseable_dates() -> None:
    """Invalid date strings must raise ValueError."""
    bad_dates = pd.DataFrame(
        {"Month": ["1949-01", "not-a-date"], "Passengers": [112, 118]}
    )
    with pytest.raises(ValueError, match="unparseable date"):
        validate_raw_dataframe(bad_dates)


def test_download_failure_raises_informative_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Network errors during download must surface manual instructions."""

    def fake_urlopen(*args, **kwargs):
        raise URLError("offline test environment")

    monkeypatch.setattr("time_series.data_loader.urlopen", fake_urlopen)

    with pytest.raises(RuntimeError, match="Manual download instructions"):
        download_air_passengers(
            url="https://example.invalid/air.csv",
            save_path=tmp_path / "air.csv",
        )
