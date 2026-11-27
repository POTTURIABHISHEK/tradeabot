"""Input loading and OHLCV validation for the offline scanner."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with a date/datetime column (or datetime index) and OHLCV fields."""
    path = Path(path)
    df = pd.read_csv(path)
    date_col = next((c for c in df.columns if c.lower() in {"date", "datetime", "timestamp", "time"}), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col)
    elif "Unnamed: 0" in df.columns:
        df["Unnamed: 0"] = pd.to_datetime(df["Unnamed: 0"], errors="coerce")
        df = df.dropna(subset=["Unnamed: 0"]).set_index("Unnamed: 0")
    else:
        raise ValueError(f"{path}: expected a date, datetime, timestamp, or time column")

    by_lower = {c.lower().strip(): c for c in df.columns}
    missing = [name for name in REQUIRED_COLUMNS if name not in by_lower]
    if missing:
        raise ValueError(f"{path}: missing OHLCV columns: {', '.join(missing)}")
    df = df.rename(columns={by_lower[name]: name for name in REQUIRED_COLUMNS})
    df = df.loc[:, list(REQUIRED_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=list(REQUIRED_COLUMNS)).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if df.empty:
        raise ValueError(f"{path}: no valid OHLCV rows")
    # Drop rows where high < low and clamp negative volume (from mock/disaster recovery sessions)
    df = df[df["high"] >= df["low"]]
    df["volume"] = df["volume"].clip(lower=0.0)
    if df.empty:
        raise ValueError(f"{path}: no valid OHLCV rows after cleaning")
    return df
