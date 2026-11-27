"""Scan OHLCV CSV files with the V14 indicator and build a latest-bar report."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import load_ohlcv
from .indicators.v14 import V14Params, compute_v14


def scan_file(path: str | Path, params: V14Params | None = None) -> dict:
    path = Path(path)
    history = load_ohlcv(path)
    result = compute_v14(history, p=params)
    last = result.iloc[-1]
    close = float(last["close"])
    distance = float(last["sl_dist"]) if pd.notna(last["sl_dist"]) else float("nan")
    buy = bool(last["buy_signal"])
    sell = bool(last["sell_signal"])
    side = "BUY" if buy else "SELL" if sell else "WAIT"
    return {
        "symbol": path.stem.upper(),
        "timestamp": result.index[-1].isoformat(),
        "close": close,
        "verdict": str(last["verdict"]),
        "signal": side,
        "score": float(last["final_score"]),
        "ml_score": float(last["ml_score"]) if pd.notna(last["ml_score"]) else None,
        "reason": str(last["disq_reason"]),
        "stop": close - distance if buy else close + distance if sell else None,
        "target_1": close + distance * params_or_default(params).rr_ratio_1 if buy else close - distance * params_or_default(params).rr_ratio_1 if sell else None,
        "target_2": close + distance * params_or_default(params).rr_ratio_2 if buy else close - distance * params_or_default(params).rr_ratio_2 if sell else None,
    }


def params_or_default(params: V14Params | None) -> V14Params:
    return params if params is not None else V14Params()


def scan_directory(directory: str | Path, params: V14Params | None = None) -> tuple[list[dict], list[dict]]:
    """Return successful scan rows and per-file errors; never silently drops a symbol."""
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {directory}")
    rows, errors = [], []
    for path in files:
        try:
            rows.append(scan_file(path, params))
        except Exception as exc:
            errors.append({"symbol": path.stem.upper(), "error": str(exc)})
    rows.sort(key=lambda row: (row["signal"] != "BUY", row["signal"] != "SELL", -row["score"]))
    return rows, errors
