"""Command-line entry point for the local NSE research scanner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .indicators.v14 import V14Params
from .scanner import scan_directory


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan OHLCV CSV files with the V14 NSE signal model")
    parser.add_argument("data_dir", type=Path, help="Directory of one OHLCV CSV per symbol")
    parser.add_argument("--output", type=Path, help="Optional output CSV path")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    args = parser.parse_args()

    # No higher-timeframe series are available in this offline CSV scanner.
    # Leaving the Pine MTF gate enabled would reject shorts by default because
    # the indicator treats missing trend arrays as bullish.
    rows, errors = scan_directory(args.data_dir, V14Params(use_mtf_filter=False))
    if args.output:
        pd.DataFrame(rows).to_csv(args.output, index=False)
    if args.json:
        print(json.dumps({"results": rows, "errors": errors}, indent=2))
    elif rows:
        print(pd.DataFrame(rows).to_string(index=False))
        if errors:
            print("\nFiles skipped:")
            for item in errors:
                print(f"  {item['symbol']}: {item['error']}")
    else:
        print("No symbols could be scanned.")
        for item in errors:
            print(f"  {item['symbol']}: {item['error']}")
    return 1 if errors and not rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
