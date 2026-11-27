"""Run the 15m/30m/2h NSE paper-signal agent over local CSV data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import run_agent
from .config import DEFAULT_CONFIG


def main() -> int:
    parser = argparse.ArgumentParser(description="NSE three-timeframe paper-signal agent (no broker orders)")
    parser.add_argument("--data", type=Path, default=DEFAULT_CONFIG.data_dir, help="CSV data directory")
    parser.add_argument("--db", type=Path, default=DEFAULT_CONFIG.state_db, help="SQLite decision journal")
    parser.add_argument("--news", type=Path, help="Optional point-in-time news JSON file")
    parser.add_argument("--universe", type=Path, default=Path("nse_agent/universe.json"), help="Universe metadata JSON")
    parser.add_argument("--json", action="store_true", help="Print machine-readable output")
    parser.add_argument("--output", type=Path, help="Write results JSON to a file")
    args = parser.parse_args()
    try:
        plans, rejected = run_agent(args.data, state_db=args.db, news_file=args.news,
                                    universe_file=args.universe)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    report = {"mode": "PAPER_ONLY", "plans": plans, "rejected": rejected}
    serialized = json.dumps(report, indent=2, default=str)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    if args.json:
        print(serialized)
    else:
        if plans:
            print("PAPER PLANS (not orders)")
            for p in plans:
                print(f"{p['symbol']:16} {p['side']:4} qty={p['quantity']:>4} entry={p['entry']:.2f} stop={p['stop']:.2f} T1={p['target_1']:.2f} T2={p['target_2']:.2f} score={p['score']:.1f}")
        else:
            print("No approved paper plans.")
        print(f"Rejected/filtered symbols: {len(rejected)}; journal: {args.db}")
        for item in rejected:
            print(f"  {item['symbol']}: {item['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
