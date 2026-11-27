"""SQLite journal: every signal decision, the paper book and its trades.

The paper book is rebuilt on every scan by replaying the same portfolio
simulator from the paper start date, so it always matches the backtest rules.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "2"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions (
  id INTEGER PRIMARY KEY, time TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
  trigger TEXT, score REAL, status TEXT NOT NULL, reason TEXT NOT NULL,
  UNIQUE(time, symbol, side, status)
);
CREATE TABLE IF NOT EXISTS paper_orders (
  id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, sector TEXT, side TEXT NOT NULL,
  signal_time TEXT NOT NULL, limit_price REAL NOT NULL, quantity INTEGER NOT NULL,
  stop REAL NOT NULL, target_1 REAL NOT NULL, target_2 REAL NOT NULL, score REAL,
  trigger TEXT, status TEXT NOT NULL DEFAULT 'PENDING'
);
CREATE TABLE IF NOT EXISTS paper_positions (
  id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, sector TEXT, side TEXT NOT NULL,
  trigger TEXT, score REAL, opened_at TEXT NOT NULL, closed_at TEXT, entry REAL NOT NULL,
  initial_qty INTEGER NOT NULL, remaining_qty INTEGER NOT NULL, stop REAL NOT NULL,
  target_1 REAL NOT NULL, target_2 REAL NOT NULL, realized_pnl REAL NOT NULL DEFAULT 0,
  costs REAL NOT NULL DEFAULT 0, status TEXT NOT NULL, exit_reason TEXT
);
"""


class Journal:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        version = None
        if "meta" in tables:
            row = self.db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()
            version = row[0] if row else None
        if version != SCHEMA_VERSION:
            # older layout from the first prototype: start a clean journal
            for t in tables:
                self.db.execute(f'DROP TABLE IF EXISTS "{t}"')
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('schema', ?)", (SCHEMA_VERSION,))
        self.db.commit()

    # ---- paper start date ----
    def paper_start(self) -> str | None:
        row = self.db.execute("SELECT value FROM meta WHERE key='paper_start'").fetchone()
        return row[0] if row else None

    def set_paper_start(self, iso_date: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('paper_start', ?)", (iso_date,))
        self.db.commit()

    # ---- writing the replayed paper book ----
    def save_book(self, pf, log_rows: list[dict[str, Any]]) -> None:
        cfg = pf.cfg
        db = self.db
        db.execute("DELETE FROM paper_orders")
        db.execute("DELETE FROM paper_positions")
        db.execute("DELETE FROM decisions")
        for o in pf.orders.values():
            side = "BUY" if o.side > 0 else "SELL"
            db.execute("""INSERT INTO paper_orders (symbol,sector,side,signal_time,limit_price,quantity,stop,
                          target_1,target_2,score,trigger) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                       (o.symbol, o.sector, side, o.created.isoformat(), o.limit, o.qty,
                        o.limit - o.side * o.stop_dist, o.limit + o.side * o.stop_dist * cfg.reward_risk_1,
                        o.limit + o.side * o.stop_dist * cfg.reward_risk_2, o.score, o.trigger))
        for p, status in [(p, "OPEN") for p in pf.positions.values()] + [(p, "CLOSED") for p in pf.closed]:
            db.execute("""INSERT INTO paper_positions (symbol,sector,side,trigger,score,opened_at,closed_at,entry,
                          initial_qty,remaining_qty,stop,target_1,target_2,realized_pnl,costs,status,exit_reason)
                          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                       (p.symbol, p.sector, "BUY" if p.side > 0 else "SELL", p.trigger, p.score,
                        p.opened.isoformat(), p.exits[-1]["time"].isoformat() if status == "CLOSED" else None,
                        p.entry, p.qty, p.remaining, p.stop, p.t1, p.t2, p.realized, p.costs, status,
                        " / ".join(e["reason"] for e in p.exits) or None))
        db.executemany("""INSERT OR IGNORE INTO decisions (time,symbol,side,trigger,score,status,reason)
                          VALUES (?,?,?,?,?,?,?)""",
                       [(r["time"].isoformat(), r["symbol"], r["side"], r.get("trigger"), r.get("score"),
                         r["status"], r["reason"]) for r in log_rows])
        db.commit()

    def summary(self) -> dict:
        q = lambda sql: self.db.execute(sql).fetchone()[0]
        return {
            "paper_start": self.paper_start(),
            "realized_pnl": float(q("SELECT COALESCE(SUM(realized_pnl),0) FROM paper_positions") or 0),
            "open_positions": int(q("SELECT count(*) FROM paper_positions WHERE status='OPEN'")),
            "pending_orders": int(q("SELECT count(*) FROM paper_orders WHERE status='PENDING'")),
            "closed_trades": int(q("SELECT count(*) FROM paper_positions WHERE status='CLOSED'")),
        }

    def close(self) -> None:
        self.db.close()


def dumps(obj) -> str:
    return json.dumps(obj, default=str)
