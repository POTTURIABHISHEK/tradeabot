"""The fast live feed must follow new quotes immediately (no cache): append a quote, the P&L changes."""
from datetime import date
from pathlib import Path

from nse_agent import console_data as C


def _write(path: Path, rows):
    path.write_text("ts,sym,ltp,open,high,low,prev,lstup,bid,bidq,ask,askq,vol\n" + "\n".join(rows) + "\n")


def test_live_follows_new_quotes(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LIVE", tmp_path)
    f = tmp_path / f"{date.today():%Y%m%d}_quotes.csv"
    base = ["09:15:01.0,AAA,105.0,105.0,105,105,100.0,0,0,0,0,0,1", "09:15:01.0,BBB,90.0,90.0,90,90,100.0,0,0,0,0,0,1"]
    _write(f, base + ["09:16:00.0,AAA,104.0,105.0,105,104,100.0,0,0,0,0,0,1"])
    a = C.live(60_000)
    _write(f, base + ["09:16:00.0,AAA,104.0,105.0,105,104,100.0,0,0,0,0,0,1", "09:16:05.0,AAA,100.0,105.0,105,100,100.0,0,0,0,0,0,1"])
    b = C.live(60_000)
    assert a["quote_time"] != b["quote_time"]
    assert b["live_pnl"] > a["live_pnl"]                      # AAA is a gap-up short: a lower price is a better result
    assert {p["sym"] for p in b["positions"]} == {"AAA", "BBB"}
