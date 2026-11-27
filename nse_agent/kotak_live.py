"""Read-only probe of Kotak Neo's LIVE quote service: what fields come back, how fresh, how many stocks per call, how fast.

Never places or modifies an order. Writes output/kotak_quote_probe.json.
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from . import kotak_data


def _short(obj, n=1400):
    s = json.dumps(obj, default=str)
    return s if len(s) <= n else s[:n] + "...(cut)"


def live_probe(client) -> dict:
    wide = json.loads(Path("nse_agent/universe_wide.json").read_text(encoding="utf-8"))
    toks = [{"instrument_token": str(v["token"]), "exchange_segment": "nse_cm"} for v in wide.values() if v.get("token")]
    names = {str(v["token"]): k for k, v in wide.items() if v.get("token")}
    out = {"started": datetime.now().isoformat(timespec="seconds"), "sdk_has_websocket": hasattr(client, "create_websocket"), "tests": {}}

    def call(label, tokens, qt):
        t0 = time.time()
        try:
            r = kotak_data._call(client.quotes, instrument_tokens=tokens, quote_type=qt)
            err = None
        except Exception as e:
            r, err = None, str(e)[:300]
        out["tests"][label] = {"seconds": round(time.time() - t0, 2), "quote_type": qt, "n_tokens": len(tokens), "error": err,
                               "response_type": type(r).__name__, "raw_sample": _short(r) if r is not None else None}
        return r

    for qt in (None, "ltp", "ohlc", "depth", "all", "circuit_limits", "52w"):
        call(f"3 stocks, quote_type={qt}", toks[:3], qt)
    r = call("50 stocks in ONE call, ohlc", toks[:50], "ohlc")
    try:
        recs = kotak_data._records(r) if r else []
        out["tests"]["50 stocks in ONE call, ohlc"]["records_returned"] = len(recs)
    except Exception as e:
        out["tests"]["50 stocks in ONE call, ohlc"]["records_error"] = str(e)[:200]
    out["tests"]["index Nifty 50 (token 26000, nse_cm)"] = None
    call("index Nifty 50 token 26000", [{"instrument_token": "26000", "exchange_segment": "nse_cm"}], "ohlc")
    out["tests"].pop("index Nifty 50 (token 26000, nse_cm)", None)
    # freshness: poll the same 10 stocks 5 times, 2 seconds apart, and keep what changes
    polls = []
    for k in range(5):
        t0 = time.time()
        try:
            polls.append({"at": datetime.now().strftime("%H:%M:%S"), "raw": _short(kotak_data._call(client.quotes, instrument_tokens=toks[:10], quote_type="ltp"), 900),
                          "seconds": round(time.time() - t0, 2)})
        except Exception as e:
            polls.append({"at": datetime.now().strftime("%H:%M:%S"), "error": str(e)[:200]})
        time.sleep(2)
    out["tests"]["5 polls of 10 stocks, ltp"] = polls
    out["names_of_first_10"] = [names[t["instrument_token"]] for t in toks[:10]]
    out["finished"] = datetime.now().isoformat(timespec="seconds")
    Path("output").mkdir(exist_ok=True)
    Path("output/kotak_quote_probe.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def burst_probe(client) -> dict:
    """How fast can we poll? Read-only. Stops at the first refusal. Writes output/kotak_burst_probe.json."""
    wide = json.loads(Path("nse_agent/universe_wide.json").read_text(encoding="utf-8"))
    toks = [{"instrument_token": str(v["token"]), "exchange_segment": "nse_cm"} for v in wide.values() if v.get("token")]
    sets = [toks[i:i + 45] for i in range(0, 135, 45)]
    out = {"started": datetime.now().isoformat(timespec="seconds"), "phases": {}}
    for phase, gap in (("back-to-back, no delay", 0.0), ("0.25 s apart", 0.25), ("0.5 s apart", 0.5)):
        rows, stopped = [], None
        for k in range(12):
            t0 = time.time()
            try:
                r = client.quotes(instrument_tokens=sets[k % 3], quote_type="ohlc")
            except Exception as e:
                rows.append({"call": k, "error": str(e)[:200], "seconds": round(time.time() - t0, 3)})
                stopped = str(e)[:200]
                break
            ok = isinstance(r, list)
            rows.append({"call": k, "ok": ok, "records": len(r) if ok else 0, "seconds": round(time.time() - t0, 3),
                         "fault": None if ok else _short(r, 300)})
            if not ok:
                stopped = _short(r, 300)
                break
            time.sleep(gap)
        out["phases"][phase] = {"calls": rows, "stopped_because": stopped}
        if stopped:
            break
        time.sleep(3)
    out["finished"] = datetime.now().isoformat(timespec="seconds")
    Path("output/kotak_burst_probe.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out
