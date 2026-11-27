"""Kotak Neo historical data adapter (read-only; never places orders).

Uses the official SDK (pip package `kotakneoapi`, import `neo_api_client`).
Search and historical candles need only the consumer key, no trading login.

Safety rules:
  * A stock is matched only on its exact symbol in the EQ series; if that is
    not found we stop with an error instead of guessing another instrument.
  * Timestamps without a timezone are treated as India time (not UTC).
  * Candles still forming are dropped.
"""
from __future__ import annotations

import json
import time
import copy
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from .yahoo_data import _merge_save


def create_data_client(consumer_key: str):
    try:
        from neo_api_client import NeoAPI
    except ImportError as exc:
        raise RuntimeError("Kotak SDK is missing. Run 'Install Kotak Data.bat', then restart the app.") from exc
    if not consumer_key.strip():
        raise ValueError("Kotak consumer key is required")
    return NeoAPI(consumer_key=consumer_key.strip(), environment="prod")


class RateLimited(RuntimeError):
    """Kotak keeps refusing with 'rate limit' even after waiting."""


MIN_GAP_SECONDS = 1.1          # at most ~1 request per second
_last_call = [0.0]


def _is_rate_limit(err):
    e = (err or "").lower()
    return "rate limit" in e or "too many request" in e or "429" in e


def _limits_text(response) -> str:
    """Kotak's own rate-limit headers, when it sends them (the SDK puts them in 'rateLimit')."""
    if isinstance(response, dict) and response.get("rateLimit"):
        return " | Kotak limits: " + ", ".join(f"{k}={v}" for k, v in response["rateLimit"].items())
    return ""


def _retry_after(response):
    if not isinstance(response, dict):
        return None
    hdr = {str(k).lower(): v for k, v in (response.get("rateLimit") or {}).items()}
    for key in ("retry-after", "x-ratelimit-reset", "ratelimit-reset"):
        if key in hdr:
            try:
                v = float(hdr[key])
                return v if 0 < v < 3600 else None
            except ValueError:
                return None
    return None


def check_key(client) -> str:
    """Make one real read-only request. Raises if Kotak rejects the key.

    A 'rate limit' reply means the key was accepted but Kotak wants us to slow
    down, so that connects with a warning instead of failing.
    """
    today = datetime.now().date()
    try:
        resp = _call(client.historical_data, neosymbol="nse_cm|2885", interval="D",
                     from_date=(today - timedelta(days=10)).isoformat(), to_date=today.isoformat(),
                     rate_retries=0)
    except RateLimited as exc:
        return f"Connected, but Kotak is rate-limiting right now ({exc}). Wait a few minutes before fetching."
    err = _kotak_error(resp)
    if err:
        raise RuntimeError(f"Kotak rejected the request: {err}")
    return "Kotak data API connected. Consumer key is held only in memory."


def _kotak_error(response):
    """Kotak's SDK returns errors as dicts instead of raising; turn them into text."""
    if not isinstance(response, dict):
        return None
    fault = response.get("fault")
    if fault or str(response.get("status", "")).upper() == "ERROR":
        fault = fault if isinstance(fault, dict) else {}
        return f"{fault.get('code', '')}: {fault.get('message') or response.get('message') or 'error'}".strip(": ")
    for key in ("Error", "error", "errors"):
        val = response.get(key)
        if val:
            msg = response.get("message") or response.get("Reason") or ""
            if isinstance(val, (list, dict)):
                return str(val)
            return f"{val if not isinstance(val, bool) else 'error'}{(': ' + str(msg)) if msg else ''}"
    if response.get("code") in (401, 403, 424, 429, 500, 502, 503):
        return f"{response.get('code')}: {response.get('message') or response.get('error')}"
    return None


def _call(fn, *args, retries: int = 3, rate_retries: int = 4, **kwargs):
    """Call the SDK politely.

    * spaces requests at least MIN_GAP_SECONDS apart
    * retries brief network failures (e.g. 'Unable to connect to server')
    * on 'rate limit' waits (Kotak's Retry-After if given, else 20s, 40s, 60s, 90s)
      and raises RateLimited if it still refuses
    """
    net_tries = rate_tries = 0
    while True:
        gap = MIN_GAP_SECONDS - (time.monotonic() - _last_call[0])
        if gap > 0:
            time.sleep(gap)
        _last_call[0] = time.monotonic()
        try:
            resp = fn(*args, **kwargs)
        except Exception as exc:          # SDK raises ApiException on network errors
            resp, err = None, str(exc)
        else:
            err = _kotak_error(resp)
        if err and _is_rate_limit(err):
            if rate_tries >= rate_retries:
                raise RateLimited(err + _limits_text(resp))
            wait = _retry_after(resp) or (20, 40, 60, 90, 120)[min(rate_tries, 4)]
            rate_tries += 1
            time.sleep(wait)
            continue
        if err and ("connect" in err.lower() or "timeout" in err.lower()):
            net_tries += 1
            if net_tries >= retries:
                raise RuntimeError(f"Kotak not reachable after {retries} tries: {err}")
            time.sleep(2 * net_tries)
            continue
        return resp


def _records(response) -> list[dict]:
    if isinstance(response, list):
        return [r for r in response if isinstance(r, dict)]
    if isinstance(response, dict):
        err = _kotak_error(response)
        if err:
            raise RuntimeError(f"Kotak search error: {err}")
        data = response.get("data", response.get("result"))
        if isinstance(data, list):
            return [r for r in data if isinstance(r, dict)]
        return []
    raise RuntimeError("Kotak returned an unexpected instrument response")


def find_token(client, symbol: str, exchange_segment: str = "nse_cm", is_index: bool = False) -> str:
    rows = _records(_call(client.search_scrip, exchange_segment=exchange_segment, symbol=symbol.lower()))
    want = symbol.upper().replace(" ", "")
    norm = lambda v: str(v or "").upper().replace(" ", "")
    exact = [r for r in rows if norm(r.get("pSymbolName")) == want or norm(r.get("pTrdSymbol")) == want]
    if not is_index:
        eq = [r for r in exact if norm(r.get("pGroup")) == "EQ" or norm(r.get("pTrdSymbol")).endswith("-EQ")]
        exact = eq or [r for r in rows if norm(r.get("pTrdSymbol")) == f"{want}-EQ"]
    if len(exact) != 1:
        names = ", ".join(sorted({str(r.get("pTrdSymbol")) for r in rows})[:8]) or "none"
        raise RuntimeError(f"Could not match '{symbol}' to exactly one instrument (found: {names}). "
                           f"Add its 'token' in universe.json.")
    token = exact[0].get("pSymbol")
    if token is None:
        raise RuntimeError(f"Kotak instrument response omitted the token for {symbol}")
    return str(token)


def _to_time(values: pd.Series) -> pd.DatetimeIndex:
    s = pd.Series(values)
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if s.abs().max() > 1e11 else "s"
        return pd.DatetimeIndex(pd.to_datetime(s, unit=unit, utc=True)).tz_convert("Asia/Kolkata")
    idx = pd.DatetimeIndex(pd.to_datetime(s, errors="coerce"))
    if idx.tz is None:
        return idx.tz_localize("Asia/Kolkata")      # naive broker times are India time
    return idx.tz_convert("Asia/Kolkata")


def parse_candles(response) -> pd.DataFrame:
    if not isinstance(response, dict):
        raise RuntimeError("Kotak historical response was not a JSON object")
    err = _kotak_error(response)
    if err:
        raise RuntimeError(f"Kotak historical error: {err}")
    data = response.get("data", response)
    candles = data.get("candles", data.get("data", [])) if isinstance(data, dict) else data
    rows = []
    for c in candles or []:
        if isinstance(c, (list, tuple)) and len(c) >= 6:
            rows.append(list(c[:6]))
        elif isinstance(c, dict):
            get = lambda *ks: next((c[k] for k in ks if k in c), None)
            rows.append([get("time", "datetime", "timestamp", "t"), get("open", "o"), get("high", "h"),
                         get("low", "l"), get("close", "c"), get("volume", "v", "vol")])
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["datetime", "open", "high", "low", "close", "volume"])
    df.index = _to_time(df.pop("datetime"))
    df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.index = df.index.tz_localize(None)
    df.index.name = "datetime"
    return df


def fetch_history(client, token: str, interval: str, days: int, segment: str = "nse_cm",
                  chunk_days: int = 30, today: date | None = None) -> pd.DataFrame:
    today = today or datetime.now().date()
    parts = []
    end = today
    start_limit = today - timedelta(days=days)
    while end > start_limit:
        start = max(start_limit, end - timedelta(days=chunk_days - 1))
        resp = _call(client.historical_data, neosymbol=f"{segment}|{token}", interval=interval,
                     from_date=start.isoformat(), to_date=end.isoformat())
        df = parse_candles(resp)
        if df.empty and parts:
            break                       # reached the end of the broker's history
        parts.append(df)
        end = start - timedelta(days=1)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts)
    return out[~out.index.duplicated(keep="last")].sort_index()


def fetch_15m_history(client, token: str, *, today: datetime | None = None) -> pd.DataFrame:
    df = fetch_history(client, token, "15min", 59, today=(today or datetime.now()).date())
    if df.empty:
        raise RuntimeError("Kotak returned no 15-minute candles")
    return df


def expand_to_all_cash_equities(client, base_universe: dict) -> dict:
    """Build a cash-EQ universe from Kotak's current scrip master.

    Existing metadata (including known sectors and eligibility flags) is kept.
    New instruments are added with exact Kotak tokens and no guessed sector.
    """
    rows = client.search_scrip(exchange_segment="nse_cm", symbol="")
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Kotak did not return the NSE cash scrip master")

    expanded = copy.deepcopy(base_universe)
    expanded.pop("__download_all_cash_equities__", None)
    added = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        group = str(row.get("pGroup", "")).strip().upper()
        trade_symbol = str(row.get("pTrdSymbol", "")).strip().upper()
        series = str(row.get("pSeries", "")).strip().upper()
        if group != "EQ" and not trade_symbol.endswith("-EQ"):
            continue
        if series and series != "EQ":
            continue
        symbol = str(row.get("pSymbolName", "")).strip().upper()
        token = row.get("pSymbol")
        if not symbol or token is None:
            continue
        if symbol.startswith("__"):
            continue
        prior = expanded.get(symbol, {})
        if not isinstance(prior, dict):
            prior = {}
        updated = dict(prior)
        updated["token"] = str(token)
        updated["exchange_segment"] = "nse_cm"
        updated.setdefault("sector", "")
        updated.setdefault("intraday_eligible", True)
        if symbol not in expanded:
            added += 1
        expanded[symbol] = updated

    if added == 0:
        raise RuntimeError("Kotak's scrip master contained no NSE cash equity symbols")
    target = Path(__file__).with_name("universe_all_nse.json")
    target.write_text(json.dumps(expanded, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Kotak cash-EQ master: {sum(not k.startswith('__') for k in expanded)} stocks; {added} new symbols")
    return expanded


def sync_configured_universe(client, universe: dict, data_dir: str | Path, *, hourly: bool = True) -> dict:
    """Fetch NIFTY, India VIX, sector indices and every eligible stock into data_dir."""
    if universe.get("__download_all_cash_equities__"):
        universe = expand_to_all_cash_equities(client, universe)
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    targets: dict[str, tuple[str, str]] = {}
    errors = []

    def resolve(name: str, meta: dict, search: str, is_index: bool):
        try:
            token = meta.get("token") or find_token(client, search, meta.get("exchange_segment", "nse_cm"), is_index)
            targets[name] = (str(token), str(meta.get("exchange_segment", "nse_cm")))
        except Exception as exc:
            errors.append({"symbol": name, "error": str(exc)})

    for name, meta in universe.get("__indices__", {}).items():
        if meta.get("kotak") is False:
            continue
        resolve(name, meta, str(meta.get("search", name)), True)
    if "NIFTY" not in targets:
        raise RuntimeError("Could not resolve NIFTY. Add __indices__.NIFTY.token to universe.json. "
                           + "; ".join(e["error"] for e in errors))
    sectors_meta = universe.get("__sectors__", {})
    sectors = {}
    stocks = 0
    for name, meta in universe.items():
        if name.startswith("__") or not isinstance(meta, dict):
            continue
        if meta.get("intraday_eligible") is False or meta.get("asm_gsm") or meta.get("t2t") or meta.get("circuit_locked"):
            continue
        resolve(name, meta, name, False)
        stocks += 1
        sec = str(meta.get("sector", "")).upper()
        if sec and sec not in sectors:
            smeta = dict(sectors_meta.get(sec, {}))
            if meta.get("sector_token"):
                smeta.setdefault("token", meta["sector_token"])
            smeta.setdefault("search", meta.get("sector_search", sec))
            sectors[sec] = smeta
    for sec, smeta in sectors.items():
        if smeta.get("kotak") is False:      # Kotak does not list this index; Yahoo supplies it
            continue
        resolve(f"{sec}_SECTOR", smeta, str(smeta["search"]), True)

    updated = []
    state_path = root / ".kotak_sync_state.json"
    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    except Exception:
        state = {}
    today = datetime.now().date().isoformat()
    stopped = None
    for name, (token, segment) in targets.items():
        if state.get(name) == today:
            updated.append({"symbol": name, "rows": None, "last_bar": "already fetched today"})
            continue
        if stopped:
            errors.append({"symbol": name, "error": "Not fetched yet (paused for Kotak's rate limit)"})
            continue
        try:
            df15 = fetch_history(client, token, "15min", 59, segment)
            if df15.empty:
                raise RuntimeError("no 15-minute candles returned")
            rows = _merge_save(root / f"{name}.csv", df15, 15, prefer_new=True)
            if hourly and name != "INDIA_VIX":
                df60 = fetch_history(client, token, "60min", 365, segment)
                if not df60.empty:
                    _merge_save(root / "60m" / f"{name}.csv", df60, 60, prefer_new=True)
            updated.append({"symbol": name, "rows": rows, "last_bar": str(df15.index[-1])})
            state[name] = today
            state_path.write_text(json.dumps(state), encoding="utf-8")
        except RateLimited as exc:
            stopped = str(exc)
            errors.append({"symbol": name, "error": f"Paused: {exc}"})
        except Exception as exc:
            errors.append({"symbol": name, "error": str(exc)})
    result = {"updated": updated, "errors": errors, "symbols_requested": len(targets),
              "stock_universe_size": stocks}
    if stopped:
        result["paused"] = ("Kotak's rate limit was still active after waiting. Click Fetch again later: "
                            "instruments already downloaded today are skipped.")
    return result
