"""News confirmation contract (Section 2 of the build plan plugs in here).

Rules from the blueprint (Layer I: news adjusts, rarely vetoes):
  * No news feed configured  -> NEUTRAL, the chart engine trades on its own.
  * Results within 3 days    -> hard veto.
  * Severe negative news     -> hard veto.
  * Mild negative news       -> trade allowed at reduced size.
  * A feed that exists but cannot be read -> veto (bad data blocks trading).

`as_of` makes the check point-in-time: only news published before that moment
is used, so the backtest can never see the future.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


@dataclass(frozen=True)
class NewsAssessment:
    verdict: str      # SUPPORTS / NEUTRAL / CONTRADICTS / UNAVAILABLE
    reason: str
    veto: bool
    size_factor: float = 1.0


_CACHE: dict[str, tuple[float, dict]] = {}


def _load(path: Path) -> dict:
    mtime = path.stat().st_mtime
    hit = _CACHE.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("items", []), list):
        raise ValueError("news JSON must be an object with an 'items' list")
    _CACHE[str(path)] = (mtime, payload)
    return payload


def assess_news(symbol: str, path: str | Path | None, as_of: datetime | None = None) -> NewsAssessment:
    if path is None or not Path(path).exists():
        return NewsAssessment("NEUTRAL", "No news feed configured (chart engine only)", False)
    try:
        payload = _load(Path(path))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return NewsAssessment("UNAVAILABLE", f"News file error: {exc}", True, 0.0)

    now = (as_of or datetime.now(timezone.utc))
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    sym = symbol.upper()
    mine = [i for i in payload.get("items", []) if str(i.get("symbol", "")).upper() == sym]

    for item in mine:
        rd = item.get("results_date")
        if not rd:
            continue
        try:
            d = datetime.strptime(rd, "%Y-%m-%d").date()
        except (ValueError, TypeError):
            continue
        if 0 <= (d - now.date()).days <= 3:
            return NewsAssessment("CONTRADICTS", f"Company results on {rd} (within 3 days)", True, 0.0)

    recent = []
    for item in mine:
        try:
            published = datetime.fromisoformat(str(item["published_at"]).replace("Z", "+00:00"))
        except (KeyError, ValueError, TypeError):
            continue
        if published.tzinfo is None:
            continue
        if now - timedelta(hours=48) <= published.astimezone(timezone.utc) <= now:
            recent.append(item)

    recent = [i for i in recent if i.get("verdict") in {"SUPPORTS", "NEUTRAL", "CONTRADICTS"}]
    if any(i.get("verdict") == "CONTRADICTS" and str(i.get("severity", "")).upper() == "SEVERE" for i in recent):
        return NewsAssessment("CONTRADICTS", "Severe negative news in the last 48 hours", True, 0.0)
    if any(i.get("verdict") == "CONTRADICTS" for i in recent):
        return NewsAssessment("CONTRADICTS", "Mild negative news: half size", False, 0.5)
    if recent:
        verdict = "SUPPORTS" if any(i.get("verdict") == "SUPPORTS" for i in recent) else "NEUTRAL"
        text = "; ".join(str(i.get("headline", "")) for i in recent)[:500]
        return NewsAssessment(verdict, text or verdict, False, 1.0)
    return NewsAssessment("NEUTRAL", "No news for this stock in the last 48 hours", False, 1.0)
