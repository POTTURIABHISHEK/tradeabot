"""Portfolio simulator: limit-order fills, exits, money rules and the trade journal.

One code path for the backtest and for paper trading, so paper results can be
compared directly with the backtest.

Fill rules (conservative, OHLC candles only):
  * Entry is a LIMIT order at the signal candle's close, valid for 2 candles.
    It fills only if price trades THROUGH the limit (by the slippage amount);
    no chasing - if price runs away the trade is missed.
  * On the fill candle the stop is checked; targets are not credited.
  * If one candle touches both the stop and a target, the stop is assumed first.
  * Stop, time-stop and square-off exits pay slippage; targets are limit orders.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import AgentConfig, DEFAULT_CONFIG
from .news import assess_news
from .timeframes import hhmm, parse_hhmm


@dataclass
class Order:
    symbol: str
    sector: str
    side: int                  # +1 long, -1 short
    limit: float
    qty: int
    stop_dist: float
    score: float
    trigger: str
    created: pd.Timestamp
    bars_left: int
    risk: float
    day_dir: float = 0.0
    market_mode: str = ""


@dataclass
class Position:
    symbol: str
    sector: str
    side: int
    entry: float
    qty: int
    stop: float
    t1: float
    t2: float
    r: float                   # 1R in price
    opened: pd.Timestamp
    score: float
    trigger: str
    remaining: int = 0
    t1_done: bool = False
    bars_held: int = 0
    mfe: float = 0.0           # best move in our favour, in price
    mae: float = 0.0           # worst move against us, in price
    realized: float = 0.0      # net of costs
    costs: float = 0.0
    entry_cost_remaining: float = 0.0  # allocate the one entry order across partial exits
    day_dir: float = 0.0
    market_mode: str = ""
    exits: list = field(default_factory=list)

    def __post_init__(self):
        self.remaining = self.qty


class Portfolio:
    def __init__(self, config: AgentConfig = DEFAULT_CONFIG, news_file=None):
        self.cfg = config
        self.news_file = news_file
        self.slip = config.slippage_pct / 100
        self.squareoff = parse_hhmm(config.squareoff_bar)
        self.orders: dict[str, Order] = {}
        self.positions: dict[str, Position] = {}
        self.closed: list[Position] = []
        self.log: list[dict] = []          # every candidate with its decision
        self.equity_curve: list[tuple] = []
        self.realized_total = 0.0
        self._day = self._week = self._month = None
        self.day_pnl = self.week_pnl = self.month_pnl = 0.0
        self.day_losses = self.day_trades = 0
        self.day_peak = 0.0
        self.day_locked = False
        self.month_paused = False
        self.traded_today: set[str] = set()
        self.market_dir: int | None = None
        self.market_dir_bars = 0
        self.market_mode = ""

    # ------------------------------------------------------------ bookkeeping
    def _roll_calendar(self, ts: pd.Timestamp) -> None:
        d = ts.normalize()
        week = (d - pd.Timedelta(days=d.weekday()))
        month = (d.year, d.month)
        if d != self._day:
            self._day = d
            self.day_pnl = 0.0
            self.day_losses = self.day_trades = 0
            self.day_peak = 0.0
            self.day_locked = False
            self.traded_today = set()
            # A new session must earn its own 30-minute direction confirmation.
            # Do not let two bars from the prior session authorize today's entries.
            self.market_dir = None
            self.market_dir_bars = 0
            self.market_mode = ""
            # intraday: unfilled orders never carry over to a new day
            # (swing orders on daily candles stay valid for entry_valid_bars days)
            if self.cfg.intraday:
                for o in list(self.orders.values()):
                    self._log_order(o, ts, "EXPIRED", "Day ended before fill")
                self.orders.clear()
        if week != self._week:
            self._week = week
            self.week_pnl = 0.0
        if month != self._month:
            self._month = month
            self.month_pnl = 0.0
            self.month_paused = False

    def _book(self, pos: Position, ts, qty: int, price: float, reason: str) -> None:
        qty = min(qty, pos.remaining)
        if qty <= 0:
            return
        gross = pos.side * (price - pos.entry) * qty
        exit_cost = self.cfg.costs.order_cost(price, qty, is_buy=pos.side < 0)
        # Entry was one executed order, even when the position is closed in
        # several pieces. Allocate that order's actual cost across exits so a
        # flat brokerage fee is not charged again for each partial close.
        entry_cost = (pos.entry_cost_remaining if qty == pos.remaining else
                      pos.entry_cost_remaining * qty / pos.remaining)
        pos.entry_cost_remaining -= entry_cost
        net = gross - exit_cost - entry_cost
        pos.remaining -= qty
        pos.realized += net
        pos.costs += exit_cost + entry_cost
        pos.exits.append({"time": ts, "qty": qty, "price": price, "reason": reason, "net": net})
        self.day_pnl += net
        self.week_pnl += net
        self.month_pnl += net
        self.realized_total += net
        if pos.remaining == 0:
            del self.positions[pos.symbol]
            self.closed.append(pos)
            if pos.realized < 0:
                self.day_losses += 1

    def _log_order(self, o: Order, ts, status: str, reason: str) -> None:
        self.log.append({"time": ts, "symbol": o.symbol, "side": "BUY" if o.side > 0 else "SELL",
                         "trigger": o.trigger, "score": o.score, "status": status, "reason": reason})

    # ------------------------------------------------------------ per-bar steps
    def _through(self, side: int, price: float, level: float, buying: bool) -> bool:
        """Did the candle trade through `level` (by the slippage amount)?"""
        if buying:
            return price <= level * (1 - self.slip)
        return price >= level * (1 + self.slip)

    def _try_fill(self, o: Order, ts, bar) -> None:
        o_, h, l, c = bar
        long = o.side > 0
        if (long and self._through(1, l, o.limit, True)) or (not long and self._through(-1, h, o.limit, False)):
            price = min(o_, o.limit) if long else max(o_, o.limit)
            r = o.stop_dist
            pos = Position(o.symbol, o.sector, o.side, price, o.qty,
                           stop=price - o.side * r, t1=price + o.side * r * self.cfg.reward_risk_1,
                           t2=price + o.side * r * self.cfg.reward_risk_2, r=r, opened=ts,
                           score=o.score, trigger=o.trigger,
                           entry_cost_remaining=self.cfg.costs.order_cost(
                               price, o.qty, is_buy=o.side > 0))
            pos.day_dir = o.day_dir
            pos.market_mode = o.market_mode
            self.positions[o.symbol] = pos
            self.day_trades += 1
            self.traded_today.add(o.symbol)
            del self.orders[o.symbol]
            self._log_order(o, ts, "FILLED", f"Filled at {price:.2f}")
            # same candle: stop can still be hit after the fill
            if (long and l <= pos.stop) or (not long and h >= pos.stop):
                self._book(pos, ts, pos.remaining, self._adverse(pos.stop, long), "Stop (fill candle)")
            return
        o.bars_left -= 1
        if o.bars_left <= 0:
            del self.orders[o.symbol]
            self._log_order(o, ts, "MISSED", "Price did not come back to the limit (no chasing)")

    def _adverse(self, price: float, long: bool) -> float:
        return price * (1 - self.slip) if long else price * (1 + self.slip)

    def _step_position(self, pos: Position, ts, bar, t: int) -> None:
        o, h, l, c = bar
        long = pos.side > 0
        # Record whole-bar excursions for the blueprint's MAE/MFE review.
        # OHLC bars do not reveal the intrabar path, so these are diagnostics,
        # not evidence that a target was reached before a stop on the same bar.
        pos.mfe = max(pos.mfe, (h - pos.entry) if long else (pos.entry - l))
        pos.mae = max(pos.mae, (pos.entry - l) if long else (h - pos.entry))
        # 1. stop (gap through the stop fills at the open)
        if (long and l <= pos.stop) or (not long and h >= pos.stop):
            px = min(o, pos.stop) if long else max(o, pos.stop)
            is_be = pos.t1_done or (pos.stop >= pos.entry if long else pos.stop <= pos.entry)
            self._book(pos, ts, pos.remaining, self._adverse(px, long),
                       "Breakeven stop" if is_be else ("Trailing stop" if self.cfg.trail_from_entry and pos.bars_held else "Stop loss"))
            return
        # 2. target 1: book half, stop to entry
        if self.cfg.use_targets and not pos.t1_done and ((long and h >= pos.t1 * (1 + self.slip)) or (not long and l <= pos.t1 * (1 - self.slip))):
            fraction = min(max(self.cfg.target_1_fraction, 0.0), 1.0)
            q = pos.qty if fraction >= 1.0 else max(1, math.floor(pos.qty * fraction))
            pos.t1_done = True
            self._book(pos, ts, q, pos.t1, "Target 1")
            if pos.remaining == 0:
                return
            pos.stop = pos.entry
            # same candle may have come back to entry: assume the worse case
            if (long and l <= pos.entry) or (not long and h >= pos.entry):
                self._book(pos, ts, pos.remaining, pos.entry, "Breakeven stop (same candle)")
                return
        # 3. target 2
        if self.cfg.use_targets and pos.t1_done and ((long and h >= pos.t2 * (1 + self.slip)) or (not long and l <= pos.t2 * (1 - self.slip))):
            self._book(pos, ts, pos.remaining, pos.t2, "Target 2")
            return
        pos.bars_held += 1
        # 3b. early breakeven protection: once MFE reaches be_trail_r, move stop to entry (+ small slip buffer)
        be_trail_r = getattr(self.cfg, "be_trail_r", 0.75)
        if be_trail_r > 0 and not pos.t1_done and pos.mfe >= be_trail_r * pos.r:
            be_price = pos.entry + (0.05 * pos.r if long else -0.05 * pos.r)
            pos.stop = max(pos.stop, be_price) if long else min(pos.stop, be_price)
        # 4. trail the runner after T1 (1.5 R behind the close, never loosened)
        if pos.t1_done:
            trail = c - 1.5 * pos.r if long else c + 1.5 * pos.r
            pos.stop = max(pos.stop, trail) if long else min(pos.stop, trail)
        # 4b. let winners run: the stop follows the close at the starting distance (never loosened)
        if self.cfg.trail_from_entry:
            trail = c - pos.r if long else c + pos.r
            pos.stop = max(pos.stop, trail) if long else min(pos.stop, trail)
        # 5. time stop: not moving our way within N candles
        if (self.cfg.time_stop_bars and not pos.t1_done and pos.bars_held >= self.cfg.time_stop_bars
                and pos.mfe < self.cfg.time_stop_min_r * pos.r):
            self._book(pos, ts, pos.remaining, self._adverse(c, long), "Time stop")
            return
        # 6. swing: maximum holding period
        if self.cfg.max_hold_bars and pos.bars_held >= self.cfg.max_hold_bars:
            self._book(pos, ts, pos.remaining, self._adverse(c, long), "Max holding period")
            return
        # 7. intraday square-off
        if self.cfg.intraday and t >= self.squareoff:
            self._book(pos, ts, pos.remaining, self._adverse(c, long), "Square-off 15:15")

    def _unrealized(self, closes: dict) -> float:
        u = 0.0
        for p in self.positions.values():
            c = closes.get(p.symbol)
            if c is not None:
                u += p.side * (c - p.entry) * p.remaining
        return u

    # ------------------------------------------------------------ main entry point
    def on_bar(self, ts: pd.Timestamp, bars: dict, candidates: list[dict], *,
               market_dir: int | None = None, market_mode: str = "") -> list[dict]:
        """Process one 15-minute timestamp.

        bars: symbol -> (open, high, low, close) for this candle
        candidates: setups whose candle closed now (from strategy.stock_candidates)
        Returns the orders placed at this candle (what a live trader would send).
        """
        self._roll_calendar(ts)
        t = int(hhmm(pd.DatetimeIndex([ts]))[0])
        cfg = self.cfg
        if market_dir is not None:
            market_dir = int(market_dir)
            if market_dir == self.market_dir:
                self.market_dir_bars = self.market_dir_bars + 1 if market_dir else 0
            else:
                self.market_dir = market_dir
                self.market_dir_bars = 1 if market_dir else 0
            self.market_mode = market_mode

        for sym in list(self.positions):
            if sym in bars:
                pos = self.positions[sym]
                self._step_position(pos, ts, bars[sym], t)
                if sym in self.positions and market_dir is not None and cfg.use_daytype:
                    if market_mode == "RED":
                        self._book(pos, ts, pos.remaining, self._adverse(bars[sym][3], pos.side > 0),
                                   "RED market mode")
                    elif market_dir == -pos.side and self.market_dir_bars >= 2:
                        self._book(pos, ts, pos.remaining, self._adverse(bars[sym][3], pos.side > 0),
                                   "Confirmed market reversal")
        for sym in list(self.orders):
            o = self.orders[sym]
            if sym not in bars:
                continue
            if (market_dir is not None and cfg.use_daytype
                    and (market_mode == "RED" or market_dir != o.side)):
                del self.orders[sym]
                self._log_order(o, ts, "EXPIRED", "Market regime changed before fill")
                continue
            if self.cfg.intraday and t >= self.squareoff:
                del self.orders[sym]
                self._log_order(o, ts, "EXPIRED", "Too late in the day")
                continue
            # a limit tripped after this order was placed (e.g. another trade just stopped out)
            halt = self._halt_reason()
            if halt:
                del self.orders[sym]
                self._log_order(o, ts, "EXPIRED", f"Cancelled before fill: {halt}")
                continue
            self._try_fill(o, ts, bars[sym])

        closes = {s: b[3] for s, b in bars.items()}
        live_pnl = self.day_pnl + self._unrealized(closes)
        self.day_peak = max(self.day_peak, live_pnl)
        if self.day_peak >= cfg.daily_profit_lock:
            self.day_locked = True
            if self.positions and live_pnl <= self.day_peak * (1 - cfg.profit_giveback_frac):
                for sym in list(self.positions):
                    if sym in bars:
                        p = self.positions[sym]
                        self._book(p, ts, p.remaining, self._adverse(bars[sym][3], p.side > 0),
                                   "Profit give-back: close all")
        if self.month_pnl <= -cfg.max_monthly_loss:
            self.month_paused = True
        self.equity_curve.append((ts, self.realized_total + self._unrealized(closes)))

        placed = []
        for cand in sorted(candidates, key=lambda x: -x["score"]):
            decision = self._decide(cand, ts)
            self.log.append({"time": ts, "symbol": cand["symbol"], "side": cand["side"],
                             "trigger": cand["trigger"], "score": cand["score"],
                             "status": "ORDER" if decision is None else "REJECTED",
                             "reason": "Limit order placed" if decision is None else decision})
            if decision is None:
                placed.append(cand)
        return placed

    def _halt_reason(self) -> str | None:
        """Why no NEW trade may start right now (money rules), or None."""
        cfg = self.cfg
        if self.month_paused:
            return "Monthly loss limit: paused until next month"
        if self.week_pnl <= -cfg.max_weekly_loss:
            return "Weekly loss limit: stopped until Monday"
        if self.day_losses >= cfg.max_daily_losses or self.day_pnl <= -cfg.max_daily_loss:
            return "Daily loss limit reached"
        if self.day_locked:
            return "Day profit target reached (no new trades)"
        return None

    def _decide(self, cand: dict, ts) -> str | None:
        """Return a rejection reason, or None after placing the order."""
        cfg = self.cfg
        if cand["reason"] != "OK":
            return cand["reason"]
        if self.cfg.intraday and self.cfg.use_daytype and self.market_dir is not None:
            side_dir = 1 if cand["side"] == "BUY" else -1
            if self.market_mode == "RED":
                return "RED market mode"
            if self.market_dir != side_dir:
                return "Market direction does not agree"
            if self.market_dir_bars < 2:
                return "Waiting for 30-minute direction confirmation"
        sym = cand["symbol"]
        halt = self._halt_reason()
        if halt:
            return halt
        if self.day_trades + len(self.orders) >= cfg.max_daily_trades:
            return "3 trades already taken today"
        if len(self.positions) + len(self.orders) >= cfg.max_positions:
            return "All 3 slots in use"
        if sym in self.positions or sym in self.orders or sym in self.traded_today:
            return "Already traded this stock today"
        sector = cand.get("sector") or ""
        if cfg.one_per_sector and sector and any(
                p.sector == sector for p in list(self.positions.values()) + list(self.orders.values())):
            return "Sector already has a position"
        size = cand.get("size_factor", 1.0)
        if not np.isfinite(size) or size <= 0:
            return "Invalid size factor"
        if cfg.use_news:
            news = assess_news(sym, self.news_file, as_of=ts.to_pydatetime())
            if news.veto:
                return f"News veto: {news.reason}"
            size *= news.size_factor
        if not np.isfinite(size) or size < cfg.min_size_factor:
            return "Combined size too small (log only)"
        price, sd = cand["entry"], cand["stop_dist"]
        if not np.isfinite(price) or not np.isfinite(sd) or sd <= 0 or price <= 0:
            return "No valid entry price or stop"
        risk = cfg.risk_per_trade * min(size, 1.0)
        if not np.isfinite(risk) or risk <= 0:
            return "No valid risk amount"
        qty = int(min(math.floor(risk / sd), math.floor(cfg.max_position_value / price)))
        if qty < 1:
            return "Position below 1 share for the risk/capital caps"
        side = cand["side"]
        t1_profit = sd * cfg.reward_risk_1 * qty
        cost = cfg.costs.round_trip(price, price + (1 if side == "BUY" else -1) * sd * cfg.reward_risk_1, qty, side)
        if cost > cfg.max_cost_share_of_t1 * t1_profit:
            return f"Charges Rs {cost:.0f} too high vs Target-1 profit Rs {t1_profit:.0f}"
        self.orders[sym] = Order(sym, sector, 1 if side == "BUY" else -1, price, qty, sd, cand["score"],
                                 cand["trigger"], ts, cfg.entry_valid_bars, risk,
                                 day_dir=float(cand.get("day_dir", 0.0)),
                                 market_mode=str(cand.get("mode", "")))
        cand["quantity"] = qty
        return None

    # ------------------------------------------------------------ results
    def trades_frame(self) -> pd.DataFrame:
        rows = []
        for p in self.closed:
            rows.append({
                "symbol": p.symbol, "sector": p.sector, "side": "BUY" if p.side > 0 else "SELL",
                "trigger": p.trigger, "score": p.score, "opened": p.opened, "closed": p.exits[-1]["time"],
                "entry": p.entry, "qty": p.qty, "stop_dist": p.r, "net_pnl": p.realized, "costs": p.costs,
                "r_multiple": p.realized / (p.r * p.qty) if p.r and p.qty else np.nan,
                "mfe_r": p.mfe / p.r if p.r else np.nan, "mae_r": p.mae / p.r if p.r else np.nan,
                "day_dir": p.day_dir, "market_mode": p.market_mode,
                "exit_reason": " / ".join(e["reason"] for e in p.exits),
            })
        return pd.DataFrame(rows)
