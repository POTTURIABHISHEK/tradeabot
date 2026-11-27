"""Paper-trading defaults taken from the architecture blueprint.

Every number the agent uses lives here so it can be changed in one place and
tested on and off in the backtest.
"""
from dataclasses import dataclass, field
from pathlib import Path

from .costs import CostModel


@dataclass(frozen=True)
class AgentConfig:
    # ---- Layer L: money rules ----
    # Capital raised from Rs 10,000 to Rs 60,000 so a trade can actually risk the
    # full Rs 100: intraday stops are ~0.75% of price, so Rs 100 risk needs a
    # position of ~Rs 13,500-19,000. All rupee limits below are unchanged.
    capital: float = 60_000.0
    risk_per_trade: float = 100.0
    max_daily_loss: float = 200.0
    daily_profit_lock: float = 300.0
    profit_giveback_frac: float = 0.5      # close everything if day profit falls back by half
    max_daily_trades: int = 3
    max_daily_losses: int = 2
    max_weekly_loss: float = 500.0
    max_monthly_loss: float = 1_000.0
    max_position_value: float = 20_000.0   # one third of capital per stock
    max_positions: int = 3
    one_per_sector: bool = True

    # ---- stops and targets ----
    # Current research setting: wider stop (fewer shares, same Rs 100 risk,
    # lower charges), no time stop, full-size trades only. This is not a proven
    # profitable configuration: the latest 15m sample is negative, and the
    # 1h sample turns negative in its later half. Re-evaluate on fresh,
    # longer out-of-sample data before treating it as an edge.
    stop_atr_multiple: float = 1.5         # tighter stop → better R:R (was 3.0)
    structure_stop_min_atr: float = 0.5    # swing-based stop used only if 0.5-3 ATR away
    structure_stop_max_atr: float = 3.0
    reward_risk_1: float = 1.3             # bigger target vs stop (was 1.5)
    reward_risk_2: float = 2.0
    be_trail_r: float = 0.75
    target_1_fraction: float = 1.0        # exit full position at T1 — no trailing (was 0.5)
    time_stop_bars: int = 0                # 0 = off (backtest: the 3-candle time stop cut trades at a loss)
    time_stop_min_r: float = 0.2
    intraday: bool = True                  # False = swing: no 15:15 square-off
    max_hold_bars: int = 0                 # swing: exit after this many candles (0 = no limit)
    use_targets: bool = True               # False = no fixed targets: let winners run
    trail_from_entry: bool = False         # True = stop trails the close at the starting stop distance

    # ---- Layer I: confidence sets size ----
    full_size_score: float = 80.0
    half_size_score: float = 65.0
    min_size_factor: float = 0.5           # allow high-confidence half-size trades (was 1.0)
    min_score: float = 65.0                # kept for older code paths

    # ---- entry timing (no chasing) ----
    entry_valid_bars: int = 2              # limit order lives this many 15m bars
    max_entry_distance_atr: float = 0.5
    first_entry_time: str = "09:30"        # no entries in the first 15 minutes
    last_entry_time: str = "10:30"         # morning window only (09:30 - 10:30)
    squareoff_bar: str = "15:00"           # exit at the close of this bar (15:15)
    event_wait_until: str = "09:45"        # gap / event days: wait for the first 30 minutes

    # ---- market day type ----
    gap_day_pct: float = 1.0
    vix_red_level: float = 25.0
    vix_spike_pct: float = 10.0            # VIX up this much vs previous close = RED
    nifty_chop_threshold: float = 61.8
    expiry_weekday: int = 1                # NIFTY weekly expiry: Tuesday (Mon=0)
    expiry_size_factor: float = 0.5
    event_dates: tuple = ()                # "YYYY-MM-DD" days with RBI policy, Budget, etc.

    # ---- filters that can be switched off for on/off backtests ----
    use_daytype: bool = True
    use_sector: bool = True
    sector_flat_size: float = 0.5          # size when the sector index is flat (1.0 = full)
    use_htf_gate: bool = True
    use_news: bool = True

    # ---- liquidity ----
    min_daily_turnover: float = 50_000_000.0   # Rs 5 crore

    # ---- costs ----
    costs: CostModel = field(default_factory=lambda: CostModel(brokerage_flat=0.0, brokerage_pct=0.0))
    slippage_pct: float = 0.03             # per side, applied to every fill
    max_cost_share_of_t1: float = 0.20     # skip if charges eat >25% of the Target-1 profit

    # ---- files ----
    data_dir: Path = Path("market_data")
    state_db: Path = Path("nse_agent_state.sqlite3")

    # kept for compatibility with older code; the cost model above replaces it
    estimated_cost_bps_per_side: float = 10.0


DEFAULT_CONFIG = AgentConfig()

