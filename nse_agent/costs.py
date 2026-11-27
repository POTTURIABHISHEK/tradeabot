"""Indian equity intraday trading charges (NSE cash market).

Default rates (check against your Kotak Neo contract note and change in config.py):
  brokerage      Rs 10 per executed order or 0.05% of turnover, whichever is lower
  STT            0.025% on the sell side
  NSE txn charge 0.00297% on both sides
  SEBI fee       Rs 10 per crore (0.0001%) on both sides
  stamp duty     0.003% on the buy side
  GST            18% on brokerage + exchange charge + SEBI fee
  slippage       applied to fill prices separately (see config.slippage_pct)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_flat: float = 10.0
    brokerage_pct: float = 0.05
    stt_sell_pct: float = 0.025
    exchange_pct: float = 0.00297
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.003
    gst_pct: float = 18.0
    stt_buy_pct: float = 0.0          # delivery: STT is charged on the buy side too
    dp_charge_sell: float = 0.0       # delivery: depository charge per sell order (Rs)

    def order_cost(self, price: float, qty: int, is_buy: bool) -> float:
        """Charges for one executed order (one side)."""
        turnover = abs(price) * qty
        if turnover <= 0:
            return 0.0
        brokerage = min(self.brokerage_flat, turnover * self.brokerage_pct / 100)
        exchange = turnover * self.exchange_pct / 100
        sebi = turnover * self.sebi_pct / 100
        dp = 0.0 if is_buy else self.dp_charge_sell
        gst = (brokerage + exchange + sebi + dp) * self.gst_pct / 100
        stt = turnover * (self.stt_buy_pct if is_buy else self.stt_sell_pct) / 100
        stamp = turnover * self.stamp_buy_pct / 100 if is_buy else 0.0
        return brokerage + exchange + sebi + gst + stt + stamp + dp

    def round_trip(self, entry: float, exit_: float, qty: int, side: str) -> float:
        """Total charges to open and close a position. side: BUY (long) or SELL (short)."""
        long = side == "BUY"
        return self.order_cost(entry, qty, is_buy=long) + self.order_cost(exit_, qty, is_buy=not long)


DEFAULT_COSTS = CostModel()

# Delivery (swing) trades held overnight. Kotak Neo Trade Free plan: 0.20% delivery
# brokerage (no Rs 10 cap); STT 0.1% on buy and sell; stamp duty 0.015% on buy;
# about Rs 20 depository (DP) charge per sell. Check against your contract note.
DELIVERY_COSTS = CostModel(brokerage_flat=float("inf"), brokerage_pct=0.20, stt_sell_pct=0.1,
                           stt_buy_pct=0.1, stamp_buy_pct=0.015, dp_charge_sell=20.0)
