"""Broker: execution costs, entry fills and protective exits on OHLC bars.

Fill rules (no lookahead):
- signals on bar t fill at the open of t+1 (market), or later for limit /
  stop entries that stay alive `valid_bars` bars;
- limit buy fills at the open if it opens at/below the limit, else at the
  limit if the bar's low reaches it (mirror for sells);
- stop (trigger) entries fill at the open on a gap through the trigger,
  else at the trigger; stop-limit needs the fill to be within the limit;
- protective stop and target inside one bar: the stop is assumed first
  (pessimistic); a gap through the stop fills at the open (gap fills on).
Costs: half the spread + slippage move each fill against you; commission is
charged on every fill. Target (limit) exits pay the spread but no slippage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from stm.engine.risk.profile import RiskProfile


FX_LOT = 100_000


class Costs:
    def __init__(self, profile: RiskProfile, instrument: str = "shares", commission_pct: float | None = None):
        self.commission_on = profile.on("commission")
        c = profile.rules["commission"]
        self.mode = c["mode"]
        self.pct = c["pct"] / 100.0
        self.per_share = c["per_share"]
        self.min_fee = c["min_fee"]
        self.half_spread = (profile.get("spread", "bps") / 2.0 / 1e4) if profile.on("spread") else 0.0
        self.slippage = (profile.get("slippage", "bps") / 1e4) if profile.on("slippage") else 0.0
        self.gap_fills = profile.on("gap_fills")
        self.liquidity = (profile.get("liquidity_cap", "pct") / 100.0) if profile.on("liquidity_cap") else None
        self.financing = (profile.get("financing", "pct") / 100.0) if profile.on("financing") else 0.0
        self.fx_per_lot = 0.0
        if instrument == "cfd":       # underlying spread + optional commission (the Backtest slider overrides it)
            self.half_spread = profile.cfd["spread_bps"] / 2.0 / 1e4
            self.commission_on, self.mode, self.min_fee = True, "pct", 0.0
            self.pct = (profile.cfd["commission_pct"] if commission_pct is None else commission_pct) / 100.0
            self.financing = 0.0      # overnight financing is charged per position by the engine
        elif instrument == "fx":      # spread comes from the quotes; commission per lot and side
            self.half_spread, self.commission_on, self.mode, self.min_fee = 0.0, True, "fx", 0.0
            self.fx_per_lot, self.financing = float(profile.fx["commission_per_lot"]), 0.0

    def price(self, raw: float, side: int, *, slip: bool = True, liquidity: float = 1.0, spread: bool = True,
              quoted: bool = False) -> float:
        """Fill price for a buy (side=+1) or sell (side=-1) at raw price. Thin markets
        (liquidity < 1, from the generator's shock layer) widen spread and slippage x 1/liquidity (max 10x).
        quoted: raw is already a bid/ask, so no extra slippage."""
        widen = min(10.0, 1.0 / max(liquidity, 0.1)) if liquidity < 1.0 else 1.0
        adj = ((self.half_spread if spread else 0.0) + (self.slippage if slip and not quoted else 0.0)) * widen
        return raw * (1.0 + side * adj)

    def fee(self, qty: float, price: float) -> float:
        if not self.commission_on:
            return 0.0
        if self.mode == "fx":
            return abs(qty) / FX_LOT * self.fx_per_lot
        f = abs(qty) * self.per_share if self.mode == "per_share" else abs(qty * price) * self.pct
        return max(f, self.min_fee) if qty else 0.0


@dataclass
class Order:
    """A pending order created from an accepted signal."""
    symbol: str
    kind: str                 # "entry" | "close"
    side: int                 # +1 buy, -1 sell
    qty: float                # absolute quantity for entries; fraction for closes
    created_bar: int
    expires_bar: int
    limit: float | None = None
    trigger: float | None = None
    stop: float | None = None
    target: float | None = None
    trail: float | None = None
    tag: str = ""
    is_add: bool = False
    shadow: bool = False
    sized_by: str = ""
    reserved_notional: float = 0.0
    reserved_risk: float = 0.0
    meta: dict = field(default_factory=dict)


def entry_fill(order: Order, o: float, h: float, lo: float) -> float | None:
    """Raw fill price of an entry order on a bar, or None if it doesn't fill."""
    side = order.side
    if order.trigger is None and order.limit is None:
        return o
    if order.trigger is not None:
        trig = order.trigger
        if side > 0:
            if o >= trig:
                px = o
            elif h >= trig:
                px = trig
            else:
                return None
        else:
            if o <= trig:
                px = o
            elif lo <= trig:
                px = trig
            else:
                return None
        if order.limit is not None:  # stop-limit: fill must be within the limit
            if (side > 0 and px > order.limit) or (side < 0 and px < order.limit):
                return None
        return px
    lim = order.limit
    if side > 0:
        if o <= lim:
            return o
        return lim if lo <= lim else None
    if o >= lim:
        return o
    return lim if h >= lim else None


@dataclass(frozen=True)
class ExitHit:
    price: float
    reason: str      # stop | trail | target
    slip: bool       # stop-type exits slip, target (limit) exits don't


def protective_exit(direction: int, stop: float | None, trail_stop: float | None, target: float | None,
                    o: float, h: float, lo: float, gap_fills: bool) -> ExitHit | None:
    """Check stop / trailing stop / target on one bar. Stop first if both are touched."""
    eff, reason = None, "stop"
    if direction > 0:
        if stop is not None:
            eff = stop
        if trail_stop is not None and (eff is None or trail_stop > eff):
            eff, reason = trail_stop, "trail"
        if eff is not None and o <= eff:
            return ExitHit(o if gap_fills else eff, reason, True)
        if target is not None and o >= target:
            return ExitHit(o, "target", False)
        if eff is not None and lo <= eff:
            return ExitHit(eff, reason, True)
        if target is not None and h >= target:
            return ExitHit(target, "target", False)
        return None
    if stop is not None:
        eff = stop
    if trail_stop is not None and (eff is None or trail_stop < eff):
        eff, reason = trail_stop, "trail"
    if eff is not None and o >= eff:
        return ExitHit(o if gap_fills else eff, reason, True)
    if target is not None and o <= target:
        return ExitHit(o, "target", False)
    if eff is not None and h >= eff:
        return ExitHit(eff, reason, True)
    if target is not None and lo <= target:
        return ExitHit(target, "target", False)
    return None


def trail_level(direction: int, trail: float | None, high_water: float, low_water: float) -> float | None:
    if trail is None or math.isnan(high_water):
        return None
    return high_water - trail if direction > 0 else low_water + trail
