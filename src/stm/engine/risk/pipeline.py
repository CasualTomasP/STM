"""Risk pipeline: every entry signal passes, in order,

  1. circuit breakers  (kill switch, loss limits, cooldown, trade count)  -> block?
  2. trade filters     (stop validity, max stop distance, min R:R)        -> block?
  3. size              (sizing method x drawdown tier x vol target)
  4. caps              (max position, per-symbol + correlation, leverage, gross/net,
                        heat, open positions)                             -> shrink or block
  5. execution         (handled by the broker: costs, gap fills, liquidity, financing)

Exits are never blocked. Every block / shrink is logged with rule + reason.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from stm.engine.risk.profile import RiskProfile

EPS = 1e-9


@dataclass
class EntryRequest:
    symbol: str
    direction: int              # +1 long, -1 short
    is_add: bool
    entry: float                # estimated entry price (close, or limit / trigger)
    stop: float | None
    target: float | None
    size_pct: float | None
    tag: str
    signal: str                 # Long / Short / Add
    t: int
    time: object
    atr: Callable[[int], float] | None = None          # atr(n) at bar t
    realized_vol: Callable[[int], float] | None = None  # annualised vol over n bars at t
    swing: Callable[[int, float, int], float] | None = None  # swing(direction, atr_mult, atr_n)
    correlation: Callable[[str, int], float] | None = None   # corr(other_symbol, lookback)
    unit_value: float = 1.0     # account currency per quote unit (FX: 1 / price for USDJPY-style pairs)


@dataclass
class Holding:
    qty: float
    value: float          # signed
    open_risk: float


@dataclass
class PortfolioView:
    equity: float
    holdings: dict[str, Holding]
    pending: list[tuple[str, float, float]]     # (symbol, signed notional, risk) of unfilled entries
    closed_r: list[float]                        # R of closed trades so far (Kelly)
    margin_used: float = 0.0                     # CFD / FX: margin of the open positions
    margin_rate: float = 0.0                     # CFD / FX: initial margin as a share of the notional (0 = shares)


@dataclass
class Decision:
    accepted: bool
    qty: float = 0.0
    requested_qty: float = 0.0
    stop: float | None = None
    target: float | None = None
    rule: str | None = None          # rule that blocked (if blocked)
    reason: str = ""
    sized_by: str = ""
    risk: float = 0.0
    notional: float = 0.0
    actions: list[tuple[str, str, str]] = field(default_factory=list)  # (blocked|shrunk, rule, reason)


class RiskEngine:
    def __init__(self, profile: RiskProfile, starting_equity: float, *, fractional_shares: bool | None = None,
                 lot_step: float | None = None):
        self.p = profile
        self.lot_step = lot_step                      # FX: sizes are whole multiples of this many units
        self.fractional = (profile.get("sizing_method", "fractional_shares")
                           if fractional_shares is None else fractional_shares)
        self.peak = starting_equity
        self.last_equity = starting_equity
        self.drawdown = 0.0
        self.killed = False
        self.period_key: dict[str, object] = {}
        self.period_start: dict[str, float] = {}
        self.period_blocked: dict[str, bool] = {"day": False, "week": False, "month": False}
        self.trade_counts: dict[object, int] = {}
        self.loss_streak = 0
        self.cooldown_until = -1
        self.halts: list[dict] = []
        self.log: list[dict] = []
        self.notes: set[str] = set()
        self._closed_r: list[float] = []

    # -- state updates ---------------------------------------------------------
    @staticmethod
    def _keys(time) -> dict[str, object]:
        ts = time
        iso = ts.isocalendar()
        return {"day": ts.date(), "week": (iso[0], iso[1]), "month": (ts.year, ts.month)}

    def on_bar_open(self, time) -> None:
        """Roll loss-limit periods: the start equity is the last close of the previous period."""
        keys = self._keys(time)
        for name, key in keys.items():
            if self.period_key.get(name) != key:
                self.period_key[name] = key
                self.period_start[name] = self.last_equity
                self.period_blocked[name] = False

    def on_bar_close(self, t: int, time, equity: float) -> None:
        self.last_equity = equity
        self.peak = max(self.peak, equity)
        self.drawdown = (self.peak - equity) / self.peak if self.peak > 0 else 0.0
        p = self.p
        for name, rule in (("day", "daily_loss"), ("week", "weekly_loss"), ("month", "monthly_loss")):
            if not p.on(rule) or self.period_blocked[name]:
                continue
            start = self.period_start.get(name, equity)
            loss = (start - equity) / start if start > 0 else 0.0
            if loss * 100.0 >= p.get(rule, "pct") - EPS:
                self.period_blocked[name] = True
                self._halt(time, rule, f"{name} loss {loss * 100:.2f} % ≥ {p.get(rule, 'pct')} %")
        if p.on("drawdown_tiers"):
            tiers = p.rules["drawdown_tiers"]
            if not self.killed and self.drawdown * 100.0 >= tiers["kill_dd"] - EPS:
                self.killed = True
                self._halt(time, "drawdown_tiers", f"kill switch: drawdown {self.drawdown * 100:.2f} % ≥ {tiers['kill_dd']} %")
            elif self.killed and tiers["resume_dd"] > 0 and self.drawdown * 100.0 <= tiers["resume_dd"] + EPS:
                self.killed = False
                self._halt(time, "drawdown_tiers", f"resumed: drawdown back to {self.drawdown * 100:.2f} %")

    def on_trade_closed(self, pnl: float, t: int, time) -> None:
        self.loss_streak = self.loss_streak + 1 if pnl < 0 else 0
        if self.p.on("cooldown"):
            c = self.p.rules["cooldown"]
            if self.loss_streak >= c["losses"]:
                self.cooldown_until = t + c["bars"]
                self._halt(time, "cooldown", f"{self.loss_streak} losses in a row → pause {c['bars']} bars")
                self.loss_streak = 0

    def count_entry(self, time) -> None:
        if self.p.on("max_trades"):
            key = self._keys(time)[self.p.get("max_trades", "period")]
            self.trade_counts[key] = self.trade_counts.get(key, 0) + 1

    def reset_kill_switch(self) -> None:
        self.killed = False

    def _halt(self, time, rule: str, reason: str) -> None:
        self.halts.append({"time": time, "rule": rule, "reason": reason})

    # -- evaluation ----------------------------------------------------------
    def evaluate(self, req: EntryRequest, pv: PortfolioView) -> Decision:
        self._closed_r = pv.closed_r
        d = self._evaluate(req, pv)
        for action, rule, reason in d.actions:
            self.log.append({
                "time": req.time, "symbol": req.symbol, "signal": req.signal, "tag": req.tag,
                "action": action, "rule": rule, "reason": reason,
                "requested_qty": d.requested_qty, "final_qty": d.qty if d.accepted else 0.0,
            })
        return d

    def _block(self, d: Decision, rule: str, reason: str) -> Decision:
        d.accepted = False
        d.rule, d.reason = rule, reason
        d.actions.append(("blocked", rule, reason))
        return d

    def _evaluate(self, req: EntryRequest, pv: PortfolioView) -> Decision:
        p = self.p
        d = Decision(accepted=False)
        eq = pv.equity
        if eq <= 0:
            return self._block(d, "equity", "equity is zero or negative")

        # 1. circuit breakers --------------------------------------------------------
        if p.on("drawdown_tiers") and self.killed:
            return self._block(d, "drawdown_tiers", "kill switch active")
        for name, rule in (("day", "daily_loss"), ("week", "weekly_loss"), ("month", "monthly_loss")):
            if p.on(rule) and self.period_blocked[name]:
                return self._block(d, rule, f"{name} loss limit reached")
        if p.on("cooldown") and req.t <= self.cooldown_until:
            return self._block(d, "cooldown", f"cooling down until bar {self.cooldown_until}")
        if p.on("max_trades"):
            mt = p.rules["max_trades"]
            key = self._keys(req.time)[mt["period"]]
            if self.trade_counts.get(key, 0) >= mt["n"]:
                return self._block(d, "max_trades", f"{mt['n']} trades per {mt['period']} reached")

        # 2. stop + filters -------------------------------------------------------------
        entry, direction = req.entry, req.direction
        stop, target = req.stop, req.target
        if not (entry > 0 and math.isfinite(entry)):
            return self._block(d, "signal", "no valid entry price")
        if stop is not None and (stop - entry) * direction >= 0:
            return self._block(d, "signal", f"stop {stop:.4f} is on the wrong side of entry {entry:.4f}")
        if target is not None and (target - entry) * direction <= 0:
            return self._block(d, "signal", f"target {target:.4f} is on the wrong side of entry {entry:.4f}")
        if stop is None and req.size_pct is None:
            stop = self._default_stop(req)
            if stop is None:
                return self._block(d, "default_stop", "signal has no stop and default stop is off / unavailable")
        d.stop, d.target = stop, target
        rps = abs(entry - stop) if stop is not None else 0.0
        uv = req.unit_value
        if stop is not None and p.on("max_stop_distance"):
            dist = rps / entry * 100.0
            if dist > p.get("max_stop_distance", "pct") + EPS:
                return self._block(d, "max_stop_distance",
                                   f"stop {dist:.2f} % away > {p.get('max_stop_distance', 'pct')} %")
        if target is not None and stop is not None and p.on("min_reward_risk"):
            rr = abs(target - entry) / rps if rps > 0 else math.inf
            if rr < p.get("min_reward_risk", "r") - EPS:
                return self._block(d, "min_reward_risk", f"reward:risk {rr:.2f} < {p.get('min_reward_risk', 'r')}")

        # 3. size --------------------------------------------------------------------------
        entry_a, rps = entry * uv, rps * uv            # account currency per unit (uv = 1.0 for shares: unchanged)
        qty, sized_by, why = self._base_size(req, eq, entry_a, rps)
        if qty is None:
            return self._block(d, "sizing_method", why)
        mult = 1.0
        if p.on("drawdown_tiers"):
            t = p.rules["drawdown_tiers"]
            dd = self.drawdown * 100.0
            m = t["tier2_mult"] if dd >= t["tier2_dd"] - EPS else t["tier1_mult"] if dd >= t["tier1_dd"] - EPS else 1.0
            if m < 1.0:
                d.actions.append(("shrunk", "drawdown_tiers", f"drawdown {dd:.1f} % → size × {m}"))
            mult *= m
        if p.on("vol_targeting") and req.realized_vol is not None:
            vt = p.rules["vol_targeting"]
            rv = req.realized_vol(vt["lookback"])
            if rv and math.isfinite(rv) and rv > 0:
                m = (vt["target_pct"] / 100.0) / rv
                d.actions.append(("shrunk" if m < 1 else "grown", "vol_targeting",
                                  f"realised vol {rv * 100:.1f} % vs target {vt['target_pct']} % → × {m:.2f}"))
                mult *= m
        qty *= mult
        d.requested_qty = self._round(qty)
        if d.requested_qty <= 0:
            return self._block(d, "sizing_method", "size rounds to zero")

        # 4. caps ----------------------------------------------------------------------------
        qty = d.requested_qty
        held = pv.holdings.get(req.symbol)
        held_value = abs(held.value) if held else 0.0
        pend = [x for x in pv.pending if x[0] == req.symbol]
        pend_value = sum(abs(x[1]) for x in pend)
        gross = sum(abs(h.value) for h in pv.holdings.values()) + sum(abs(x[1]) for x in pv.pending)
        net = sum(h.value for h in pv.holdings.values()) + sum(x[1] for x in pv.pending)
        heat = sum(h.open_risk for h in pv.holdings.values()) + sum(x[2] for x in pv.pending)
        n_open = len(set(pv.holdings) | {x[0] for x in pv.pending})

        def cap_value(q, limit_value, existing, rule, label):
            room = limit_value - existing
            if q * entry_a <= room + EPS:
                return q
            new_q = self._round(max(room, 0.0) / entry_a)
            d.actions.append(("shrunk", rule, f"{label}: {q:g} → {new_q:g}"))
            return new_q

        if p.on("max_position"):
            qty = cap_value(qty, p.get("max_position", "pct") / 100.0 * eq, held_value + pend_value,
                            "max_position", "max position size")
        if p.on("max_per_symbol"):
            group_value = held_value + pend_value
            group = [req.symbol]
            if p.on("correlation_cap") and req.correlation is not None:
                cc = p.rules["correlation_cap"]
                for other, h in pv.holdings.items():
                    if other == req.symbol:
                        continue
                    c = req.correlation(other, cc["lookback"])
                    if c is not None and math.isfinite(c) and c > cc["threshold"]:
                        group_value += abs(h.value)
                        group.append(other)
            label = "per-symbol cap" if len(group) == 1 else f"per-symbol cap (correlated with {', '.join(group[1:])})"
            qty = cap_value(qty, p.get("max_per_symbol", "pct") / 100.0 * eq, group_value, "max_per_symbol", label)
        if p.on("leverage_cap"):
            qty = cap_value(qty, p.get("leverage_cap", "x") * eq, gross, "leverage_cap", "leverage cap")
        if p.on("gross_net"):
            gn = p.rules["gross_net"]
            qty = cap_value(qty, gn["gross_pct"] / 100.0 * eq, gross, "gross_net", "gross exposure")
            room_net = gn["net_pct"] / 100.0 * eq - net * direction
            if qty * entry_a > room_net + EPS:
                new_q = self._round(max(room_net, 0.0) / entry_a)
                d.actions.append(("shrunk", "gross_net", f"net exposure: {qty:g} → {new_q:g}"))
                qty = new_q
        if p.on("max_heat") and rps > 0:
            room = p.get("max_heat", "pct") / 100.0 * eq - heat
            if qty * rps > room + EPS:
                new_q = self._round(max(room, 0.0) / rps)
                d.actions.append(("shrunk", "max_heat", f"heat cap: {qty:g} → {new_q:g}"))
                qty = new_q
        if p.on("max_open_positions") and not req.is_add and req.symbol not in pv.holdings:
            if n_open >= p.get("max_open_positions", "n"):
                return self._block(d, "max_open_positions", f"{n_open} positions open (max {p.get('max_open_positions', 'n')})")

        if qty > 0 and pv.margin_rate > 0:
            need, free = qty * entry_a * pv.margin_rate, eq - pv.margin_used - sum(abs(x[1]) for x in pv.pending) * pv.margin_rate
            if need > free + EPS:
                return self._block(d, "margin", f"free margin {max(free, 0.0):.2f} < {need:.2f} needed")

        if qty <= 0:
            last = next((a for a in reversed(d.actions) if a[0] == "shrunk"), None)
            rule = last[1] if last else "caps"
            d.actions = [a for a in d.actions if a is not last]
            return self._block(d, rule, f"{(last[2] if last else 'cap')} (nothing left)")

        d.accepted = True
        d.qty = qty
        d.sized_by = sized_by
        d.notional = qty * entry_a
        d.risk = qty * rps
        return d

    # -- helpers ----------------------------------------------------------------------
    def _round(self, qty: float) -> float:
        if qty <= 0 or not math.isfinite(qty):
            return 0.0
        if self.lot_step:
            return float(math.floor(qty / self.lot_step + 1e-9)) * self.lot_step
        return round(qty, 6) if self.fractional else float(math.floor(qty + 1e-9))

    def _default_stop(self, req: EntryRequest) -> float | None:
        p = self.p
        if not p.on("default_stop"):
            return None
        s = p.rules["default_stop"]
        e, dirn = req.entry, req.direction
        if s["type"] == "fixed_pct":
            return e * (1.0 - dirn * s["pct"] / 100.0)
        if s["type"] == "structure" and req.swing is not None:
            lvl = req.swing(dirn, s["atr_mult"], s["atr_n"])
            if lvl is not None and math.isfinite(lvl) and (e - lvl) * dirn > 0:
                return lvl
        if req.atr is None:
            return None
        a = req.atr(s["atr_n"])
        if not (a and math.isfinite(a) and a > 0):
            return None
        return e - dirn * s["atr_mult"] * a

    def _base_size(self, req: EntryRequest, eq: float, entry: float, rps: float):
        p = self.p
        if req.size_pct is not None:
            return eq * req.size_pct / 100.0 / entry, "size_pct", ""
        sm = p.rules["sizing_method"]
        method = sm["method"]
        if method == "fixed_notional":
            return sm["notional"] / entry, method, ""
        if method == "volatility_target":
            rv = req.realized_vol(20) if req.realized_vol else math.nan
            if not (rv and math.isfinite(rv) and rv > 0):
                return None, method, "volatility target: realised volatility not available yet"
            notional = eq * (sm["position_vol_pct"] / 100.0) / rv
            return notional / entry, method, ""
        if rps <= 0:
            return None, method, "risk-based sizing needs a stop"
        risk_pct = p.get("risk_per_trade", "pct") if p.on("risk_per_trade") else None
        if method == "fractional_kelly":
            k = p.rules["kelly"]
            if len(req_r := _finite(self._closed_r)) >= k["min_trades"]:
                r = np.asarray(req_r)
                wins, losses = r[r > 0], r[r <= 0]
                if len(wins) == 0 or len(losses) == 0 or losses.mean() == 0:
                    f = 0.0 if len(wins) == 0 else k["cap_pct"] / 100.0
                else:
                    pw = len(wins) / len(r)
                    b = wins.mean() / abs(losses.mean())
                    f = pw - (1 - pw) / b
                if f <= 0:
                    return None, method, f"Kelly fraction {f:.3f} ≤ 0 (no edge in {len(r)} trades)"
                risk_pct = min(k["fraction"] * f * 100.0, k["cap_pct"])
                method = f"fractional_kelly({risk_pct:.2f}%)"
        if risk_pct is None:
            return sm["notional"] / entry, "fixed_notional (risk per trade off)", ""
        return eq * risk_pct / 100.0 / rps, method, ""


def _finite(xs):
    return [x for x in xs if x is not None and math.isfinite(x)]
