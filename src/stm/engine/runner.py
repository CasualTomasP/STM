"""Event-driven bar loop over a generated market.

Per bar t (all symbols share timestamps):
  open   : roll loss-limit periods; fill pending closes, then entries;
           check protective stop / trail / target (stop first)
  close  : MAE / MFE, financing, mark to market, circuit-breaker update,
           strategy on_bar -> signals -> risk pipeline -> orders for t+1
           (or immediate fill at this close with process_orders_on_close)
End of data closes everything at the last close.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from stm.engine.broker import Costs, Order, entry_fill, protective_exit, trail_level
from stm.engine.portfolio import Portfolio
from stm.engine.risk.pipeline import EntryRequest, Holding, PortfolioView, RiskEngine
from stm.engine.risk.profile import RiskProfile, builtin
from stm.indicators import levels as ind_levels
from stm.indicators.volatility import atr as ind_atr
from stm.indicators.volatility import realized_vol as ind_rvol
from stm.engine import substeps
from stm.strategies.base import Context, PositionView, Strategy, Universe, session_close_array
from stm.strategies.signals import Add, Close, Entry, Signal, UpdateStop

INDEX = "INDEX"


@dataclass
class RunConfig:
    capital: float = 10_000.0
    short_selling: bool = True
    process_orders_on_close: bool = False
    fractional_shares: bool | None = None   # None: use the risk profile setting
    symbols: list[str] | None = None        # default: every symbol except INDEX
    start_bar: int = 0
    end_bar: int | None = None              # exclusive
    intrabar: bool = False                  # decide on the forming bar, sub-bar by sub-bar (off = one decision per closed bar)
    decision_mode: str = "per_second"       # tick replay on days with trade data: per_second | fast
    intrabar_from: str | None = None        # intrabar only on days >= this date (fine-tune: closed bars before it)
    tick_from: str | None = None            # tick replay only on days >= this date
    trades_root: str | None = None          # market_data/ folder with the trade files (None: no tick replay)
    instrument: str = "shares"              # shares | cfd | fx (fx is forced for forex markets)
    commission_pct: float | None = None     # cfd: explicit commission % (the Backtest slider); None = profile cfd.commission_pct


@dataclass
class RunResult:
    strategy: str
    params: dict
    profile: RiskProfile
    market_id: str
    symbols: list[str]
    config: dict
    trades: pd.DataFrame
    equity: pd.DataFrame
    risk_log: pd.DataFrame
    decisions: pd.DataFrame
    shadow_trades: pd.DataFrame
    halts: pd.DataFrame
    notes: list[str] = field(default_factory=list)
    timeframe: str = "1Day"
    bars_per_year: float = 252.0
    days_per_year: float = 252.0                   # the market's trading days per year

    def summary(self) -> dict:
        eq = self.equity["equity"].to_numpy()
        start = self.config["capital"]
        end = float(eq[-1]) if len(eq) else start
        full = np.concatenate(([start], eq))
        dd = float((full / np.maximum.accumulate(full) - 1.0).min())
        n = len(self.trades)
        wins = int((self.trades["pnl"] > 0).sum()) if n else 0
        return {
            "start_equity": start, "end_equity": end, "net_profit": end - start,
            "return_pct": (end / start - 1.0) * 100.0, "max_drawdown_pct": dd * 100.0,
            "trades": n, "win_rate_pct": wins / n * 100.0 if n else 0.0,
            "blocked": int((self.risk_log["action"] == "blocked").sum()) if len(self.risk_log) else 0,
            "shrunk": int((self.risk_log["action"] == "shrunk").sum()) if len(self.risk_log) else 0,
            "shadow_trades": len(self.shadow_trades),
        }


class _SymbolData:
    def __init__(self, df: pd.DataFrame, true_regime: np.ndarray | None, own: bool = False):
        col = (lambda k: np.array(df[k], dtype=float)) if own else (lambda k: df[k].to_numpy(float))   # own: rows are rewritten
        self.o = col("open")
        self.h = col("high")
        self.l = col("low")
        self.c = col("close")
        self.v = col("volume")
        # generator shock layer: liquidity 1 normal, < 1 thin, 0 halted (older markets: all 1)
        self.liq = df["liquidity"].to_numpy(float) if "liquidity" in df else np.ones(len(df))
        self.halted = (self.liq <= 0) | (self.v <= 0)
        self.true = true_regime
        self.logret = np.concatenate(([np.nan], np.diff(np.log(self.c))))
        self._atr: dict[int, np.ndarray] = {}
        self._rv: dict[int, np.ndarray] = {}
        self._swing: dict[tuple, object] = {}

    def atr(self, n: int) -> np.ndarray:
        if n not in self._atr:
            self._atr[n] = ind_atr(self.h, self.l, self.c, n)
        return self._atr[n]

    def rvol(self, n: int, ppy: float) -> np.ndarray:
        if n not in self._rv:
            self._rv[n] = ind_rvol(self.c, n, ppy)
        return self._rv[n]

    def swings(self, mult: float, n: int):
        key = (mult, n)
        if key not in self._swing:
            self._swing[key] = ind_levels.swings(self.h, self.l, self.c, mult, n)
        return self._swing[key]


def _usd_quote(sym: str) -> bool:
    return sym[-3:] == "USD"


def _regime_at(arr, t):
    if arr is None:
        return None
    v = arr[t]
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


class Engine:
    def __init__(self, market, strategy: Strategy, profile: RiskProfile | None = None,
                 config: RunConfig | None = None):
        self.market = market
        self.strategy = strategy
        self.profile = (profile or builtin("Normal"))
        self.cfg = config or RunConfig()
        meta = getattr(market, "meta", {}) or {}
        self.bars_per_year = float(meta.get("bars_per_year", 252))
        self.days_per_year = float(meta.get("days_per_year", 252))
        self.timeframe = meta.get("timeframe", "1Day")
        syms = self.cfg.symbols or [s for s in market.bars if s != INDEX]
        missing = [s for s in syms if s not in market.bars]
        if missing:
            raise ValueError(f"symbol(s) not in market: {', '.join(missing)}")
        self.symbols = syms
        ref = market.bars[syms[0]]
        lo, hi = self.cfg.start_bar, self.cfg.end_bar or len(ref)
        if not 0 <= lo < hi <= len(ref):
            raise ValueError("invalid bar range")
        self._sl = slice(lo, hi)
        ts = pd.DatetimeIndex(ref["timestamp"].iloc[self._sl])
        for s in syms:
            other = pd.DatetimeIndex(market.bars[s]["timestamp"].iloc[self._sl])
            if len(other) != len(ts) or not (other == ts).all():
                raise ValueError(f"symbol {s} is not aligned with {syms[0]}")
        self.ts = ts.to_list()                  # plain list: pandas index lookups are slow in the bar loop
        self.ts_index = ts
        self.dates = ts.normalize().to_numpy()
        self.data: dict[str, _SymbolData] = {}
        for s in syms:
            df = market.bars[s].iloc[self._sl].reset_index(drop=True)
            true = None
            if s in getattr(market, "regimes", {}):
                true = market.regimes[s]["regime"].iloc[self._sl].astype(str).to_numpy()
            self.data[s] = _SymbolData(df, true, own=self.cfg.intrabar)
        index_bars = None
        if INDEX in market.bars:
            idf = market.bars[INDEX].iloc[self._sl].reset_index(drop=True)
            index_bars = {k: (np.array(idf[k], dtype=float) if self.cfg.intrabar else idf[k].to_numpy(float))
                          for k in ("open", "high", "low", "close", "volume")}
        close_min = session_close_array(meta.get("session"), ts)
        self.ctx = {
            s: Context(s, {k: getattr(self.data[s], a) for k, a in
                           (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c"), ("volume", "v"))},
                       ts, index_bars, session=self.dates, periods_per_year=self.bars_per_year,
                       session_close_min=close_min)
            for s in syms
        }
        universe = Universe(self.ctx)
        for c in self.ctx.values():
            c.n_symbols = len(syms)
            c.universe = universe
        self.instrument = "fx" if meta.get("asset") == "forex" else self.cfg.instrument
        if self.instrument not in ("shares", "cfd", "fx"):
            raise ValueError(f"instrument must be shares, cfd or fx, got {self.instrument!r}")
        fx = self.instrument == "fx"
        self.margin_rate = {"shares": 0.0, "cfd": self.profile.cfd["margin_pct"] / 100.0,
                            "fx": self.profile.fx["margin_pct"] / 100.0}[self.instrument]
        self.margin_calls = 0
        self.costs = Costs(self.profile, self.instrument, self.cfg.commission_pct)
        self.risk = RiskEngine(self.profile, self.cfg.capital, fractional_shares=self.cfg.fractional_shares,
                               lot_step=1000.0 if fx else None)
        self.pf = Portfolio(cash=self.cfg.capital, pnl_model=fx, usd_quote=_usd_quote if fx else None)
        self.shadow = Portfolio(cash=0.0, pnl_model=fx, usd_quote=_usd_quote if fx else None)
        self.quotes: dict[str, tuple] = {}
        for sym, q in (getattr(market, "quotes", None) or {}).items():
            if sym in self.data and len(q):
                self.quotes[sym] = (q["ts"].to_numpy(dtype="datetime64[ns]").astype("int64"),
                                    q["bid"].to_numpy(float), q["ask"].to_numpy(float))
        self._tns = ts.as_unit("ns").asi8
        self.pending: list[Order] = []
        self.decisions: list[dict] = []
        self.closed_r: list[float] = []
        self.equity_rows: list[tuple] = []
        self._bar_exit: set[str] = set()      # symbols closed during the current bar (intrabar guard 2)
        self._seen: set | None = None         # intrabar: decision rows already written this bar
        self._guard: dict[str, set] = {}
        self._ib_now = False
        self.progress = None                  # optional callback(day) when a tick-replay day starts
        self._ib_start = len(self.ts) + 1
        if self.cfg.intrabar:
            self._init_intrabar(index_bars, ref, lo)

    # -- helpers ------------------------------------------------------------------
    def _decide(self, t, sym, signal, outcome, qty=0.0, rule="", reason="", tag=""):
        if self._seen is not None and outcome in ("ignored", "blocked"):     # intrabar: one row per reason per bar
            key = (sym, signal, outcome, rule, reason)
            if key in self._seen:
                return
            self._seen.add(key)
        self.decisions.append({"time": self.ts[t], "symbol": sym, "signal": signal, "tag": tag,
                               "outcome": outcome, "qty": qty, "rule": rule, "reason": reason})

    def _prices(self, t) -> dict[str, float]:
        return {s: self.data[s].c[t] for s in self.symbols}

    def _quote(self, sym: str, t: int, side: int) -> float | None:
        """Ask (buy) or bid (sell) of the last quote at or before the bar start, if the market has quotes."""
        q = self.quotes.get(sym)
        if q is None:
            return None
        i = int(np.searchsorted(q[0], self._tns[t], "right")) - 1
        return float(q[2][i] if side > 0 else q[1][i]) if i >= 0 else None

    def _half(self, sym: str, t: int) -> float | None:
        """Relative half spread of the last quote (CFD / FX fills at stops and limits pay it; None = use the profile)."""
        q = self.quotes.get(sym) if self.instrument != "shares" else None
        if q is None:
            return None
        i = int(np.searchsorted(q[0], self._tns[t], "right")) - 1
        return (q[2][i] - q[1][i]) / (q[2][i] + q[1][i]) if i >= 0 else None

    def _close_position(self, book: Portfolio, sym, raw, t, reason, *, slip=True, fraction=1.0, exit_tag="",
                        quoted=False):
        pos = book.positions.get(sym)
        if pos is None:
            return None
        side = -pos.direction
        q = self._quote(sym, t, side) if quoted else None
        h = self._half(sym, t) if q is None else None
        px = self.costs.price(raw * (1.0 + side * h) if h is not None else raw if q is None else q, side, slip=slip,
                              liquidity=float(self.data[sym].liq[t]), spread=q is None and h is None,
                              quoted=q is not None)
        qty = abs(pos.qty) * min(max(fraction, 0.0), 1.0)
        fee = self.costs.fee(qty, px)
        trade = book.close(sym, px, fee, self.ts[t], t, reason, fraction=fraction, exit_tag=exit_tag)
        if trade is not None and book is self.pf:
            self._bar_exit.add(sym)
            self.closed_r.append(trade.r)
            self.risk.on_trade_closed(trade.pnl, t, self.ts[t])
        return trade

    def _fill_entry(self, order: Order, raw: float, t: int) -> None:
        d = self.data[order.symbol]
        book = self.shadow if order.shadow else self.pf
        qty = order.qty
        if self.costs.liquidity is not None and not order.shadow:
            cap = math.floor(self.costs.liquidity * d.v[t]) if not self.risk.fractional \
                else self.costs.liquidity * d.v[t]
            if qty > cap:
                self._decide(t, order.symbol, "fill", "partial", cap, "liquidity_cap",
                             f"{qty:g} requested, {cap:g} filled (≤ {self.costs.liquidity * 100:g} % of bar volume)",
                             order.tag)
                self.risk.log.append({"time": self.ts[t], "symbol": order.symbol, "signal": "fill", "tag": order.tag,
                                      "action": "shrunk", "rule": "liquidity_cap",
                                      "reason": f"liquidity cap: {qty:g} → {cap:g}",
                                      "requested_qty": qty, "final_qty": cap})
                qty = cap
        if qty <= 0:
            return
        q = self._quote(order.symbol, t, order.side) if order.limit is None and order.trigger is None else None
        h = self._half(order.symbol, t) if q is None else None
        px = self.costs.price(raw * (1.0 + order.side * h) if h is not None else raw if q is None else q, order.side,
                              liquidity=float(d.liq[t]), spread=q is None and h is None, quoted=q is not None)
        fee = 0.0 if order.shadow else self.costs.fee(qty, px)
        book.open_or_add(order.symbol, order.side * qty, px, fee, self.ts[t], t,
                         stop=order.stop, target=order.target, trail=order.trail, tag=order.tag,
                         true_regime=_regime_at(d.true, t),
                         sized_by=order.sized_by)

    # -- open phase ----------------------------------------------------------------------
    def _process_orders(self, t: int, on_close: bool = False) -> None:
        keep = []
        # closes first so reversals free exposure before new entries
        for order in sorted(self.pending, key=lambda o: o.kind != "close"):
            if on_close and order.created_bar != t:
                keep.append(order)
                continue
            if not on_close and order.created_bar >= t:
                keep.append(order)
                continue
            d = self.data[order.symbol]
            if d.halted[t]:
                keep.append(order)            # trading halted: nothing fills, the order waits
                continue
            if order.kind == "close":
                raw = d.c[t] if on_close else d.o[t]
                book = self.shadow if order.shadow else self.pf
                self._close_position(book, order.symbol, raw, t, "exit_signal", fraction=order.qty,
                                     exit_tag=order.tag, quoted=not on_close)
                continue
            if order.is_add and order.symbol not in self.pf.positions:
                self._decide(t, order.symbol, "order", "cancelled", order.qty, "", "add order: position already closed",
                             order.tag)
                continue
            if on_close:
                if order.limit is not None or order.trigger is not None:
                    keep.append(order)        # limit / stop entries wait for the next bars
                    continue
                raw = d.c[t]
            else:
                if t > order.expires_bar:
                    self._decide(t, order.symbol, "order", "expired", order.qty, "", "limit / stop entry not filled",
                                 order.tag)
                    continue
                raw = entry_fill(order, d.o[t], d.h[t], d.l[t])
                if raw is None:
                    keep.append(order)
                    continue
            self._fill_entry(order, raw, t)
        self.pending = keep

    def _check_exits(self, t: int) -> None:
        for book in (self.pf, self.shadow):
            for sym in list(book.positions):
                pos = book.positions[sym]
                d = self.data[sym]
                if d.halted[t]:
                    continue                  # stops can't fill during a halt; they gap at the reopen
                tl = trail_level(pos.direction, pos.trail, pos.high_water, pos.low_water)
                hit = protective_exit(pos.direction, pos.stop, tl, pos.target, d.o[t], d.h[t], d.l[t],
                                      self.costs.gap_fills)
                if hit is not None:
                    self._close_position(book, sym, hit.price, t, hit.reason, slip=hit.slip)
                    if book is self.pf:
                        self._cancel_adds(t, sym)

    def _cancel_adds(self, t: int, sym: str) -> None:
        """A waiting Add must not open a fresh position once the one it scales into is gone."""
        for o in [o for o in self.pending if o.symbol == sym and o.is_add]:
            self._decide(t, sym, "order", "cancelled", o.qty, "", "add order: position closed", o.tag)
            self.pending.remove(o)

    # -- close phase ---------------------------------------------------------------------
    def _holdings(self, prices) -> dict[str, Holding]:
        return {s: Holding(p.qty, p.value(prices[s]), p.open_risk(prices[s])) for s, p in self.pf.positions.items()}

    def _request(self, t, sym, sig: Entry, direction: int, is_add: bool, name: str) -> EntryRequest:
        d = self.data[sym]
        entry = sig.limit if sig.limit is not None else sig.trigger if sig.trigger is not None else d.c[t]
        ppy = self.bars_per_year
        tt = max(t - 1, 0) if self._ib_now else t       # intrabar: sizing helpers read the last closed bar

        def corr(other, lookback):
            lo = max(1, tt - lookback + 1)
            a, b = d.logret[lo:tt + 1], self.data[other].logret[lo:tt + 1]
            if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
                return None
            return float(np.corrcoef(a, b)[0, 1])

        def swing(dirn, mult, n):
            sw = d.swings(mult, n)
            return float(sw.swing_low[tt] if dirn > 0 else sw.swing_high[tt])

        return EntryRequest(
            symbol=sym, direction=direction, is_add=is_add, entry=float(entry),
            stop=sig.stop, target=sig.target, size_pct=sig.size_pct, tag=sig.tag, signal=name,
            t=t, time=self.ts[t],
            atr=lambda n: float(d.atr(n)[tt]), realized_vol=lambda n: float(d.rvol(n, ppy)[tt]),
            swing=swing, correlation=corr,
            unit_value=1.0 if self.instrument != "fx" or _usd_quote(sym) else 1.0 / float(entry),
        )

    def _handle_signal(self, t: int, sym: str, sig: Signal, prices) -> None:
        name = type(sig).__name__
        tag = getattr(sig, "tag", "")
        pos = self.pf.positions.get(sym)
        spos = self.shadow.positions.get(sym)
        if isinstance(sig, UpdateStop):
            ok = False
            for book in (self.pf, self.shadow):
                p = book.positions.get(sym)
                if p is None or not (sig.stop and np.isfinite(sig.stop)):
                    continue
                tighter = (p.stop is None or (sig.stop > p.stop if p.direction > 0 else sig.stop < p.stop))
                valid = sig.stop < self.data[sym].c[t] if p.direction > 0 else sig.stop > self.data[sym].c[t]
                if tighter and valid:
                    p.stop = float(sig.stop)
                    ok = True
            if ok:
                self._decide(t, sym, name, "accepted", 0.0, "", f"stop -> {sig.stop:.4f}", tag)
            return
        if isinstance(sig, Close):
            had = False
            self.pending = [o for o in self.pending if not (o.symbol == sym and o.kind == "entry")]
            for book, p, shadow in ((self.pf, pos, False), (self.shadow, spos, True)):
                if p is not None:
                    had = True
                    self.pending.append(Order(sym, "close", -p.direction, sig.fraction, t, t + 1,
                                              tag=tag, shadow=shadow))
            self._decide(t, sym, name, "accepted" if had else "ignored", 0.0, "",
                         "" if had else "no open position", tag)
            return
        if not isinstance(sig, Entry):
            raise TypeError(f"unknown signal {sig!r}")
        if isinstance(sig, Add):
            if pos is None:
                self._decide(t, sym, name, "ignored", 0.0, "", "add while flat", tag)
                return
            direction, is_add = pos.direction, True
        else:
            direction, is_add = sig.direction, False
            if pos is not None and pos.direction == direction:
                self._decide(t, sym, name, "ignored", 0.0, "", f"already {'long' if direction > 0 else 'short'}", tag)
                return
            if any(o.symbol == sym and o.kind == "entry" and not o.shadow for o in self.pending):
                self._decide(t, sym, name, "ignored", 0.0, "", "entry order already pending", tag)
                return
        if direction < 0 and not self.cfg.short_selling:
            self._shadow_entry(t, sym, sig, name)
            return
        holdings = self._holdings(prices)
        if pos is not None and pos.direction != direction:   # reversal: close first
            self.pending.append(Order(sym, "close", -pos.direction, 1.0, t, t + 1, tag=f"reverse:{tag}"))
            holdings.pop(sym, None)
        pv = PortfolioView(
            equity=self.pf.equity(prices), holdings=holdings,
            pending=[(o.symbol, o.side * o.reserved_notional, o.reserved_risk)
                     for o in self.pending if o.kind == "entry" and not o.shadow],
            closed_r=self.closed_r, margin_rate=self.margin_rate,
            margin_used=self.margin_rate * self.pf.gross(prices) if self.margin_rate else 0.0,
        )
        req = self._request(t, sym, sig, direction, is_add, name)
        dec = self.risk.evaluate(req, pv)
        if not dec.accepted:
            self._decide(t, sym, name, "blocked", 0.0, dec.rule or "", dec.reason, tag)
            return
        shrunk = [a for a in dec.actions if a[0] == "shrunk"]
        self._decide(t, sym, name, "accepted", dec.qty, shrunk[-1][1] if shrunk else "",
                     "; ".join(a[2] for a in dec.actions), tag)
        valid = max(1, int(sig.valid_bars))
        self.pending.append(Order(
            sym, "entry", direction, dec.qty, t, t + valid, limit=sig.limit, trigger=sig.trigger,
            stop=dec.stop, target=dec.target, trail=sig.trail, tag=tag, is_add=is_add, sized_by=dec.sized_by,
            reserved_notional=dec.notional, reserved_risk=dec.risk,
        ))
        self.risk.count_entry(self.ts[t])

    def _shadow_entry(self, t, sym, sig: Entry, name) -> None:
        """Shorts with short selling off: simulate the would-be trade without capital."""
        d = self.data[sym]
        if sym in self.shadow.positions:
            self._decide(t, sym, name, "ignored", 0.0, "short_selling", "shadow position already open", sig.tag)
            return
        entry = sig.limit if sig.limit is not None else sig.trigger if sig.trigger is not None else d.c[t]
        stop = sig.stop
        if stop is None:
            a = d.atr(self.profile.get("default_stop", "atr_n"))[max(t - 1, 0) if self._ib_now else t]
            stop = entry + self.profile.get("default_stop", "atr_mult") * a if math.isfinite(a) else None
        rps = abs(stop - entry) if stop is not None else 0.0
        eq = self.pf.equity(self._prices(t))
        qty = (eq * self.profile.get("risk_per_trade", "pct") / 100.0 / rps) if rps > 0 else eq * 0.1 / entry
        qty = self.risk._round(qty)
        if qty <= 0:
            return
        self.pending.append(Order(sym, "entry", -1, qty, t, t + max(1, int(sig.valid_bars)), limit=sig.limit,
                                  trigger=sig.trigger, stop=stop, target=sig.target, trail=sig.trail,
                                  tag=sig.tag, shadow=True))
        self._decide(t, sym, name, "shadow", qty, "short_selling", "short selling off: shadow trade", sig.tag)

    def _overnight(self, t: int, prices) -> None:
        """CFD financing / FX swap for every position held over a session close (calendar days to the next close)."""
        if t >= len(self.ts) - 1 or self.dates[t + 1] == self.dates[t]:
            return
        days = int((self.dates[t + 1] - self.dates[t]) / np.timedelta64(1, "D"))
        c = self.profile.cfd if self.instrument == "cfd" else self.profile.fx
        wed = pd.Timestamp(self.dates[t]).weekday() == 2
        cost = 0.0
        for sym, p in self.pf.positions.items():
            px = prices[sym]
            if self.instrument == "cfd":
                notional = abs(p.qty) * px
                bench, mark = c["benchmark_pct"] / 100.0, c["markup_pct"] / 100.0
                rate = bench + mark if p.qty > 0 else -(bench - mark) + c["borrow_pct"] / 100.0
                cost += notional * rate / 360.0 * days
            else:       # swap points per lot per night, x3 on the Wednesday session; positive = credit
                pts = c["swap_long_pts" if p.qty > 0 else "swap_short_pts"].get(sym, 0.0)
                pip = 0.01 if sym.endswith("JPY") else 0.0001
                cost -= pts * pip * abs(p.qty) * p.uv(px) * (3 if wed else 1)
        if cost:
            self.pf.cash -= cost
            self.pf.financing_paid += cost

    def _margin_check(self, t: int, prices) -> None:
        """Close everything when equity falls below half the margin used (exit reason margin_call); equity floors at 0."""
        if not self.margin_rate or not self.pf.positions:
            return
        if self.pf.equity(prices) >= 0.5 * self.margin_rate * self.pf.gross(prices):
            return
        for sym in list(self.pf.positions):
            self._close_position(self.pf, sym, prices[sym], t, "margin_call")
        self.pending = [o for o in self.pending if o.shadow]
        self.margin_calls += 1
        eq = self.pf.equity(prices)
        if eq < 0:
            self.pf.cash -= eq

    def _financing(self, t: int, prices) -> None:
        if self.instrument != "shares":
            return self._overnight(t, prices)
        rate = self.costs.financing
        if rate <= 0:
            return
        last_of_day = t == len(self.ts) - 1 or self.dates[t + 1] != self.dates[t]
        if not last_of_day:
            return
        eq = self.pf.equity(prices)
        longs = sum(p.value(prices[s]) for s, p in self.pf.positions.items() if p.qty > 0)
        shorts = sum(-p.value(prices[s]) for s, p in self.pf.positions.items() if p.qty < 0)
        carry = shorts + max(0.0, longs - eq)
        if carry > 0:
            cost = carry * rate / self.days_per_year
            self.pf.cash -= cost
            self.pf.financing_paid += cost

    # -- main loop -----------------------------------------------------------------------
    def run(self) -> RunResult:
        n = len(self.ts)
        for s in self.symbols:
            self.ctx[s].t = 0
            self.strategy.init(self.ctx[s])
        for t in range(n):
            if t >= self._ib_start:
                self._bar_intrabar(t, n)
            else:
                self._bar_closed(t, n)
        return self._result()

    def _bar_closed(self, t: int, n: int) -> None:
        self._seen, self._ib_now = None, False
        time = self.ts[t]
        self.risk.on_bar_open(time)
        self._process_orders(t)
        self._check_exits(t)
        for book in (self.pf, self.shadow):
            for sym, pos in book.positions.items():
                if not self.data[sym].halted[t]:
                    pos.update_excursion(self.data[sym].h[t], self.data[sym].l[t])
        prices = self._prices(t)
        self._financing(t, prices)
        self._margin_check(t, prices)
        equity = self.pf.equity(prices)
        self.risk.on_bar_close(t, time, equity)
        if t < n - 1:   # no new orders on the last bar: nothing could fill them
            for sym in self.symbols:      # sync every context first (cross-sectional strategies)
                ctx = self.ctx[sym]
                ctx.t = t
                p = self.pf.positions.get(sym)
                ctx.position = PositionView() if p is None else PositionView(
                    p.qty, p.entry_price, p.stop, p.target, t - p.entry_bar, p.tag, p.entry_bar)
                ctx.equity, ctx.cash = equity, self.pf.cash
            for sym in self.symbols:
                ctx = self.ctx[sym]
                signals = self.strategy.on_bar(ctx) or []
                for sig in signals:
                    if sig.symbol is not None and sig.symbol != sym:
                        if sig.symbol not in self.data:
                            self._decide(t, sig.symbol, type(sig).__name__, "ignored", 0.0, "",
                                         "unknown symbol", getattr(sig, "tag", ""))
                            continue
                        self._handle_signal(t, sig.symbol, sig, prices)
                    else:
                        self._handle_signal(t, sym, sig, prices)
            if self.cfg.process_orders_on_close:
                self._process_orders(t, on_close=True)
                prices = self._prices(t)
        else:
            for book in (self.pf, self.shadow):
                for sym in list(book.positions):
                    self._close_position(book, sym, self.data[sym].c[t], t, "end_of_data")
        equity = self.pf.equity(prices)
        self.equity_rows.append((
            time, equity, self.pf.cash, self.pf.gross(prices), self.pf.net(prices),
            self.pf.heat(prices), len(self.pf.positions),
        ))

    # -- intrabar (forming-bar) mode ---------------------------------------------------------
    def _init_intrabar(self, index_bars, ref, lo: int) -> None:
        mk = self.market
        keys = list(self.symbols) + ([INDEX] if index_bars is not None else [])
        self._rows = {s: (self.data[s].o, self.data[s].h, self.data[s].l, self.data[s].c, self.data[s].v) for s in self.symbols}
        if index_bars is not None:
            self._rows[INDEX] = tuple(index_bars[k] for k in ("open", "high", "low", "close", "volume"))
        self._tables, fallback = {}, 0
        for key in keys:
            o, h, l, c, v = self._rows[key]
            self._tables[key], miss = substeps.build_table(o, h, l, c, v, getattr(mk, "subbars", {}).get(key), self._sl.start)
            fallback = max(fallback, miss)
        self._fallback_bars = fallback if self.timeframe != "1Min" else 0
        self._daystr = self.ts_index.strftime("%Y-%m-%d").to_list()
        self._ts_ns = self.ts_index.as_unit("ns").asi8
        if self.cfg.intrabar_from:
            self._ib_start = int(np.searchsorted(self.dates, np.datetime64(self.cfg.intrabar_from, "ns"), "left"))
        else:
            self._ib_start = 0
        self._tick_days = self._covered_days()
        self._tick_cur: tuple = (None, None)
        self._tick_used: list[str] = []

    def _covered_days(self) -> set[str]:
        """Days with trade files for every symbol of the run (real Alpaca markets only)."""
        mk = self.market
        root = self.cfg.trades_root
        if getattr(mk, "ticks", None):                       # synthetic one-session market: the ticks live in the market
            return set(self._daystr) if all(x in mk.ticks for x in self.symbols) else set()
        if not root or (getattr(mk, "meta", {}) or {}).get("kind") != "real" or "alpaca" not in \
                ((mk.meta.get("real") or {}).get("sources") or []):
            return set()
        from stm.marketdata import store as mdstore

        days = set(self._daystr)
        for s in self.symbols:
            days &= set(mdstore.trade_days(root, "alpaca", s))
        if self.cfg.tick_from:
            days = {d for d in days if d >= self.cfg.tick_from}
        return days

    def _benchmark(self) -> str | None:
        from stm.marketdata import build as mdbuild
        real = (self.market.meta.get("real") or {})
        return mdbuild.datasets()["presets"].get(real.get("preset"), {}).get("benchmark")

    def _load_ticks(self, day: str) -> dict:
        from stm.marketdata import store as mdstore

        root = self.cfg.trades_root
        if getattr(self.market, "ticks", None):
            out = {k: None for k in self._rows}
            for key in out:
                df = self.market.ticks.get(key)
                if df is not None:
                    out[key] = (df["ts"].to_numpy(dtype="datetime64[ns]").astype("int64"),
                                df["price"].to_numpy(float), df["size"].to_numpy(float))
            return out
        tz = ((self.market.meta.get("session") or {}).get("tz")) or "America/New_York"
        names = {s: s for s in self.symbols}
        bench = self._benchmark() if INDEX in self._rows else None
        if bench and day in mdstore.trade_days(root, "alpaca", bench):
            names[INDEX] = bench
        out = {k: None for k in self._rows}
        for key, sym in names.items():
            df = mdstore.read_trades(root, "alpaca", sym, day)
            local = df["ts"].dt.tz_convert(tz).dt.tz_localize(None)
            out[key] = (local.to_numpy(dtype="datetime64[ns]").astype("int64"), df["price"].to_numpy(float),
                        df["size"].to_numpy(float))
        return out

    def _steps(self, t: int) -> substeps.Steps:
        day = self._daystr[t]
        if day not in self._tick_days:
            return substeps.table_steps(self._tables, t)
        if self._tick_cur[0] != day:
            self._tick_cur = (day, self._load_ticks(day))
            self._tick_used.append(day)
            if self.progress:
                self.progress(day)
        from stm.generator import candles

        minutes = candles.TIMEFRAMES.get(self.timeframe, (1, 1))[0]
        w0 = int(self._ts_ns[t]) + (570 * 60 * 1_000_000_000 if self.timeframe == "1Day" else 0)
        w1 = w0 + minutes * 60 * 1_000_000_000
        return substeps.tick_steps(self._tick_cur[1], {k: float(r[0][t]) for k, r in self._rows.items()}, w0, w1,
                                   self.cfg.decision_mode)

    def _guarded(self, t: int, last: bool, sym: str, sig: Signal, prices) -> None:
        """Perun 12.2 per-bar guards around _handle_signal."""
        name, tag = type(sig).__name__, getattr(sig, "tag", "")
        g = self._guard.setdefault(sym, set())
        why = None
        if isinstance(sig, Entry):
            if "entry" in g:
                why = "one entry action per symbol per bar"
            elif sym in self._bar_exit:
                why = "no entry after an exit in the same bar"
        elif isinstance(sig, Close) and sig.fraction < 1.0 and "close" in g:
            why = "partial close at most once per bar"
        elif isinstance(sig, UpdateStop) and not last and "stop" in g:
            why = "stop update at most once per bar before the closing step"
        if why:
            self._decide(t, sym, name, "blocked", 0.0, "intrabar_guard", why, tag)
            return
        n0 = len(self.decisions)
        self._handle_signal(t, sym, sig, prices)
        if len(self.decisions) > n0 and self.decisions[-1]["outcome"] in ("accepted", "shadow"):
            if isinstance(sig, Entry):
                g.add("entry")
            elif isinstance(sig, Close) and sig.fraction < 1.0:
                g.add("close")
            elif isinstance(sig, UpdateStop):
                g.add("stop")

    def _bar_intrabar(self, t: int, n: int) -> None:
        time = self.ts[t]
        syms = self.symbols
        self._ib_now, self._seen, self._guard, self._bar_exit = True, set(), {}, set()
        self.risk.on_bar_open(time)
        steps = self._steps(t)
        K = steps.K
        keys = list(steps.o)
        saved = {k: tuple(float(a[t]) for a in self._rows[k]) for k in keys}      # the stored bar
        full_v = {k: saved[k][4] for k in keys}
        hi, lo_, cum = {k: saved[k][0] for k in keys}, {k: saved[k][0] for k in keys}, {k: 0.0 for k in keys}
        for k in range(K):
            last = k == K - 1
            act = steps.active
            # 1. pending orders and protective exits on this sub-bar (the row holds the sub-bar for the moment)
            for s in syms:
                d = self.data[s]
                d.o[t], d.h[t], d.l[t], d.c[t], d.v[t] = steps.o[s][k], steps.h[s][k], steps.l[s][k], steps.c[s][k], full_v[s]
            self._process_orders(t)
            self._check_exits(t)
            for book in (self.pf, self.shadow):
                for sym, pos in book.positions.items():
                    if not self.data[sym].halted[t]:
                        pos.update_excursion(steps.h[sym][k], steps.l[sym][k])
            # 2. the forming row (the last step is the stored bar exactly)
            for key in keys:
                if last:
                    vals = saved[key]
                else:
                    hi[key] = max(hi[key], steps.h[key][k])
                    lo_[key] = min(lo_[key], steps.l[key][k])
                    cum[key] += steps.v[key][k]
                    vals = (saved[key][0], hi[key], lo_[key], steps.c[key][k], cum[key])
                for a, x in zip(self._rows[key], vals):
                    a[t] = x
            moved = [s for s in syms if act is None or last or act[s][k]]
            all_moved = act is None or last or (INDEX in act and act[INDEX][k])
            for s in (syms if all_moved else moved):
                self.ctx[s]._cache.clear()
                self.ctx[s]._keepalive.clear()
            prices = self._prices(t)
            if last:
                self._financing(t, prices)
            self._margin_check(t, prices)
            equity = self.pf.equity(prices)
            if t < n - 1:
                for sym in syms:
                    ctx = self.ctx[sym]
                    ctx.t = t
                    p = self.pf.positions.get(sym)
                    ctx.position = PositionView() if p is None else PositionView(
                        p.qty, p.entry_price, p.stop, p.target, t - p.entry_bar, p.tag, p.entry_bar)
                    ctx.equity, ctx.cash = equity, self.pf.cash
                snap = rank = None
                if not last:                  # forming calls must leave no trace: state and the rank cache come back
                    snap = {s: copy.deepcopy(self.ctx[s].state) for s in moved}
                    rank = self.strategy.__dict__.pop("_rank_cache", None)
                for sym in moved:
                    ctx = self.ctx[sym]
                    signals = self.strategy.on_bar(ctx) or []
                    for sig in signals:
                        if sig.symbol is not None and sig.symbol != sym:
                            if sig.symbol not in self.data:
                                self._decide(t, sig.symbol, type(sig).__name__, "ignored", 0.0, "",
                                             "unknown symbol", getattr(sig, "tag", ""))
                                continue
                            self._guarded(t, last, sig.symbol, sig, prices)
                        else:
                            self._guarded(t, last, sym, sig, prices)
                if snap is not None:
                    for s, st in snap.items():
                        self.ctx[s].state = st
                    self.strategy.__dict__.pop("_rank_cache", None)
                    if rank is not None:
                        self.strategy.__dict__["_rank_cache"] = rank
                # 3. market entries and closes fill now: at the sub-bar close, or at the next trade in tick replay
                keep_c = {s: self.data[s].c[t] for s in syms}
                if steps.nxt is not None:
                    for s in syms:
                        self.data[s].c[t] = steps.nxt[s][k]
                self._process_orders(t, on_close=True)
                for s in syms:
                    self.data[s].c[t] = keep_c[s]
                for o in self.pending:
                    if o.created_bar == t:    # limit / stop entries wait for the next sub-bar
                        o.created_bar = t - 1
                prices = self._prices(t)
            elif last:
                for book in (self.pf, self.shadow):
                    for sym in list(book.positions):
                        self._close_position(book, sym, self.data[sym].c[t], t, "end_of_data")
            if last:
                equity = self.pf.equity(prices)
                self.risk.on_bar_close(t, time, equity)
                self.equity_rows.append((
                    time, equity, self.pf.cash, self.pf.gross(prices), self.pf.net(prices),
                    self.pf.heat(prices), len(self.pf.positions),
                ))

    def _result(self) -> RunResult:
        eq = pd.DataFrame(self.equity_rows,
                          columns=["timestamp", "equity", "cash", "gross", "net", "heat", "open_positions"])
        peak = eq["equity"].cummax()
        eq["drawdown"] = eq["equity"] / peak - 1.0
        trade_cols = ["symbol", "side", "entry_time", "exit_time", "entry_price", "exit_price", "qty", "pnl",
                      "fees", "r", "mae_r", "mfe_r", "exit_reason", "tag", "bars_held", "true_regime",
                      "exit_tag"]

        def frame(trades):
            return pd.DataFrame([asdict(x) for x in trades], columns=trade_cols)

        risk_cols = ["time", "symbol", "signal", "tag", "action", "rule", "reason", "requested_qty", "final_qty"]
        notes = sorted(self.risk.notes)
        if self.cfg.process_orders_on_close:
            notes.append("process_orders_on_close: fills at the signal bar's close (comparison only)")
        if self.cfg.intrabar:
            notes.append("intrabar: forming-bar decisions on sub-bars")
            if self._tick_used:
                notes.append(f"tick replay on {len(self._tick_used)} day(s) ({self.cfg.decision_mode})")
            if self._fallback_bars:
                notes.append(f"intrabar: {self._fallback_bars} bar(s) have no stored sub-bars, 4-point path used "
                             "(rebuild the market to get them)")
        cfg = asdict(self.cfg)
        cfg["used_ticks"] = bool(self.cfg.intrabar and self._tick_used)
        cfg["fees_paid"] = self.pf.fees_paid
        cfg["financing_paid"] = self.pf.financing_paid
        cfg["instrument"] = self.instrument
        cfg["margin_calls"] = self.margin_calls
        return RunResult(
            strategy=getattr(self.strategy, "run_label", self.strategy.label),
            params=dict(self.strategy.param_values), profile=self.profile,
            market_id=getattr(self.market, "id", ""), symbols=self.symbols, config=cfg,
            trades=frame(self.pf.trades), equity=eq,
            risk_log=pd.DataFrame(self.risk.log, columns=risk_cols),
            decisions=pd.DataFrame(self.decisions,
                                   columns=["time", "symbol", "signal", "tag", "outcome", "qty", "rule", "reason"]),
            shadow_trades=frame(self.shadow.trades),
            halts=pd.DataFrame(self.risk.halts, columns=["time", "rule", "reason"]),
            notes=notes, timeframe=self.timeframe, bars_per_year=self.bars_per_year,
            days_per_year=self.days_per_year,
        )


def run_backtest(market, strategy: Strategy, profile: RiskProfile | None = None,
                 config: RunConfig | None = None) -> RunResult:
    return Engine(market, strategy, profile, config).run()
