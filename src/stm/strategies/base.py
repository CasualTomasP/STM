"""Strategy API: Strategy base class, Context (`ctx`) and backward-indexed Series.

    class EmaCross(Strategy):
        id = "ema_cross"; version = "1.0"
        params = [Int("fast", 20, min=5, max=50), Int("slow", 50, min=20, max=200)]

        def on_bar(self, ctx):
            fast, slow = ctx.ema(self.fast), ctx.ema(self.slow)
            if ctx.crosses_above(fast, slow):
                return [Long(stop=ctx.close[0] - 2 * ctx.atr(14)[0], tag="cross")]
            if ctx.crosses_below(fast, slow):
                return [Close(tag="cross_down")]
            return []

`ctx` only exposes bars <= t: series[0] is the current bar, series[1] the
previous one; indexing further back than the first bar gives NaN. Indicator
calls (`ctx.ema(20)`, `ctx.atr(14)`, any name in stm.indicators.CATALOGUE) are
computed once per (symbol, indicator, arguments) and cached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stm.strategies.params import Choice, Param, resolve_checked
from stm.strategies.signals import Add, Close, Long, Short, Signal


SESSION_END_MIN = 16 * 60      # default session close (synthetic markets, old exports); real markets bring their own


def session_close_array(session: dict | None, ts) -> float | np.ndarray:
    """Session close (minutes after midnight) for every bar from a market's meta `session`:
    close_min, with close_by_day overriding single days (early closes, Tokyo before 2024-11-05)."""
    if not session:
        return SESSION_END_MIN
    base = float(session.get("close_min", SESSION_END_MIN))
    by_day = session.get("close_by_day") or {}
    if not by_day:
        return base
    days = pd.DatetimeIndex(ts).strftime("%Y-%m-%d")
    return pd.Series(days).map(by_day).fillna(base).to_numpy(float)


class Series:
    """Backward-indexed view of an array at the context's current bar."""

    __slots__ = ("_a", "_ctx")

    def __init__(self, arr: np.ndarray, ctx: "Context"):
        self._a = arr
        self._ctx = ctx

    def __getitem__(self, k: int) -> float:
        if isinstance(k, slice):
            raise TypeError("Series does not support slicing; use series.window(n)")
        k = int(k)
        if k < 0:
            raise IndexError("negative offsets would read the future")
        i = self._ctx.t - k
        return float(self._a[i]) if i >= 0 else math.nan

    def window(self, n: int) -> np.ndarray:
        """The last n values, oldest first (shorter at the start of history)."""
        t = self._ctx.t
        return self._a[max(0, t - n + 1): t + 1].copy()

    @property
    def value(self) -> float:
        return self[0]

    def __len__(self) -> int:
        return self._ctx.t + 1

    def _op(self, other, fn):
        b = other._a if isinstance(other, Series) else other
        return Series(fn(self._a, b), self._ctx)

    def __add__(self, o): return self._op(o, np.add)
    def __radd__(self, o): return self._op(o, lambda a, b: np.add(b, a))
    def __sub__(self, o): return self._op(o, np.subtract)
    def __rsub__(self, o): return self._op(o, lambda a, b: np.subtract(b, a))
    def __mul__(self, o): return self._op(o, np.multiply)
    def __rmul__(self, o): return self._op(o, lambda a, b: np.multiply(b, a))

    def __truediv__(self, o):
        def div(a, b):
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.divide(a, b)
            return np.where(np.isfinite(r), r, np.nan)
        return self._op(o, div)

    def __neg__(self): return Series(-self._a, self._ctx)

    def __repr__(self) -> str:
        return f"Series(t={self._ctx.t}, value={self[0]:.6g})"


@dataclass
class PositionView:
    """Read-only snapshot of the open position for the strategy."""
    qty: float = 0.0
    entry_price: float = math.nan
    stop: float | None = None
    target: float | None = None
    bars_held: int = 0
    tag: str = ""
    entry_bar: int = -1

    @property
    def value_sign(self) -> int:
        return 1 if self.qty > 0 else -1 if self.qty < 0 else 0

    @property
    def direction(self) -> int:
        return 1 if self.qty > 0 else -1 if self.qty < 0 else 0

    @property
    def is_long(self) -> bool:
        return self.qty > 0

    @property
    def is_short(self) -> bool:
        return self.qty < 0

    @property
    def is_flat(self) -> bool:
        return self.qty == 0


class Context:
    """Per-symbol view the strategy sees in on_bar."""

    def __init__(self, symbol: str, bars: dict[str, np.ndarray], timestamps: np.ndarray,
                 index_bars: dict[str, np.ndarray] | None = None, session: np.ndarray | None = None,
                 periods_per_year: float = 252.0,
                 session_close_min: float | np.ndarray = SESSION_END_MIN):
        self.symbol = symbol
        self.t = 0
        self._bars = bars
        self._ts = pd.DatetimeIndex(timestamps)
        iso = self._ts.isocalendar()
        self._day_key = (self._ts.year * 10000 + self._ts.month * 100 + self._ts.day).to_numpy()
        self._week_key = (iso['year'] * 100 + iso['week']).to_numpy()
        self._month_key = (self._ts.year * 100 + self._ts.month).to_numpy()
        self._close_min = session_close_min          # scalar, or one value per bar (early closes)
        self._last_of_day = self._last_bar_flags((self._ts.hour * 60 + self._ts.minute).to_numpy())
        self._session = session
        self._cache: dict[tuple, Any] = {}
        self._keepalive: list[np.ndarray] = []
        self.periods_per_year = periods_per_year
        self.state: dict[str, Any] = {}          # free per-symbol storage for the strategy
        self.position = PositionView()
        self.equity = math.nan
        self.cash = math.nan
        self.open = Series(bars["open"], self)
        self.high = Series(bars["high"], self)
        self.low = Series(bars["low"], self)
        self.close = Series(bars["close"], self)
        self.volume = Series(bars["volume"], self)
        self.index = None
        if index_bars is not None:
            self.index = _IndexView({k: Series(v, self) for k, v in index_bars.items()})
        self._index_arrays = index_bars

    # -- bar info -----------------------------------------------------------
    @property
    def time(self):
        return self._ts[self.t]

    @property
    def bar_index(self) -> int:
        return self.t

    @property
    def n_bars(self) -> int:
        return len(self._ts)

    @property
    def is_last_bar(self) -> bool:
        return self.t == len(self._ts) - 1

    # -- calendar ------------------------------------------------------------
    def _changed(self, keys) -> bool:
        return self.t == 0 or keys[self.t] != keys[self.t - 1]

    @property
    def is_new_day(self) -> bool:
        return self._changed(self._day_key)

    @property
    def is_new_week(self) -> bool:
        return self._changed(self._week_key)

    @property
    def is_new_month(self) -> bool:
        return self._changed(self._month_key)

    def _last_bar_flags(self, mins: np.ndarray) -> np.ndarray:
        """True where the bar ends at or after the session close. The bar length is the smallest
        same-day gap between bars; midnight stamps mean daily bars (each one is its day's last)."""
        if (mins == 0).all():
            return np.ones(len(mins), dtype=bool)
        step = np.diff(mins)[self._day_key[1:] == self._day_key[:-1]]
        step = step[step > 0]
        # shortcut: with no same-day pair yet the bar length is unknown, so no bar is flagged
        return mins + step.min() >= self._close_min if len(step) else np.zeros(len(mins), dtype=bool)

    @property
    def is_last_bar_of_day(self) -> bool:
        """Calendar fact (bar end >= session end), not "is the last row", so it is the same in a
        backtest and in a live window that stops at the current bar."""
        return bool(self._last_of_day[self.t])

    @property
    def bar_of_day(self) -> int:
        """0 for the first bar of the session."""
        i = self.t
        k = self._day_key[i]
        j = i
        while j > 0 and self._day_key[j - 1] == k:
            j -= 1
        return i - j

    # -- position helpers -----------------------------------------------------------
    def since_entry(self, series: "Series", how: str = "max") -> float:
        """Highest / lowest value of a series since the position was opened (NaN if flat)."""
        if self.position.is_flat:
            return math.nan
        w = series.window(self.position.bars_held + 1)
        w = w[~np.isnan(w)]
        if not len(w):
            return math.nan
        return float(w.max() if how == "max" else w.min())

    def target_percent(self, pct: float, *, tag: str = "", tolerance: float = 0.2,
                       stop: float | None = None) -> list[Signal]:
        """Signals that move the position toward pct % of equity (negative = short).
        Small differences (within `tolerance` of the target) are left alone to avoid churn."""
        price = self.close[0]
        eq = self.equity
        if not (price > 0 and eq > 0):
            return []
        qty = self.position.qty
        cur = qty * price
        target = eq * pct / 100.0
        if abs(pct) < 1e-9:
            return [Close(tag=tag)] if qty else []
        side = 1 if pct > 0 else -1
        if qty == 0 or (qty > 0) != (side > 0):
            cls = Long if side > 0 else Short
            return [cls(size_pct=abs(pct), stop=stop, tag=tag)]
        diff = target - cur
        if abs(diff) <= tolerance * abs(target):
            return []
        if abs(target) > abs(cur):
            return [Add(size_pct=abs(diff) / eq * 100.0, tag=tag)]
        return [Close(fraction=min(1.0, abs(diff) / abs(cur)), tag=tag)]

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def crosses_above(a, b) -> bool:
        a0, a1 = _val(a, 0), _val(a, 1)
        b0, b1 = _val(b, 0), _val(b, 1)
        return a0 > b0 and a1 <= b1

    @staticmethod
    def crosses_below(a, b) -> bool:
        a0, a1 = _val(a, 0), _val(a, 1)
        b0, b1 = _val(b, 0), _val(b, 1)
        return a0 < b0 and a1 >= b1

    def series(self, arr) -> Series:
        """Wrap a full-length array (e.g. a custom calculation) as a Series."""
        arr = np.asarray(arr, dtype=float)
        if len(arr) != len(self._ts):
            raise ValueError("array must have one value per bar")
        return Series(arr, self)

    # -- indicators ---------------------------------------------------------
    def indicator(self, name: str, *args, src: str | Series | None = None, **kwargs):
        # fast path: cached result (called ~50k times per backtest)
        if src is None or isinstance(src, str):
            key = (name, src, args, tuple(sorted(kwargs.items())) if kwargs else ())
        else:
            key = (name, ("series", id(src._a)), args, tuple(sorted(kwargs.items())) if kwargs else ())
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        if isinstance(src, Series):
            self._keepalive.append(src._a)       # keeps id() unique while cached (only on a miss)
        info = _catalogue()[name] if name in _catalogue() else _indicator_info(name)
        inputs = [self._input(i, src) for i in info.inputs]
        call_kw = info.bind(args, kwargs, session=self._session, periods_per_year=self.periods_per_year,
                            what=TypeError)
        out = info.func(*inputs, **call_kw)
        result = self._wrap(out)
        self._cache[key] = result
        return result

    def _input(self, name: str, src):
        if name == "x":
            if src is None:
                return self._bars["close"]
            if isinstance(src, Series):
                return src._a
            return self._bars[src]
        if name in self._bars:
            return self._bars[name]
        if name in ("asset_close", "a_close"):
            return self._bars["close"]
        if name in ("market_close", "b_close"):
            if self._index_arrays is None:
                raise ValueError("this indicator needs the market INDEX")
            return self._index_arrays["close"]
        raise ValueError(f"unsupported indicator input {name!r}")

    def _wrap(self, out):
        if isinstance(out, np.ndarray):
            return Series(out, self)
        if isinstance(out, tuple) and hasattr(out, "_fields"):
            return type(out)(*(Series(np.asarray(a, dtype=float), self) for a in out))
        if isinstance(out, dict):
            return {k: Series(v, self) for k, v in out.items()}
        raise TypeError(f"unexpected indicator output {type(out).__name__}")

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _catalogue():
            ind = self.indicator

            def call(*a, **k):
                return ind(name, *a, **k)

            self.__dict__[name] = call            # bind once: later ctx.<name> skips __getattr__
            return call
        raise AttributeError(f"ctx has no attribute or indicator {name!r}")


_CAT = None


def _catalogue():
    global _CAT
    if _CAT is None:
        from stm.indicators import CATALOGUE
        _CAT = CATALOGUE
    return _CAT


def _indicator_info(name):
    from stm.indicators import get
    return get(name)


class _IndexView:
    def __init__(self, series: dict[str, Series]):
        self.__dict__.update(series)


class Universe:
    """All tradable symbols' contexts at the same bar (for cross-sectional strategies)."""

    def __init__(self, contexts: dict[str, "Context"]):
        self._ctx = contexts

    @property
    def symbols(self) -> list[str]:
        return list(self._ctx)

    def __getitem__(self, symbol: str) -> "Context":
        return self._ctx[symbol]

    def __iter__(self):
        return iter(self._ctx.values())

    def __len__(self) -> int:
        return len(self._ctx)


def _val(x, k: int) -> float:
    if isinstance(x, Series):
        return x[k]
    return float(x)


class Strategy:
    """Base class. Subclasses set id, version, params and implement on_bar."""

    id: str = ""
    version: str = "1.0"
    description: str = ""
    family: str = "other"
    params: list[Param] = []
    constraints: list[str] = []
    needs_intraday: bool = False

    def __init__(self, **values: Any):
        self.param_values = resolve_checked(type(self).params, values, type(self).constraints)
        for k, v in self.param_values.items():
            setattr(self, k, v)

    @classmethod
    def param_specs(cls) -> list[Param]:
        return list(cls.params)

    @property
    def label(self) -> str:
        return f"{self.id}@{self.version}"

    def init(self, ctx: Context) -> None:
        """Called once per symbol before the first bar."""

    def on_bar(self, ctx: Context) -> list[Signal]:  # pragma: no cover - abstract
        raise NotImplementedError
