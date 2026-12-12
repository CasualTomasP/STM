"""Chart payloads for the UI: down-sampled candles / points, regime strips and the zoomable market chart."""

from __future__ import annotations

import numpy as np
import pandas as pd


def candles(df: pd.DataFrame, points: int = 100) -> list[dict]:
    """OHLC aggregated into at most `points` buckets."""
    n = len(df)
    if n == 0:
        return []
    edges = np.linspace(0, n, min(points, n) + 1).astype(int)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ts = pd.DatetimeIndex(df["timestamp"])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        out.append({"t": ts[a].strftime("%Y-%m-%d"), "o": float(o[a]), "h": float(h[a:b].max()),
                    "l": float(l[a:b].min()), "c": float(c[b - 1])})
    return out


# --- zoomable market chart ----------------------------------------------------------------------------

CHART_MAX_CANDLES = 160
# candle sizes from fine to coarse: intraday ones in minutes, then trading days per candle (approximate)
CANDLE_LADDER: tuple[tuple[str, int, int], ...] = (
    ("1Min", 1, 0), ("5Min", 5, 0), ("10Min", 10, 0), ("15Min", 15, 0), ("30Min", 30, 0), ("1Hour", 60, 0),
    ("1Day", 0, 1), ("1Week", 0, 5), ("1Month", 0, 21), ("1Quarter", 0, 63), ("1Year", 0, 252),
)
_NATIVE_MIN = {"1Min": 1, "5Min": 5, "10Min": 10, "15Min": 15, "30Min": 30, "1Hour": 60, "1Day": 390}
_INTRADAY = ("1Min", "5Min", "10Min", "15Min", "30Min", "1Hour")
_SESSION_OPEN = pd.Timedelta(hours=9, minutes=30)


class ChartSeries:
    """One symbol prepared for windowed charts: OHLC, true regime, fast / slow MA (scaled to the history)."""

    def __init__(self, bars: pd.DataFrame, regimes: pd.DataFrame | None, timeframe: str = "1Day", open_min: int = 570):
        from stm.generator import labels as mlabels

        self.ts = pd.DatetimeIndex(bars["timestamp"])
        self.open = pd.Timedelta(minutes=open_min)         # session open in market time (forex: 00:00)
        self.o, self.h, self.l, self.c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        self.n = len(bars)
        self.timeframe = timeframe if timeframe in _NATIVE_MIN else "1Day"
        self.codes, dc = mlabels.daily_closes(self.ts, self.c)
        self.days = int(self.codes[-1]) + 1 if self.n else 0
        self.bars_per_day = self.n / max(self.days, 1)
        sr = mlabels.scaled_rules(self.days)
        if sr:      # daily closes, the same pair the regime labeller uses
            s, fast, slow, unit, idx = pd.Series(dc), sr.fast_ma, sr.slow_ma, "d", self.codes
        else:       # too short for days: native bars
            slow = max(4, self.n // 4)
            s, fast, unit, idx = pd.Series(self.c), max(2, slow // 4), "bars", slice(None)
        self.ma = {k: s.rolling(w).mean().to_numpy()[idx] for k, w in (("ma_fast", fast), ("ma_slow", slow))}
        self.ma_info = {"fast": fast, "slow": slow, "unit": unit}
        if regimes is not None and "regime" in regimes:
            self.lab = regimes["regime"].astype(str).to_numpy()
        else:
            self.lab = None

    def sizes(self) -> list[dict]:
        """Candle sizes this series can show: not finer than its bars, intraday ones whole multiples of them;
        each with the bars one candle covers (about)."""
        native = _NATIVE_MIN[self.timeframe]
        out = []
        for name, minutes, per_day in CANDLE_LADDER:
            if minutes:
                if self.timeframe == "1Day" or minutes < native or minutes % native:
                    continue
                bars = minutes / native
            else:
                bars = per_day * self.bars_per_day
            out.append({"size": name, "bars": float(bars)})
        return out

    def candle_size(self, start: int, end: int, max_candles: int, prefer: str | None = None) -> str:
        """The finest candle size (not finer than the bars, nor than `prefer`) that fits max_candles in
        [start, end): a chosen size steps up by itself when the window is too long for it."""
        allowed = [s["size"] for s in self.sizes()]
        native = _NATIVE_MIN[self.timeframe]
        days = int(self.codes[end - 1] - self.codes[start]) + 1
        floor = allowed.index(prefer) if prefer in allowed else 0
        for name, minutes, per_day in CANDLE_LADDER:
            if name not in allowed or allowed.index(name) < floor:
                continue
            est = (end - start) * native / minutes if minutes else days / per_day
            if est <= max_candles:
                return name
        return allowed[-1] if allowed else CANDLE_LADDER[-1][0]

    def _keys(self, size: str, start: int, end: int) -> np.ndarray:
        ts = self.ts[start:end]
        if size in _INTRADAY:
            return np.asarray((ts - self.open).floor(f"{_NATIVE_MIN[size]}min").asi8)
        if size == "1Day":
            return self.codes[start:end]
        if size == "1Week":
            return np.asarray((ts.normalize() - pd.to_timedelta(ts.day_of_week, unit="D")).asi8)
        if size == "1Month":
            return np.asarray(ts.year * 12 + ts.month)
        if size == "1Quarter":
            return np.asarray(ts.year * 4 + ts.quarter)
        return np.asarray(ts.year)

    def window(self, start: int | None = None, end: int | None = None,
               max_candles: int = CHART_MAX_CANDLES, size: str | None = None) -> dict:
        """Candles for bars [start, end) at the finest calendar candle size that fits, each with the bar range
        it covers (a, b), its true regime (majority; any crash day wins) and fast / slow MA at its close; the
        regime strip of the window."""
        n = self.n
        if not n:
            return {"candles": [], "start": 0, "end": 0, "bars": 0, "size": self.timeframe}
        start = 0 if start is None else int(min(max(start, 0), n - 1))
        end = n if end is None else int(min(max(end, start + 1), n))
        max_candles = int(min(max(max_candles, 10), 1000))
        prefer = size
        size = self.candle_size(start, end, max_candles, prefer)
        keys = self._keys(size, start, end)
        cut = np.flatnonzero(keys[1:] != keys[:-1]) + 1
        a = np.concatenate(([0], cut)) + start
        b = np.concatenate((cut, [end - start])) + start
        hi = np.maximum.reduceat(self.h[start:end], a - start)
        lo = np.minimum.reduceat(self.l[start:end], a - start)
        out = []
        for i in range(len(a)):
            ai, bi = int(a[i]), int(b[i])
            row = {"t": self.ts[ai].strftime("%Y-%m-%d %H:%M" if size in _INTRADAY
                                                else "%Y-%m-%d"),
                   "o": float(self.o[ai]), "h": float(hi[i]), "l": float(lo[i]), "c": float(self.c[bi - 1]),
                   "a": ai, "b": bi}
            if self.lab is not None:
                part = self.lab[ai:bi]
                if (part == "crash").any():
                    row["g"] = "crash"
                else:
                    vals, cnt = np.unique(part, return_counts=True)
                    row["g"] = str(vals[cnt.argmax()])
            for k, m in self.ma.items():
                v = m[bi - 1]
                row[k] = float(v) if np.isfinite(v) else None
            out.append(row)
        res = {"candles": out, "start": start, "end": end, "bars": n, "size": size, "sizes": self.sizes(),
               "bars_per_day": self.bars_per_day, "ma_info": self.ma_info, "timeframe": self.timeframe,
               "first": self.ts[start].strftime("%Y-%m-%d"), "last": self.ts[end - 1].strftime("%Y-%m-%d")}
        if self.lab is not None:
            res["regimes"] = regime_strip(self.lab[start:end])
        return res


STRIP_BUCKETS = 400          # ~2.5 px each on the 1280 px screens
PRIORITY = ("crash",)        # shown whenever present in a bucket, however short


def regime_strip(labels, buckets: int = STRIP_BUCKETS) -> list[dict]:
    """Regime strip as fractions of the width: [{"from": 0.0, "to": 0.3, "regime": "bull"}, ...].

    Up to `buckets` bars: exact runs. Longer histories are split into `buckets` equal buckets; a bucket
    containing any crash bar is drawn as crash (a crash must never disappear from the strip), any
    other bucket takes its majority regime. Bars without a label (warmup) stay blank."""
    s = pd.Series(list(labels) if not isinstance(labels, pd.Series) else labels.to_numpy(), dtype=object)
    s = s.where(s.notna(), "").astype(str)
    n = len(s)
    if not n:
        return []
    if n <= buckets:
        per_bucket, edges = s.to_numpy(), np.arange(n + 1)
    else:
        codes, names = pd.factorize(s)
        names = np.asarray(names, dtype=object)
        edges = np.linspace(0, n, buckets + 1).astype(int)
        onehot = np.zeros((n, len(names)), dtype=np.int32)
        onehot[np.arange(n), codes] = 1
        counts = np.add.reduceat(onehot, edges[:-1], axis=0)
        pick = counts.argmax(axis=1)
        for p in PRIORITY:
            if p in names:
                k = int(np.flatnonzero(names == p)[0])
                pick = np.where(counts[:, k] > 0, k, pick)
        per_bucket = names[pick]
    out = []
    start = 0
    m = len(per_bucket)
    for i in range(1, m + 1):
        if i == m or per_bucket[i] != per_bucket[start]:
            if per_bucket[start]:
                out.append({"from": float(edges[start] / n), "to": float(edges[i] / n),
                            "regime": str(per_bucket[start])})
            start = i
    return out


def flag_strip(mask, buckets: int = STRIP_BUCKETS) -> list[dict]:
    """Segments where a flag (e.g. high volatility) holds in most of a bucket."""
    if mask is None:
        return []
    m = np.asarray(mask, dtype=bool)
    return [{"from": s["from"], "to": s["to"]} for s in regime_strip(np.where(m, "on", ""), buckets)]


def series(values, points: int = 100) -> list[float]:
    v = np.asarray(values, dtype=float)
    if len(v) <= points:
        return [float(x) for x in v]
    idx = np.linspace(0, len(v) - 1, points).round().astype(int)
    return [float(x) for x in v[idx]]


def run_chart(result, market, points: int = 100) -> dict:
    """Equity vs buy & hold + true regime strip for the Backtest screen."""
    from stm.analytics.benchmarks import buy_and_hold_curve

    eq = result.equity
    out = {"equity": series(eq["equity"].to_numpy(float), points), "start": float(result.config["capital"]),
           "first": str(eq["timestamp"].iloc[0])[:10] if len(eq) else None,
           "last": str(eq["timestamp"].iloc[-1])[:10] if len(eq) else None}
    if market is not None:
        sb, endb = result.config.get("start_bar", 0), result.config.get("end_bar")
        bh = buy_and_hold_curve(market, result.symbols, result.config["capital"], sb, endb)
        out["buy_hold"] = series(bh.to_numpy(float), points)
        ref = "INDEX" if "INDEX" in market.regimes else result.symbols[0]
        reg = market.regimes[ref].iloc[sb:endb]
        out["true"] = regime_strip(reg["regime"].astype(str).tolist())
        out["true_ref"] = ref
    return out
