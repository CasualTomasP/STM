"""Synthetic ticks and quotes for intraday markets of one or more sessions (docs/knowledge.md section 6, "Synthetic ticks").

Made after the bars exist and draw nothing from the bar RNG (own stream per symbol), so the bars stay bit-identical.
Per bar the ticks are a piecewise Brownian bridge through the bar's own bridge points (anchors: open, the sub-bar
closes, close), so first = O, last = C, max = H, min = L hold exactly. Stocks get trades with sizes (the sizes sum to
the bar volume) and NBBO quotes; forex gets bid / ask only (the bars are mid, bid and ask sit on the pipette grid).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from stm.generator import candles

NMAX_PER_MIN = 600           # cap on ticks per bar minute: keeps a stock-day near 200k rows
MIN_TICKS = 5
SAME_SIDE = 0.7              # P(next trade has the same side as the last one)
SPREAD_BPS = 2.0             # US large caps, typical NBBO spread
FX_SPREAD_PIPETTES = {"EURUSD": 2, "GBPUSD": 3, "USDJPY": 2, "USDCHF": 3, "AUDUSD": 3, "USDCAD": 3, "NZDUSD": 4}


class TickCheckError(AssertionError):
    pass


def _counts(tc: np.ndarray, v: np.ndarray, liq: np.ndarray, minutes: float, k: int) -> np.ndarray:
    n = np.clip(np.nan_to_num(tc), max(MIN_TICKS, k + 2), max(MIN_TICKS, k + 2, NMAX_PER_MIN * minutes)).astype(np.int64)
    n = np.minimum(n, np.floor(v).astype(np.int64))
    return np.where((v <= 0) | (liq <= 0), 0, n)


def _anchors(n: int, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions (0 .. n-1) and values of the anchors: open, then each bridge point, the last one at n-1."""
    k = len(vals) - 1
    pos = np.round(np.arange(k + 1) / k * (n - 1)).astype(np.int64)
    pos, first = np.unique(pos, return_index=True)
    return pos, vals[first]


def _bar_path(rng, n, o, h, lo, pts, tick):
    """Prices of one bar's n ticks: bridge through the anchors, rounded to the tick grid, clipped to [lo, h]."""
    vals = np.concatenate(([o], pts))
    A, av = _anchors(n, vals)
    inner = np.arange(1, len(A) - 1)
    if len(inner) and av.max() < h:                    # shocks may have moved the bar's range beyond its bridge points
        av[inner[np.argmax(av[inner])]] = h
    if len(inner) and av.min() > lo:
        av[inner[np.argmin(av[inner])]] = lo
    i = np.arange(n)
    sig = (h - lo) / (2.0 * np.sqrt(n)) + tick / 2.0
    w = np.cumsum(rng.normal(0.0, sig, n))
    x = np.interp(i, A, av) + (w - np.interp(i, A, w[A]))
    return x, A, av


def _spread_stock(price, tick, liq, minutes_since_open, ar):
    s0 = SPREAD_BPS * price / 1e4 / tick
    u = 1.0 + 1.5 * np.exp(-minutes_since_open / 10.0)
    return np.maximum(1.0, np.round(s0 * u * np.exp(ar) / max(liq, 0.1)))


def _spread_fx(sym, minute_of_day):
    """Spread in pipettes: x1 in the London / New York overlap, x2 in Asia, x1.5 elsewhere, x6 decaying around the rollover."""
    m = np.asarray(minute_of_day, float)
    u = ((m / 60.0) - 2.0) % 24.0                        # UTC hour (winter time)
    f = np.where((u >= 22.0) | (u < 7.0), 2.0, np.where((u >= 12.0) & (u < 16.0), 1.0, 1.5))
    f = f * (1.0 + 5.0 * np.exp(-m / 5.0))               # around 17:00 New York (market minute 0)
    return FX_SPREAD_PIPETTES.get(sym, 3) * f


def generate(market, seed: int | None = None) -> tuple[dict, dict]:
    """(ticks, quotes) of every tradeable symbol of an intraday market (N sessions; every bar of every session).
    Stocks: ticks = ts, price, size; quotes = ts, bid, ask, bid_size, ask_size (last per second).
    Forex: no ticks; quotes = ts, bid, ask for every tick. ts are market time (naive), like the bars."""
    seed = int(market.spec.seed if seed is None else seed)
    fx = market.meta.get("asset") == "forex"
    tf = market.meta["timeframe"]
    minutes = candles.TIMEFRAMES[tf][0]
    syms = [s for s in market.bars if s != "INDEX"]
    ticks, quotes = {}, {}
    for si, sym in enumerate(syms):
        rng = np.random.default_rng([seed, si, 0x7EC5])
        t, q = _symbol(market, sym, rng, fx, minutes)
        if t is not None:
            ticks[sym] = t
        quotes[sym] = q
    check(market, ticks, quotes)
    return ticks, quotes


def _symbol(market, sym, rng, fx: bool, minutes: int):
    b = market.bars[sym]
    sub = market.subbars[sym]
    kk = int(sub["k"].max()) + 1
    nb = len(b)
    pts = sub["close"].to_numpy(float).reshape(nb, kk)
    o, h, lo, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    v, tc = b["volume"].to_numpy(float), b["trade_count"].to_numpy(float)
    liq = b["liquidity"].to_numpy(float) if "liquidity" in b else np.ones(nb)
    tick = candles.fx_tick(sym) if fx else float((market.meta.get("process") or {}).get("tick", 0.01))
    n = _counts(tc, v, liq, minutes, kk)
    start = b["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
    day0 = (b["timestamp"].dt.normalize().to_numpy(dtype="datetime64[ns]")).astype("int64")
    ar = np.zeros(nb)
    z = rng.normal(0.0, 0.3 * np.sqrt(1 - 0.9 ** 2), nb)      # AR(1) log spread factor, one value per bar
    for i in range(1, nb):
        ar[i] = 0.9 * ar[i - 1] + z[i]
    ar -= 0.5 * 0.3 ** 2
    ts_all, px_all, sz_all, bid_all, ask_all, bs_all, as_all = [], [], [], [], [], [], []
    session_open = 0 if fx else 570
    side = 1
    for i in range(nb):
        m = int(n[i])
        if m <= 0:
            continue
        x, A, av = _bar_path(rng, m, o[i], h[i], lo[i], pts[i], tick)
        mid_minute = (start[i] - day0[i]) / 6e10 - session_open
        times = np.sort(rng.random(m)) * minutes * 6e10
        ts = start[i] + times.astype(np.int64)
        if fx:
            half = tick
            mm = np.round(np.clip(x, lo[i], h[i]) / half).astype(np.int64)
            mm[A] = np.round(av / half).astype(np.int64)
            mm[0], mm[-1] = round(o[i] / half), round(c[i] / half)
            s = np.maximum(2, np.round(_spread_fx(sym, mid_minute + times / 6e10) * np.exp(ar[i]) / max(liq[i], 0.1)))
            s = (s + (mm - s) % 2).astype(np.int64)             # parity: bid and ask land on the pipette grid, mid stays exact
            ts_all.append(ts)
            bid_all.append((mm - s) * half)
            ask_all.append((mm + s) * half)
            continue
        flips = rng.random(m) > SAME_SIDE
        side_i = side * np.cumprod(np.where(flips, -1.0, 1.0))
        q = side_i
        side = int(q[-1])
        s = _spread_stock(x, tick, liq[i], mid_minute + times / 6e10, ar[i])
        x = x + q * s * tick / 2.0
        p = np.clip(np.round(x / tick) * tick, lo[i], h[i])
        p[A] = av
        p[0], p[-1] = o[i], c[i]
        w = np.exp(rng.normal(0.0, 1.0, m))
        extra = int(max(v[i] - m, 0))
        size = 1.0 + (rng.multinomial(extra, w / w.sum()) if extra else 0)
        bid = np.where(q > 0, p - s * tick, p)
        ask = np.where(q > 0, p, p + s * tick)
        ts_all.append(ts)
        px_all.append(p)
        sz_all.append(np.asarray(size, float))
        bid_all.append(np.maximum(bid, tick))
        ask_all.append(ask)
        bs_all.append(np.round(300.0 * np.exp(rng.normal(0.0, 0.6, m))))
        as_all.append(np.round(300.0 * np.exp(rng.normal(0.0, 0.6, m))))
    if not ts_all:
        raise ValueError(f"{sym}: no bar has volume, so no ticks can be made")
    ts = np.concatenate(ts_all).astype("datetime64[ns]")
    if fx:
        return None, pd.DataFrame({"ts": ts, "bid": np.concatenate(bid_all), "ask": np.concatenate(ask_all)})
    ticks = pd.DataFrame({"ts": ts, "price": np.concatenate(px_all), "size": np.concatenate(sz_all)})
    qd = pd.DataFrame({"ts": ts, "bid": np.concatenate(bid_all), "ask": np.concatenate(ask_all),
                       "bid_size": np.concatenate(bs_all), "ask_size": np.concatenate(as_all)})
    qd["sec"] = qd["ts"].dt.floor("s") + pd.Timedelta(seconds=1)   # second's end: no look-ahead for a fill
    quotes = qd.groupby("sec", sort=True).last().reset_index().drop(columns="ts").rename(columns={"sec": "ts"})
    return ticks, quotes[["ts", "bid", "ask", "bid_size", "ask_size"]]


def check(market, ticks: dict, quotes: dict, tol: float = 1e-9) -> None:
    """Self-check: per bar first = O, last = C, max = H, min = L (stocks: trades; forex: mid of the quotes), every
    price inside [L, H]; forex bid / ask on the pipette grid. Raises TickCheckError."""
    fx = market.meta.get("asset") == "forex"
    minutes = candles.TIMEFRAMES[market.meta["timeframe"]][0]
    for sym, b in ((s, market.bars[s]) for s in (ticks if not fx else quotes)):
        d = quotes[sym] if fx else ticks[sym]
        px = ((d["bid"] + d["ask"]) / 2.0).to_numpy(float) if fx else d["price"].to_numpy(float)
        t = d["ts"].to_numpy(dtype="datetime64[ns]").astype("int64")
        start = b["timestamp"].to_numpy(dtype="datetime64[ns]").astype("int64")
        bar = np.searchsorted(start, t, side="right") - 1
        df = pd.DataFrame({"bar": bar, "px": px})
        g = df.groupby("bar", sort=True)["px"]
        first, last, mx, mn = g.first(), g.last(), g.max(), g.min()
        idx = first.index.to_numpy()
        for name, got, want in (("first", first, b["open"]), ("last", last, b["close"]), ("max", mx, b["high"]),
                                ("min", mn, b["low"])):
            bad = np.abs(got.to_numpy() - want.to_numpy(float)[idx]) > tol * np.maximum(1.0, np.abs(got.to_numpy()))
            if bad.any():
                raise TickCheckError(f"{sym}: {name} tick differs from the bar in {int(bad.sum())} bar(s), first bar {int(idx[bad][0])}")
        if fx:
            half = candles.fx_tick(sym)
            for side in ("bid", "ask"):
                r = d[side].to_numpy(float) / (2 * half)
                if np.abs(r - np.round(r)).max() > 1e-6:
                    raise TickCheckError(f"{sym}: {side} is off the pipette grid")


def crop_hours(market, hours: float) -> None:
    """Forex: keep only the first `hours` after the session open (bars, sub-bars, regimes, ticks, quotes), in place."""
    first = market.bars[next(iter(market.bars))]["timestamp"].iloc[0]
    cut = first + pd.Timedelta(minutes=round(hours * 60))
    for sym in market.bars:
        keep = market.bars[sym]["timestamp"] < cut
        n = int(keep.sum())
        market.bars[sym] = market.bars[sym][keep].reset_index(drop=True)
        market.regimes[sym] = market.regimes[sym][keep.to_numpy()].reset_index(drop=True)
        if sym in market.subbars:
            sb = market.subbars[sym]
            market.subbars[sym] = sb[sb["bar"] < n].reset_index(drop=True)
        for d in (market.ticks, market.quotes):
            if sym in d:
                d[sym] = d[sym][d[sym]["ts"] < cut].reset_index(drop=True)
        last = float(market.bars[sym]["close"].iloc[-1])
        market.meta.get("per_symbol", {}).get(sym, {})["last_close"] = last
    n = len(next(iter(market.bars.values())))
    market.meta.update(n_bars=n, last_timestamp=market.bars[next(iter(market.bars))]["timestamp"].iloc[-1].isoformat(),
                       hours=hours)
