"""Fixtures for real-data tests: small, local, deterministic bars written into a temp market_data/ (no network).

US stocks are written like the Alpaca downloader stores them (UTC, RTH 1Min + 1Day)."""

import numpy as np
import pandas as pd

from stm.generator.candles import BAR_COLUMNS
from stm.marketdata import alpaca, sessions, store


def _walk(n, seed, start=100.0, vol=0.0006):
    rng = np.random.default_rng(seed)
    c = start * np.exp(np.cumsum(rng.normal(0, vol, n)))
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 3, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 3, n)))
    v = rng.integers(500, 5000, n).astype(float)
    return o, h, lo, c, v


def minute_frame(local_minutes: pd.DatetimeIndex, tz: str, seed: int, start=100.0, vol=0.0006):
    """1Min bars for naive local session minutes; timestamps converted to UTC (inverse of sessions.to_local)."""
    o, h, lo, c, v = _walk(len(local_minutes), seed, start, vol)
    loc = pd.Series(local_minutes)
    ts = loc.dt.tz_localize(tz).dt.tz_convert("UTC")
    return pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                         "trade_count": np.maximum(v // 10, 1), "vwap": (h + lo + c) / 3})[list(BAR_COLUMNS)]


def session_minutes(days, segments):
    out = []
    for d in days:
        for a, b in segments:
            out += list(pd.Timestamp(d) + pd.to_timedelta(np.arange(a, b), unit="m"))
    return pd.DatetimeIndex(out)


def daily_from_minutes(m: pd.DataFrame, tz: str) -> pd.DataFrame:
    loc = m["timestamp"].dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()
    g = m.groupby(loc.to_numpy())
    d = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum(), "trade_count": g["trade_count"].sum(),
                      "vwap": g["vwap"].mean()})
    d.insert(0, "timestamp", pd.DatetimeIndex(d.index).tz_localize(tz).tz_convert("UTC"))
    return d.reset_index(drop=True)[list(BAR_COLUMNS)]


def put_us(root, symbol, days, seed, start=100.0, with_minutes=True):
    """An Alpaca-style stored symbol (SIP split-adjusted RTH minutes + a 1Day file)."""
    segs = sessions.get("us").segments
    m = minute_frame(session_minutes(days, segs), "America/New_York", seed, start)
    base = alpaca._base_meta(symbol, symbol, "us")
    if with_minutes:
        store.write_bars(root, "alpaca", symbol, "1Min", m)
        store.refresh_meta(root, "alpaca", symbol, base, "1Min")
    store.write_bars(root, "alpaca", symbol, "1Day", daily_from_minutes(m, "America/New_York"))
    store.refresh_meta(root, "alpaca", symbol, base, "1Day")
    return m


def bdays(start, n):
    return list(pd.bdate_range(start, periods=n))


def put_daily(root, source, sym, seed, start, vol, n, session_id, first="2016-01-04", common=None, beta=0.8):
    """1Day-only symbol on business days; `common` (array of n returns) gives a shared factor so correlations exist."""
    rng = np.random.default_rng(seed)
    r = rng.standard_t(5, n) * vol / np.sqrt(5 / 3)
    if common is not None:
        r = beta * common + np.sqrt(1 - beta ** 2) * r
    c = start * np.exp(np.cumsum(r))
    o = np.concatenate(([c[0]], c[:-1])) * np.exp(rng.normal(0, vol / 4, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, vol / 3, n)))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, vol / 3, n)))
    v = rng.integers(10_000, 90_000, n).astype(float)
    idx = pd.Series(pd.bdate_range(first, periods=n))
    ts = sessions.to_utc(idx, sessions.get(session_id))
    df = pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                       "trade_count": v / 10, "vwap": (h + lo + c) / 3})[list(BAR_COLUMNS)]
    base = alpaca._base_meta(sym, sym, session_id)
    store.write_bars(root, source, sym, "1Day", df)
    store.refresh_meta(root, source, sym, base, "1Day")
    return df


# a Tokyo-like session (lunch break, close moved 15:00 -> 15:30 on 2024-11-05): exercises the generic session rules
TSE = sessions.Session("tse", "Asia/Tokyo", ((9 * 60, 11 * 60 + 30), (12 * 60 + 30, 15 * 60)), 245,
                       changes=(("2024-11-05", ((9 * 60, 11 * 60 + 30), (12 * 60 + 30, 15 * 60 + 30))),))
