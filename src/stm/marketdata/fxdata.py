"""Forex tick data: session windows, bid/ask merge, downloads (cTrader default, Dukascopy opt-in) and 1Min mid bars.

market_data/<source>/<PAIR>/ticks/<YYYY-MM-DD>.parquet  columns ts (UTC), bid, ask. The day is the fx session label:
the session that ends at 17:00 New York on that day (Monday starts Sunday 17:00).
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pandas as pd

from stm.marketdata import dukascopy, store

SOURCES = ("ctrader", "dukascopy")
MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD")
TZ = "America/New_York"


def window(day: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """UTC start / end of the fx session labelled `day`: previous day 17:00 to `day` 17:00 New York."""
    end = pd.Timestamp(f"{day} 17:00", tz=TZ)
    start = pd.Timestamp(f"{(pd.Timestamp(day) - pd.Timedelta(days=1)):%Y-%m-%d} 17:00", tz=TZ)
    return start.tz_convert("UTC"), end.tz_convert("UTC")


def merge_quotes(bid: pd.DataFrame, ask: pd.DataFrame) -> pd.DataFrame:
    """Two price streams (ts, price) to one ts, bid, ask frame, each side held until its next tick (as-of merge)."""
    b = bid.drop_duplicates("ts", keep="last").set_index("ts")["price"]
    a = ask.drop_duplicates("ts", keep="last").set_index("ts")["price"]
    idx = b.index.union(a.index)
    df = pd.DataFrame({"bid": b.reindex(idx).ffill(), "ask": a.reindex(idx).ffill()}).dropna()
    df = df[df["ask"] >= df["bid"]].rename_axis("ts").reset_index()
    return df.astype({"bid": "float64", "ask": "float64"})


def minute_bars(ticks: pd.DataFrame, sess) -> pd.DataFrame:
    """1Min mid bars on market (shifted local) time from a ticks frame; volume and trade_count = tick count."""
    from stm.marketdata import sessions

    mid = (ticks["bid"] + ticks["ask"]) / 2.0
    local = sessions.to_local(ticks["ts"], sess)
    g = pd.DataFrame({"m": mid.to_numpy()}, index=pd.DatetimeIndex(local.dt.floor("min")))
    r = g.groupby(level=0)["m"]
    out = pd.DataFrame({"open": r.first(), "high": r.max(), "low": r.min(), "close": r.last(),
                        "volume": r.count().astype(float), "trade_count": r.count().astype(float), "vwap": r.mean()})
    out.index.name = "timestamp"
    return out


def quotes_local(ticks: pd.DataFrame, sess) -> pd.DataFrame:
    """ts (market time, naive), bid, ask for the engine."""
    from stm.marketdata import sessions

    return pd.DataFrame({"ts": sessions.to_local(ticks["ts"], sess).to_numpy(dtype="datetime64[ns]"),
                         "bid": ticks["bid"].to_numpy(float), "ask": ticks["ask"].to_numpy(float)})


def tick_days(root: Path, pairs=MAJORS) -> dict[str, list[str]]:
    """day -> [pair] over every fx source."""
    out: dict[str, set] = {}
    for src in SOURCES:
        for pair in pairs:
            d = store.symbol_dir(root, src, pair) / "ticks"
            for f in (d.glob("*.parquet") if d.is_dir() else []):
                out.setdefault(f.stem, set()).add(pair)
    return {d: sorted(s) for d, s in sorted(out.items())}


def find_ticks(root: Path, pair: str, day: str) -> Path | None:
    for src in SOURCES:
        f = store.symbol_dir(root, src, pair) / "ticks" / f"{day}.parquet"
        if f.is_file():
            return f
    return None


def delete_ticks(root: Path, day: str | None = None) -> int:
    """Delete the stored forex tick files (one day or all); returns the files removed. Depth files stay."""
    n = 0
    for src in SOURCES:
        for pair in MAJORS:
            d = store.symbol_dir(root, src, pair) / "ticks"
            for f in (list(d.glob(f"{day or '*'}.parquet*")) if d.is_dir() else []):
                f.unlink()
                n += 1
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
    return n


def write_ticks(root: Path, source: str, pair: str, day: str, df: pd.DataFrame) -> None:
    store._atomic_parquet(df, store.symbol_dir(root, source, pair) / "ticks" / f"{day}.parquet")


async def _ctrader_day(root: Path, pairs: list[str], day: str, creds: dict, *, demo: bool, host, port, tls, log,
                       should_stop, session_factory) -> dict:
    from stm.marketdata.ctrader import client as ct
    from stm.marketdata.ctrader import pb

    out = {"done": 0, "skipped": 0, "failed": [], "stopped": False}
    todo = []
    for p in pairs:
        if (store.symbol_dir(root, "ctrader", p) / "ticks" / f"{day}.parquet").is_file():
            out["skipped"] += 1
        else:
            todo.append(p)
    if not todo:
        return out
    start, end = window(day)
    c, acct = await (session_factory or ct.open_session)(creds, demo=demo, host=host, port=port, tls=tls)
    try:
        ids = await c.symbols(acct)
        for p in todo:
            if should_stop():
                out["stopped"] = True
                break
            if p not in ids:
                log(f"{p}: not offered by this account")
                out["failed"].append(p)
                continue
            sides = []
            for qt in (pb.QUOTE_BID, pb.QUOTE_ASK):
                rows = await c.tick_data(acct, ids[p], qt, int(start.timestamp() * 1000), int(end.timestamp() * 1000) - 1)
                sides.append(pd.DataFrame({"ts": pd.to_datetime([r[0] for r in rows], unit="ms", utc=True).as_unit("ns"),
                                           "price": [r[1] / ct.PRICE_SCALE for r in rows]}))
            df = merge_quotes(*sides)
            if df.empty:
                log(f"{p} {day}: no ticks returned")
                out["failed"].append(p)
                continue
            write_ticks(root, "ctrader", p, day, df)
            log(f"{p} {day}: {len(df):,} ticks")
            out["done"] += 1
    finally:
        await c.close()
    return out


def fetch_day(root: Path, source: str, pairs: list[str], day: str, *, creds: dict | None = None, demo: bool = True,
              accepted: bool = False, host=None, port=5035, tls=True, log=print, should_stop=lambda: False,
              session_factory=None, opener=None, sleep=None) -> dict:
    """Download one fx session of bid/ask ticks per pair. Returns {done, skipped, failed, stopped}.
    Dukascopy refuses unless accepted=True (the explicit `--source dukascopy`)."""
    pairs = [p.upper() for p in pairs]
    bad = [p for p in pairs if p not in MAJORS]
    if bad:
        raise ValueError(f"forex pairs are: {', '.join(MAJORS)} (not {', '.join(bad)})")
    if source == "ctrader":
        return asyncio.run(_ctrader_day(root, pairs, day, creds, demo=demo, host=host, port=port, tls=tls, log=log,
                                        should_stop=should_stop, session_factory=session_factory))
    if source != "dukascopy":
        raise ValueError("source must be ctrader or dukascopy")
    if not accepted:
        raise dukascopy.DukascopyRefused("Dukascopy is off by default: pass --source dukascopy explicitly "
                                         "(personal use only, see the terms warning)")
    warning = dukascopy.warn_once(root)
    if warning:
        log(warning)
    out = {"done": 0, "skipped": 0, "failed": [], "stopped": False}
    start, end = window(day)
    kw = {k: v for k, v in (("opener", opener), ("sleep", sleep)) if v is not None}
    for p in pairs:
        if (store.symbol_dir(root, "dukascopy", p) / "ticks" / f"{day}.parquet").is_file():
            out["skipped"] += 1
            continue
        df = dukascopy.fetch_hours(p, start, end, log=log, should_stop=should_stop, **kw)
        if df is None:
            out["stopped"] = True
            break
        if df.empty:
            out["failed"].append(p)
            continue
        write_ticks(root, "dukascopy", p, day, df)
        out["done"] += 1
    return out
