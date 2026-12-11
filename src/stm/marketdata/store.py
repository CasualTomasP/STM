"""market_data/ on disk: parquet bars (UTC) and a meta.json per symbol.

market_data/<source>/<SYMBOL>/meta.json
market_data/<source>/<SYMBOL>/1Day.parquet
market_data/<source>/<SYMBOL>/1Min/<year>.parquet      one file per year: an update rewrites only the current year
Columns are generator.candles.BAR_COLUMNS; `timestamp` is the bar start, tz-aware UTC.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from stm.generator.candles import BAR_COLUMNS
from stm.workspace.store import check_id

META_SCHEMA = 1
LICENSE_NOTE = {"alpaca": "Alpaca Basic plan, non-professional use; do not redistribute"}


def symbol_dir(root: Path, source: str, symbol: str) -> Path:
    return Path(root) / check_id(source, "source") / check_id(symbol, "symbol")


def _atomic_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def empty_bars() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="datetime64[ns, UTC]" if c == "timestamp" else "float64")
                         for c in BAR_COLUMNS})


def _files(folder: Path, timeframe: str) -> list[Path]:
    if timeframe == "1Day":
        f = folder / "1Day.parquet"
        return [f] if f.is_file() else []
    return sorted((folder / "1Min").glob("*.parquet"))


def read_bars(root: Path, source: str, symbol: str, timeframe: str, since=None) -> pd.DataFrame:
    """All stored bars of a timeframe, oldest first (empty frame when nothing is stored)."""
    files = _files(symbol_dir(root, source, symbol), timeframe)
    if since is not None and timeframe == "1Min":
        files = [f for f in files if int(f.stem) >= pd.Timestamp(since).year]
    if not files:
        return empty_bars()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def write_bars(root: Path, source: str, symbol: str, timeframe: str, df: pd.DataFrame) -> None:
    """Merge `df` into the stored bars (same timestamp: the new row wins) and write atomically."""
    if df.empty:
        return
    folder = symbol_dir(root, source, symbol)
    df = df[list(BAR_COLUMNS)]
    if timeframe == "1Day":
        parts = {None: folder / "1Day.parquet"}
        groups = {None: df}
    else:
        groups = {y: g for y, g in df.groupby(df["timestamp"].dt.year)}
        parts = {y: folder / "1Min" / f"{y}.parquet" for y in groups}
    for key, g in groups.items():
        path = parts[key]
        if path.is_file():
            g = pd.concat([pd.read_parquet(path), g], ignore_index=True)
        g = g.drop_duplicates("timestamp", keep="last").sort_values("timestamp").reset_index(drop=True)
        _atomic_parquet(g, path)


def clear_bars(root: Path, source: str, symbol: str, timeframe: str) -> None:
    for f in _files(symbol_dir(root, source, symbol), timeframe):
        f.unlink()


def read_meta(root: Path, source: str, symbol: str) -> dict:
    path = symbol_dir(root, source, symbol) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write_meta(root: Path, source: str, symbol: str, meta: dict) -> None:
    folder = symbol_dir(root, source, symbol)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp, folder / "meta.json")


def refresh_meta(root: Path, source: str, symbol: str, base: dict, timeframe: str, **extra) -> dict:
    """Create meta.json from `base` if missing, then record the stored range of `timeframe`
    (first / last bar, rows) and any `extra` keys of that timeframe (e.g. complete_years)."""
    meta = read_meta(root, source, symbol)
    if not meta:
        meta = {"schema": META_SCHEMA, "source": source, "symbol": symbol, "stored_tz": "UTC",
                "license": LICENSE_NOTE.get(source, ""), **base}
    meta["asof"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    df = pd.concat([pd.read_parquet(f, columns=["timestamp"]) for f in
                    _files(symbol_dir(root, source, symbol), timeframe)] or [empty_bars()[["timestamp"]]])
    tf = meta.setdefault("timeframes", {}).setdefault(timeframe, {})
    tf.update(extra)
    if len(df):
        tf.update(first=df["timestamp"].min().isoformat(), last=df["timestamp"].max().isoformat(),
                  rows=int(len(df)), fetched_at=meta["asof"])
    elif not tf:   # keep months_done / missing_ranges recorded while no bar is stored
        meta["timeframes"].pop(timeframe, None)
    write_meta(root, source, symbol, meta)
    return meta


def scan(root: Path) -> list[tuple[str, str]]:
    """(source, symbol) of every stored symbol."""
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted((s.name, d.name) for s in root.iterdir() if s.is_dir() and not s.name.startswith("_")
                  for d in s.iterdir() if (d / "meta.json").is_file())


# -- trades (tick data): market_data/<source>/<SYMBOL>/trades/<YYYY-MM-DD>.parquet, columns ts (UTC), price, size ------

def trades_dir(root: Path, source: str, symbol: str) -> Path:
    return symbol_dir(root, source, symbol) / "trades"


def trade_days(root: Path, source: str, symbol: str) -> list[str]:
    d = trades_dir(root, source, symbol)
    return sorted(f.stem for f in d.glob("*.parquet")) if d.is_dir() else []


def write_trades(root: Path, source: str, symbol: str, day: str, df: pd.DataFrame) -> None:
    _atomic_parquet(df, trades_dir(root, source, symbol) / f"{day}.parquet")


def read_trades(root: Path, source: str, symbol: str, day: str) -> pd.DataFrame:
    return pd.read_parquet(trades_dir(root, source, symbol) / f"{day}.parquet")


def trades_status(root: Path, source: str = "alpaca") -> list[dict]:
    """One row per symbol that has trade files: days, first / last day, size in MB."""
    base = Path(root) / source
    out = []
    for d in (sorted(base.iterdir()) if base.is_dir() else []):
        files = sorted((d / "trades").glob("*.parquet")) if (d / "trades").is_dir() else []
        if files:
            out.append({"symbol": d.name, "days": len(files), "first": files[0].stem, "last": files[-1].stem,
                        "mb": round(sum(f.stat().st_size for f in files) / 1e6, 1)})
    return out


def delete_trades(root: Path, source: str = "alpaca", symbol: str | None = None, day: str | None = None) -> int:
    """Delete trade and quote files of one symbol (or all), of one day (or all); bar data is never touched.
    Returns the files removed."""
    base = Path(root) / source
    syms = [symbol] if symbol else [d.name for d in sorted(base.iterdir()) if d.is_dir()] if base.is_dir() else []
    n = 0
    for s in syms:
        for folder in (trades_dir(root, source, s), quotes_dir(root, source, s)):
            for f in (list(folder.glob(f"{day or '*'}.parquet*")) if folder.is_dir() else []):
                f.unlink()
                n += 1
            if folder.is_dir() and not any(folder.iterdir()):
                folder.rmdir()
    return n


# -- quotes (stocks, opt-in): market_data/alpaca/<SYMBOL>/quotes/<YYYY-MM-DD>.parquet, last quote per second ----------
# columns ts (UTC), bid, ask, bid_size, ask_size

def quotes_dir(root: Path, source: str, symbol: str) -> Path:
    return symbol_dir(root, source, symbol) / "quotes"


def quote_days(root: Path, source: str, symbol: str) -> list[str]:
    d = quotes_dir(root, source, symbol)
    return sorted(f.stem for f in d.glob("*.parquet")) if d.is_dir() else []


def write_quotes(root: Path, source: str, symbol: str, day: str, df: pd.DataFrame) -> None:
    _atomic_parquet(df, quotes_dir(root, source, symbol) / f"{day}.parquet")


def read_quotes(root: Path, source: str, symbol: str, day: str) -> pd.DataFrame:
    return pd.read_parquet(quotes_dir(root, source, symbol) / f"{day}.parquet")


def fine_days(root: Path, source: str = "alpaca") -> list[dict]:
    """Downloaded tick days, newest first: {day, symbols (count), symbol_list, quotes (every symbol has quotes)}."""
    base = Path(root) / source
    trades: dict[str, set] = {}
    quotes: dict[str, set] = {}
    for d in (sorted(base.iterdir()) if base.is_dir() else []):
        for sub, acc in (("trades", trades), ("quotes", quotes)):
            for f in (d / sub).glob("*.parquet") if (d / sub).is_dir() else []:
                acc.setdefault(f.stem, set()).add(d.name)
    return [{"day": day, "symbols": len(s), "symbol_list": sorted(s), "quotes": s <= quotes.get(day, set())}
            for day, s in sorted(trades.items(), reverse=True)]


def depth_status(root: Path) -> dict:
    """Depth collector files: days collected (any pair) and how many of them have gaps."""
    base = Path(root) / "ctrader"
    days: set[str] = set()
    gap_days: set[str] = set()
    for d in (sorted(base.iterdir()) if base.is_dir() else []):
        dd = d / "depth"
        if not dd.is_dir():
            continue
        days |= {f.stem for f in dd.glob("*.parquet")}
        g = dd / "gaps.json"
        if g.is_file():
            try:
                for gap in json.loads(g.read_text(encoding="utf-8")).get("gaps", []):
                    gap_days.add(str(gap["start"])[:10])
            except (OSError, ValueError, KeyError):
                pass
    return {"days": len(days), "gap_days": len(gap_days & days) if days else 0}
