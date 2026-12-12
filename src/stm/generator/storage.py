"""Save / load generated markets and export them to CSV.

db/markets/<market_id>/
  bars_<SYM>.parquet      timestamp, open, high, low, close, volume, trade_count, vwap
  subbars_<SYM>.parquet   bar (parent index), k, open, high, low, close, volume (intrabar replay; may be missing)
  ticks_<SYM>.parquet     one-session markets: ts, price, size (trades; synthetic stocks)
  quotes_<SYM>.parquet    one-session markets: ts, bid, ask [, bid_size, ask_size] (market time; fills use them)
  regimes_<SYM>.parquet   timestamp, regime (true regime per bar, labels.py), state (hidden chain), high_vol
  meta.json               spec, scenario, stylized stats, regime summary
exports/market/<market_id>_<SYM>.csv
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd

from stm.generator import candles
from stm.generator.regimes import REGIMES
from stm.generator.universe import Market, MarketSpec
from stm.workspace.fileio import clean
from stm.workspace.store import Store, StoreError, check_id


class MarketNotFound(LookupError):
    pass


def save(store: Store, market: Market) -> Path:
    """Write the market atomically (temp folder, then rename)."""
    final = store.market_dir(market.id)
    tmp = final.with_name(final.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for sym in market.symbols:
        check_id(sym, "symbol")
        market.bars[sym].to_parquet(tmp / f"bars_{sym}.parquet", index=False)
        market.regimes[sym].to_parquet(tmp / f"regimes_{sym}.parquet", index=False)
        if sym in market.subbars:
            market.subbars[sym].to_parquet(tmp / f"subbars_{sym}.parquet", index=False)
        for kind, frames in (("ticks", market.ticks), ("quotes", market.quotes)):
            if sym in frames:
                frames[sym].to_parquet(tmp / f"{kind}_{sym}.parquet", index=False)
    (tmp / "meta.json").write_text(
        json.dumps(clean(market.meta), indent=2), encoding="utf-8"
    )
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    return final


def load_meta(store: Store, market_id: str) -> dict:
    path = _market_dir(store, market_id) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    from stm.generator import labels

    if meta.get("labels_version", 0) < labels.VERSION:
        meta = _relabel(store, market_id, meta)
    return meta


def _dpy(meta: dict) -> float:
    """Trading days per year of a saved market (real-data markets store it; generated ones use the default)."""
    return float(meta.get("days_per_year") or (meta.get("session") or {}).get("days_per_year") or candles.TRADING_DAYS)


def _relabel(store: Store, market_id: str, meta: dict) -> dict:
    """Market saved with older true-regime rules: label every symbol again from its price path and rewrite
    the regime files and summaries in place (once). The hidden generator chain (`state`) is kept."""
    from stm.generator import labels

    folder = _market_dir(store, market_id)
    per = meta.setdefault("per_symbol", {})
    frames = {}
    forex, dpy = market_asset(meta)[0] == "forex", _dpy(meta)
    for sym in meta.get("symbols", []):
        bars = load_bars(store, market_id, sym)
        p = folder / f"regimes_{check_id(sym, 'symbol')}.parquet"
        old = pd.read_parquet(p) if p.is_file() else pd.DataFrame({"regime": ["range"] * len(bars)})
        state = (old["state"] if "state" in old else old["regime"]).astype(str).to_numpy()
        lab, quality = labels.symbol_quality(bars, forex, dpy)
        frames[sym] = pd.DataFrame({"timestamp": bars["timestamp"],
                                    "regime": pd.Categorical(lab, categories=list(labels.TRUE_REGIMES)),
                                    "state": pd.Categorical(state, categories=list(REGIMES))})
        per.setdefault(sym, {}).update(quality)
    if "INDEX" in per and "regimes" in per["INDEX"]:
        meta["regimes"] = per["INDEX"]["regimes"]
    meta["labels_version"] = labels.VERSION
    try:
        for sym, df in frames.items():
            tmp = folder / f"regimes_{sym}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            tmp.replace(folder / f"regimes_{sym}.parquet")
        tmp = folder / "meta.json.tmp"
        tmp.write_text(json.dumps(clean(meta), indent=2), encoding="utf-8")
        tmp.replace(folder / "meta.json")
    except OSError:
        pass                                    # read-only folder: labels are recomputed on every load
    return meta


def load_bars(store: Store, market_id: str, symbol: str) -> pd.DataFrame:
    path = _market_dir(store, market_id) / f"bars_{check_id(symbol, 'symbol')}.parquet"
    if not path.is_file():
        raise MarketNotFound(f"symbol {symbol!r} not in market {market_id}")
    return pd.read_parquet(path)


def load_regimes(store: Store, market_id: str, symbol: str) -> pd.DataFrame:
    path = _market_dir(store, market_id) / f"regimes_{check_id(symbol, 'symbol')}.parquet"
    if not path.is_file():
        raise MarketNotFound(f"symbol {symbol!r} not in market {market_id}")
    from stm.generator import labels

    meta = load_meta(store, market_id)          # relabels markets saved with older rules (once)
    df = pd.read_parquet(path)
    on_disk = json.loads((_market_dir(store, market_id) / "meta.json").read_text(encoding="utf-8"))
    if ("state" not in df or not set(df["regime"].astype(str)) <= set(labels.TRUE_REGIMES)
            or on_disk.get("labels_version", 0) < labels.VERSION):
        # not rewritten (read-only folder): label from the price path in memory
        bars = load_bars(store, market_id, symbol)
        lab = labels.symbol_quality(bars, market_asset(meta)[0] == "forex", _dpy(meta))[0]
        df = pd.DataFrame({"timestamp": df["timestamp"], "regime": lab,
                           "state": (df["state"] if "state" in df else df["regime"]).astype(str)})
    df["regime"] = pd.Categorical(df["regime"].astype(str), categories=list(labels.TRUE_REGIMES))
    df["state"] = pd.Categorical(df["state"].astype(str), categories=list(REGIMES))
    return df


def load(store: Store, market_id: str) -> Market:
    meta = load_meta(store, market_id)
    spec = MarketSpec(**meta["spec"])
    bars = {s: load_bars(store, market_id, s) for s in meta["symbols"]}
    regs = {s: load_regimes(store, market_id, s) for s in meta["symbols"]}
    folder = _market_dir(store, market_id)
    subs = {s: pd.read_parquet(folder / f"subbars_{s}.parquet") for s in meta["symbols"]
            if (folder / f"subbars_{s}.parquet").is_file()}
    extra = {kind: {s: pd.read_parquet(folder / f"{kind}_{s}.parquet") for s in meta["symbols"]
                    if (folder / f"{kind}_{s}.parquet").is_file()} for kind in ("ticks", "quotes")}
    return Market(id=market_id, spec=spec, bars=bars, regimes=regs, meta=meta, subbars=subs, **extra)


def list_saved(store: Store) -> list[dict]:
    """Saved markets with a short label, newest first."""
    out = []
    for mid in store.list_markets():
        if mid.endswith(".tmp"):
            continue
        try:
            meta = load_meta(store, mid)
        except (MarketNotFound, OSError, json.JSONDecodeError, StoreError):
            continue
        spec = meta.get("spec", {})
        asset, unsupported = market_asset(meta)
        out.append({
            "asset": asset, "mode": meta.get("mode") or ("intraday" if meta.get("n_days") == 1 else "daily"),
            "kind": meta.get("kind", "synthetic"), "day": (meta.get("intraday") or {}).get("day"),
            "n_days": meta.get("n_days"), "unsupported": unsupported,
            "id": mid,
            "label": f"{spec.get('preset')} · {spec.get('seed')}",
            "hours": meta.get("hours"),
            "years": spec.get("years"),
            "symbols": spec.get("symbols"),
            "timeframe": spec.get("timeframe"),
            "created": meta.get("created", ""),
        })
    out.sort(key=lambda m: m["created"], reverse=True)
    return out


_OLD_FOREX = re.compile(r"forex|[a-z]{3}usd|usd[a-z]{3}|(^|[-_])fx", re.I)


def market_asset(meta: dict) -> tuple[str, bool]:
    """(asset class, unsupported): hybrid markets and markets saved before forex came back have no `asset` key; a forex-looking
    preset or symbol marks them unsupported (they were built by the removed forex code)."""
    if meta.get("kind") == "hybrid" or meta.get("hybrid"):        # built by the removed hybrid feature
        return meta.get("asset") or "stocks", True
    if meta.get("asset"):
        return meta["asset"], False
    spec = meta.get("spec") or {}
    names = [str(spec.get("preset", ""))] + [str(x) for x in meta.get("symbols", [])[:3]]
    return ("forex", True) if any(_OLD_FOREX.search(n) for n in names) else ("stocks", False)


def delete(store: Store, market_id: str) -> None:
    shutil.rmtree(_market_dir(store, market_id))


def export_csv(store: Store, market_id: str, symbols: list[str] | None = None) -> list[Path]:
    """Export symbols (default: all incl. INDEX) to exports/market/."""
    meta = load_meta(store, market_id)
    wanted = symbols or meta["symbols"]
    unknown = [s for s in wanted if s not in meta["symbols"]]
    if unknown:
        raise MarketNotFound(f"symbol(s) not in market {market_id}: {', '.join(unknown)}")
    out_dir = store.export_dir("market")
    out_dir.mkdir(parents=True, exist_ok=True)
    daily = meta.get("timeframe") == "1Day"
    paths = []
    for sym in wanted:
        df = load_bars(store, market_id, sym)[list(candles.BAR_COLUMNS)].copy()
        fmt = "%Y-%m-%d" if daily else "%Y-%m-%d %H:%M:%S"
        df["timestamp"] = df["timestamp"].dt.strftime(fmt)
        path = out_dir / f"{market_id}_{sym}.csv"
        df.to_csv(path, index=False, float_format="%.4f", lineterminator="\n")
        paths.append(path)
    return paths


def _market_dir(store: Store, market_id: str) -> Path:
    d = store.market_dir(market_id)
    if not (d / "meta.json").is_file():
        raise MarketNotFound(f"market {market_id!r} not found in {store.markets_dir}")
    return d
