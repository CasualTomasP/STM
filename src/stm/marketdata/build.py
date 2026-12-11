"""Real-data presets: turn stored market_data/ bars into a normal STM market (saved with generator.storage.save).

All symbols of a preset share one session. Bars are converted to naive local session time, put on one grid
(every session minute / day of the reference symbol's trading days; a missing bar is flat at the previous
close with volume 0) and resampled from 1Min (anchored at each session segment's open) or taken from 1Day.
"""

from __future__ import annotations

import functools
import hashlib
import json
from datetime import datetime
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from stm import __version__
from stm.generator import candles, labels as mlabels, stylized
from stm.generator.universe import INDEX_SYMBOL, Market, MarketSpec
from stm.marketdata import fxdata, sessions, store

TIMEFRAMES = ("1Day", "1Hour", "15Min", "5Min", "1Min")
EARLY_CLOSE_MIN = 30                   # a day ending more than this many minutes early is an early close
_COLS = ["open", "high", "low", "close", "volume", "trade_count", "vwap"]


class DataMissing(LookupError):
    pass


STOCKS_PRESET = "real-us-stocks"
_ROOT: Path | None = None              # workspace folder (set by the app / MCP server); else STM_HOME / the working folder


def set_root(root: Path) -> None:
    global _ROOT
    _ROOT = Path(root)


def stocks_file() -> Path:
    from stm import config
    return (_ROOT or config.find_app_root()) / "stocks.json"


@functools.cache
def _merged(path: str, mtime: int) -> dict:
    ds = yaml.safe_load(resources.files("stm").joinpath("defaults", "datasets.yaml").read_text(encoding="utf-8"))
    if mtime:                          # the user's stock list replaces the bundled one (defaults/ is read-only)
        try:
            mine = json.loads(Path(path).read_text(encoding="utf-8"))["symbols"]
        except (OSError, ValueError, KeyError):
            mine = None
        if mine:
            for t in mine:
                ds["symbols"].setdefault(t, {"source": "alpaca", "vendor": t, "session": "us"})
            ds["presets"][STOCKS_PRESET]["symbols"] = list(mine)
    return ds


def datasets() -> dict:
    f = stocks_file()
    return _merged(str(f), f.stat().st_mtime_ns if f.is_file() else 0)


def save_stocks(symbols: list[str]) -> list[str]:
    """Persist the user's stock list (benchmark excluded) in the workspace."""
    bench = datasets()["presets"][STOCKS_PRESET].get("benchmark")
    out = list(dict.fromkeys(s for s in symbols if s != bench))
    if not out:
        raise ValueError("the stock list cannot be empty")
    f = stocks_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"symbols": out}), encoding="utf-8")
    return out


def fetch_command(symbols: list[str]) -> str:
    return f"stm data fetch --symbols {','.join(symbols)}"


def _tf_info(root: Path, source: str, symbol: str, tf: str) -> dict | None:
    return store.read_meta(root, source, symbol).get("timeframes", {}).get(tf)


def coverage(root: Path, preset: str) -> dict:
    """Per-symbol stored range of a real preset, for `stm data status` and the UI."""
    ds = datasets()
    p = ds["presets"][preset]
    names = list(p["symbols"]) + ([p["benchmark"]] if p.get("benchmark") and p["benchmark"] not in p["symbols"] else [])
    rows, missing = [], []
    for s in names:
        src = ds["symbols"][s]["source"]
        tfs = {tf: _tf_info(root, src, s, tf) for tf in ("1Day", "1Min")}
        tfs = {k: {"first": v["first"][:10], "last": v["last"][:10], "rows": v["rows"]} for k, v in tfs.items() if v}
        if not tfs:
            missing.append(s)
        rows.append({"symbol": s, "source": src, "timeframes": tfs})
    have = [r for r in rows if r["timeframes"]]
    return {"preset": preset, "description": p.get("description", ""), "session": p["session"], "symbols": rows,
            "missing": missing,
            "first": max((min(v["first"] for v in r["timeframes"].values()) for r in have), default=None),
            "last": min((max(v["last"] for v in r["timeframes"].values()) for r in have), default=None),
            "timeframes": sorted({tf for r in have for tf in r["timeframes"]}),
            "command": fetch_command(missing) if missing else None}


def status(root: Path) -> list[dict]:
    """One row per stored symbol."""
    out = []
    for source, symbol in store.scan(root):
        meta = store.read_meta(root, source, symbol)
        out.append({"symbol": symbol, "source": source, "vendor": meta.get("vendor_symbol", ""),
                    "session": meta.get("session", ""), "timeframes": meta.get("timeframes", {}),
                    "price_side": meta.get("price_side"),
                    "fallback_ranges": meta.get("timeframes", {}).get("1Min", {}).get("fallback_ranges", [])})
    return out


# -- loading and the bar grid ---------------------------------------------------------------------

def _load_local(root: Path, info: dict, symbol: str, tf: str, sess: sessions.Session, since=None) -> pd.DataFrame:
    df = store.read_bars(root, info["source"], symbol, tf, since=since)
    if df.empty:
        raise DataMissing(f"no {tf} data for {symbol}; run: {fetch_command([symbol])}")
    local = sessions.to_local(df["timestamp"], sess)
    keep = sessions.in_session(local, sess) if tf == "1Min" else (local.dt.day_of_week < 5).to_numpy()
    df = df.assign(timestamp=local)[keep]
    return df.drop_duplicates("timestamp", keep="last").set_index("timestamp")[_COLS]


def _early_closes(ref: pd.DataFrame, days: pd.DatetimeIndex, sess: sessions.Session) -> dict[str, int]:
    """Data-driven early closes: days whose last reference bar ends well before the regular close."""
    mins = ref.index.hour * 60 + ref.index.minute
    last = pd.Series(mins, index=ref.index).groupby(ref.index.normalize()).max() + 1
    out = {}
    for day in days:
        end = int(last.get(day, 0))
        if end and end < sess.close_min(day) - EARLY_CLOSE_MIN:
            out[day.strftime("%Y-%m-%d")] = end
    return out


def _grid(days: pd.DatetimeIndex, sess: sessions.Session, early: dict[str, int]):
    """Every session minute of every trading day, plus each minute's segment open (minutes after midnight)."""
    stamps, seg_open = [], []
    for day in days:
        cut = early.get(day.strftime("%Y-%m-%d"), 24 * 60)
        for a, b in sess.segments_on(day):
            b = min(b, cut)
            if b > a:
                stamps.append(day.to_datetime64() + np.arange(a, b).astype("timedelta64[m]"))
                seg_open.append(np.full(b - a, a))
    return pd.DatetimeIndex(np.concatenate(stamps)), np.concatenate(seg_open)


def _fill(df: pd.DataFrame, grid: pd.DatetimeIndex, symbol: str) -> pd.DataFrame:
    out = df.reindex(grid)
    gap = out["close"].isna()
    out["close"] = out["close"].ffill().bfill()
    if out["close"].isna().all():
        raise DataMissing(f"{symbol}: no bars inside the market's range")
    for c in ("open", "high", "low", "vwap"):
        out[c] = out[c].where(~gap, out["close"])
    out[["volume", "trade_count"]] = out[["volume", "trade_count"]].fillna(0.0)
    return out


def _resample(f: pd.DataFrame, bar_start: np.ndarray) -> pd.DataFrame:
    g = f.groupby(bar_start, sort=True)
    pv = (f["vwap"] * f["volume"]).groupby(bar_start, sort=True).sum()
    vol = g["volume"].sum()
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": vol, "trade_count": g["trade_count"].sum()})
    out["vwap"] = (pv / vol.where(vol > 0)).fillna(out["close"])
    return out


SUB_MINUTES = {"1Day": 15, "1Hour": 5, "15Min": 1, "5Min": 1}     # intrabar sub-bar size per bot timeframe


def _sub_tables(fm: dict[str, pd.DataFrame], grid: pd.DatetimeIndex, seg_open: np.ndarray, sub_min: int,
                parent_start: np.ndarray, bar_ts: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Sub-bars (bar = parent index, k) of filled 1Min frames: `sub_min` minutes anchored at each segment open."""
    if sub_min > 1:
        mod = np.asarray(grid.hour * 60 + grid.minute)
        sstart = grid.normalize().to_numpy() + (seg_open + ((mod - seg_open) // sub_min) * sub_min).astype("timedelta64[m]")
    else:
        sstart = grid.to_numpy()
    parent = pd.Series(parent_start).groupby(sstart, sort=True).first().to_numpy()
    bar = np.searchsorted(bar_ts.to_numpy(), parent)
    k = pd.Series(bar).groupby(bar).cumcount().to_numpy()
    out = {}
    for key, f in fm.items():
        g = _resample(f, sstart)
        out[key] = pd.DataFrame({"bar": bar, "k": k, "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
                                 "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
                                 "volume": g["volume"].to_numpy(float)})
    return out


def _daily_subbars(root: Path, ds: dict, sess, names: list[str], days: pd.DatetimeIndex, bar_ts: pd.DatetimeIndex):
    """15Min sub-bars for a 1Day market from the RTH 1Min files (None when a symbol has no 1Min data)."""
    if not all(_tf_info(root, ds["symbols"][s]["source"], s, "1Min") for s in names):
        return None
    try:
        raw1 = {s: _load_local(root, ds["symbols"][s], s, "1Min", sess) for s in names}
        ref1 = raw1[names[0]]
        d1 = pd.DatetimeIndex(sorted(set(ref1.index.normalize()))).intersection(days)
        if not len(d1):
            return None
        grid, seg_open = _grid(d1, sess, _early_closes(ref1, d1, sess))
        fm = {s: _fill(raw1[s], grid, s) for s in names}
    except DataMissing:
        return None
    return _sub_tables(fm, grid, seg_open, SUB_MINUTES["1Day"], grid.normalize().to_numpy(), bar_ts), d1


def _bars_per_day(sess: sessions.Session, minutes: int) -> int:
    segs = sess.segments_on("2999-01-01")
    return 1 if minutes == 0 else int(sum(-(-(b - a) // minutes) for a, b in segs))


def _quote_frame(df: pd.DataFrame, sess) -> pd.DataFrame:
    """A stored quotes frame (ts UTC, bid, ask, ...) on market time (naive) for the engine."""
    out = df.copy()
    out["ts"] = sessions.to_local(pd.to_datetime(out["ts"], utc=True), sess).to_numpy(dtype="datetime64[ns]")
    return out


def _sessions_ending(root: Path, ds: dict, sess, ref: str, day: str, n: int) -> list[str]:
    """The n trading sessions ending on `day`: the days of the reference symbol's stored 1Min bars (so holidays are
    skipped); weekdays when those bars do not cover them."""
    end = pd.Timestamp(day).normalize()
    if n == 1:
        return [day]
    try:
        have = _load_local(root, ds["symbols"][ref], ref, "1Min", sess, since=end - pd.Timedelta(days=n * 2 + 10))
        got = sorted(set(have.index.normalize()))
        got = [d for d in got if d <= end]
        if len(got) >= n and got[-1] == end:
            return [d.strftime("%Y-%m-%d") for d in got[-n:]]
    except DataMissing:
        pass
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=end, periods=n)]


def session_windows(root: Path, days: list[str], n: int = 4) -> dict[str, list[str]]:
    """For each stocks day, the n sessions ending on it as the build sees them (holidays skipped), for the UI."""
    ds = datasets()
    p = ds["presets"][STOCKS_PRESET]
    ref = p.get("benchmark") or p["symbols"][-1]
    sess = sessions.get(p["session"])
    return {d: _sessions_ending(root, ds, sess, ref, d, n) for d in days}


def _day_inputs(root: Path, ds: dict, preset: dict, sess, syms: list[str], names: list[str], timeframe: str,
                day: str, n: int = 1):
    """N sessions (ending on `day`) of 1Min frames (market time) and quotes for an intraday market built from downloaded ticks."""
    if timeframe == "1Day":
        raise ValueError("an intraday market needs 1Hour, 15Min, 5Min or 1Min")
    forex = preset.get("class") == "forex"
    day_list = _sessions_ending(root, ds, sess, names[-1], day, n) if not forex else [day]
    if forex:
        missing = [s for s in names if fxdata.find_ticks(root, s, day) is None]
        hint = f"stm data fetch --source ctrader --symbols {','.join(missing)} --day {day}"
        when = day
    else:
        gaps = {d: [s for s in syms if d not in store.trade_days(root, "alpaca", s)] for d in day_list}
        gaps = {d: m for d, m in gaps.items() if m}
        missing = sorted({s for m in gaps.values() for s in m})
        hint = "; ".join(f"stm data fetch --fine --symbols {','.join(m)} --day {d}" for d, m in gaps.items())
        when = ", ".join(gaps)
    if missing:
        raise DataMissing(f"no tick data on {when} for {', '.join(missing)}; run: {hint}")
    day_ts = [pd.Timestamp(d).normalize() for d in day_list]
    parts, qparts, sources = {s: [] for s in names}, {s: [] for s in names}, set()
    for d, dt in zip(day_list, day_ts):
        for s in names:
            if forex:
                f = fxdata.find_ticks(root, s, d)
                sources.add(f.parent.parent.parent.name)
                tk = pd.read_parquet(f)
                tk["ts"] = pd.to_datetime(tk["ts"], utc=True)
                parts[s].append(fxdata.minute_bars(tk, sess))
                qparts[s].append(fxdata.quotes_local(tk, sess))
                continue
            info = ds["symbols"][s]
            sources.add(info["source"])
            df = _load_local(root, info, s, "1Min", sess, since=day_ts[0])
            df = df[df.index.normalize() == dt]
            if df.empty:
                raise DataMissing(f"no 1Min bars for {s} on {d}; run: {fetch_command([s])}")
            parts[s].append(df)
            if d in store.quote_days(root, info["source"], s):
                qparts[s].append(_quote_frame(store.read_quotes(root, info["source"], s, d), sess))
    raw = {s: pd.concat(p) for s, p in parts.items()}
    quotes = {s: pd.concat(q, ignore_index=True) for s, q in qparts.items() if len(q) == len(day_list)}
    return raw, quotes, sorted(sources), pd.DatetimeIndex(day_ts)


def build_market(store_, preset_name: str, timeframe: str = "1Day", day: str | None = None, days: int = 1,
                 years: float | None = None) -> Market:
    """A real market. `day` (YYYY-MM-DD) builds the `days` intraday sessions ending on it from downloaded tick days
    (stocks: trades + 1Min bars, optional quotes; forex: bid / ask ticks, bars from the mid); without it the stored
    history, cut to its last `years` when given."""
    n_sess = days
    ds = datasets()
    if preset_name not in ds["presets"]:
        raise ValueError(unknown_preset(preset_name))
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"unknown timeframe {timeframe!r}; use one of {', '.join(TIMEFRAMES)}")
    preset = ds["presets"][preset_name]
    sess = sessions.get(preset["session"])
    root = store_.market_data_dir
    bench = preset.get("benchmark")
    syms = list(preset["symbols"])
    names = syms + ([bench] if bench and bench not in syms else [])
    forex = preset.get("class") == "forex"
    quotes: dict[str, pd.DataFrame] = {}
    if forex and day is None:
        raise ValueError("forex markets are intraday: give a day (stm market new --preset real-fx-majors "
                         "--timeframe 5Min --day YYYY-MM-DD)")
    if day is not None:
        src_tf = "1Min"
        raw, quotes, day_sources, days = _day_inputs(root, ds, preset, sess, syms, names, timeframe, day, n_sess)
        missing = []
        early = {} if forex else _early_closes(raw[bench or syms[0]], days, sess)
    else:
        src_tf = "1Day" if timeframe == "1Day" else "1Min"
        # the market holds whatever is downloaded; without the benchmark or without any symbol there is nothing to build
        missing = [s for s in names if not _tf_info(root, ds["symbols"][s]["source"], s, src_tf)]
        syms = [s for s in syms if s not in missing]
        if not syms or (bench and bench in missing):
            raise DataMissing(f"no {src_tf} data for {', '.join(missing)}; run: {fetch_command(missing)}")
        names = syms + ([bench] if bench and bench not in syms else [])
        raw = {s: _load_local(root, ds["symbols"][s], s, src_tf, sess) for s in names}

        ref = raw[bench or syms[0]]
        lo = max(d.index.min().normalize() for d in raw.values())
        hi = min(d.index.max().normalize() for d in raw.values())
        days = pd.DatetimeIndex(sorted(set(ref.index.normalize())))
        days = days[(days >= lo) & (days <= hi)]
        if years:
            days = days[-max(2, round(years * sess.days_per_year)):]
        if len(days) < 2:
            raise DataMissing("the symbols of this preset share fewer than 2 trading days; "
                              f"download more data: {fetch_command(names)}")
        early = _early_closes(ref, days, sess) if src_tf == "1Min" else {}

    minutes = 0 if timeframe == "1Day" else candles.TIMEFRAMES[timeframe][0]
    if src_tf == "1Day":
        grid, bar_start = days, None
    else:
        grid, seg_open = _grid(days, sess, early)
        if minutes > 1:
            mod = np.asarray(grid.hour * 60 + grid.minute)
            start_min = seg_open + ((mod - seg_open) // minutes) * minutes
            bar_start = grid.normalize().to_numpy() + start_min.astype("timedelta64[m]")
        else:
            bar_start = None
    frames, filled = {}, {}
    for s in names:
        f = _fill(raw[s], grid, s)
        if bar_start is not None and src_tf == "1Min":
            filled[s] = f
            f = _resample(f, bar_start)
        frames[s] = f

    bars, regs, per = {}, {}, {}
    ts = frames[names[0]].index
    order = ([INDEX_SYMBOL] if bench else []) + syms
    bpd = _bars_per_day(sess, minutes)
    bpy = float(sess.days_per_year * bpd)
    for key in order:
        f = frames[bench if key == INDEX_SYMBOL else key]
        df = pd.DataFrame({"timestamp": ts.to_numpy(), **{c: f[c].to_numpy(float) for c in _COLS}})
        bars[key] = df
        lab = np.full(len(df), "range", dtype=object) if forex else mlabels.label_bars(df)    # forex: no regime labels
        regs[key] = pd.DataFrame({"timestamp": df["timestamp"],
                                  "regime": pd.Categorical(lab, categories=list(mlabels.TRUE_REGIMES)),
                                  "state": pd.Categorical(lab, categories=["bull", "bear", "range", "crash"])})
        daily = mlabels.daily_closes(df["timestamp"], df["close"])[1] if bpd > 1 and day is None else df["close"].to_numpy()
        per[key] = {"first_close": float(df["close"].iloc[0]), "last_close": float(df["close"].iloc[-1]),
                    "realism": stylized.realism_checks(daily, bpy if day else float(sess.days_per_year)),
                    "regimes": mlabels.summary(df["timestamp"], lab)}
        if key == INDEX_SYMBOL:
            per[key]["role"] = "market factor"
        else:
            per[key]["vendor_symbol"] = ds["symbols"][key]["vendor"]

    subs, sub_info = {}, None
    if timeframe == "1Day":
        got = _daily_subbars(root, ds, sess, names, days, ts)
        if got:
            by_name, covered = got
            subs = {key: by_name[bench if key == INDEX_SYMBOL else key] for key in order}
            sub_info = {"substep": "15Min", "source": "1Min", "bars_with_subbars": len(covered)}
    elif filled:
        by_name = _sub_tables(filled, grid, seg_open, SUB_MINUTES[timeframe], bar_start if bar_start is not None else grid.to_numpy(), ts)
        subs = {key: by_name[bench if key == INDEX_SYMBOL else key] for key in order}
        sub_info = {"substep": f"{SUB_MINUTES[timeframe]}Min", "source": "1Min"}

    first, last = ts[0], ts[-1]
    used = {s: {src_tf: (_tf_info(root, ds["symbols"][s]["source"], s, src_tf) or {}).get("fetched_at")}
            for s in names}
    digest = hashlib.sha1(json.dumps([used, early, day], sort_keys=True).encode()).hexdigest()[:6]
    mid = f"{preset_name}-{timeframe}-{first:%Y%m%d}-{last:%Y%m%d}-{digest}"
    close_min = sess.close_min("2999-01-01")
    by_day = dict(early)
    if sess.changes:                               # older days with another regular close (Tokyo before 2024-11-05)
        by_day.update({d.strftime("%Y-%m-%d"): sess.close_min(d) for d in days if sess.close_min(d) != close_min
                       and d.strftime("%Y-%m-%d") not in early})
    spec = MarketSpec(preset=preset_name, symbols=len(syms), years=round(len(days) / sess.days_per_year, 4 if day else 2), seed=0,
                      timeframe=timeframe, start=first.strftime("%Y-%m-%d"), options={"real": True})
    sources = day_sources if day is not None else sorted({ds["symbols"][s]["source"] for s in names})
    meta = {
        "id": mid, "kind": "real", "format_version": 4, "labels_version": mlabels.VERSION,
        "generator": f"stm {__version__} / real data",
        "created": datetime.now().replace(microsecond=0).isoformat(),
        "spec": {**spec.__dict__, "script": [], "shocks": []},
        "real": {"preset": preset_name, "sources": sources, "missing": missing, "description": preset.get("description", ""),
                 "price_side": None, "fallback_ranges": {}},
        "timeframe": timeframe, "bars_per_day": bpd, "bars_per_year": bpy, "days_per_year": sess.days_per_year,
        "n_bars": len(ts), "n_days": len(days),
        "first_timestamp": first.isoformat(), "last_timestamp": last.isoformat(),
        "session": {"id": sess.id, "tz": sess.tz, "shift_hours": sess.shift_hours, "close_min": close_min,
                    "close_by_day": by_day, "days_per_year": sess.days_per_year},
        "symbols": order, "regimes": per[order[0]]["regimes"], "per_symbol": per,
    }
    if sub_info:
        meta["subbars"] = sub_info
    meta["asset"] = "forex" if forex else "stocks"
    meta["mode"] = "intraday" if day else "daily"
    if day:
        meta["intraday"] = {"day": day, "quotes": sorted(quotes), "source": sources[0] if sources else None}
    qmap = {(INDEX_SYMBOL if s == bench else s): q for s, q in quotes.items()}
    return Market(id=mid, spec=spec, bars=bars, regimes=regs, meta=meta, subbars=subs, quotes=qmap)


# -- download driver (CLI) ------------------------------------------------------------------------

def unknown_preset(name: str) -> str:
    old = " (forex is no longer supported)" if name.startswith("real-") else ""       # old forex ids; the new pairs are presets now
    return f"unknown real-data preset {name!r}{old}; use one of {', '.join(datasets()['presets'])}"


def is_real(preset: str) -> bool:
    return preset in datasets()["presets"]


def fetch(root: Path, symbols: list[str], timeframes: list[str], years: float = 3.0, since: str | None = None,
          until: str | None = None, update: bool = False, log=print) -> list[str]:
    """Download (or update) symbols into market_data/. Returns the symbols that failed; a missing or rejected
    Alpaca key stops the run with an AlpacaFatal error before anything is downloaded."""
    from stm.marketdata import alpaca

    ds = datasets()
    unknown = [s for s in symbols if s not in ds["symbols"]]
    if unknown:
        raise ValueError(f"unknown symbol(s) {', '.join(unknown)}; they are listed in defaults/datasets.yaml")
    pairs = [x for x in symbols if ds["symbols"][x]["source"] != "alpaca"]
    if pairs:
        raise ValueError(f"{', '.join(pairs)}: forex pairs have bid / ask ticks only; use "
                         f"stm data fetch --source ctrader --symbols {','.join(pairs)} --day YYYY-MM-DD")
    bad = [t for t in timeframes if t not in ("1Day", "1Min")]
    if bad:
        raise ValueError(f"timeframes to download: 1Day, 1Min (got {', '.join(bad)})")
    now = pd.Timestamp.now(tz="UTC")
    start = pd.Timestamp(since, tz="UTC") if since else (now - pd.Timedelta(days=round(365.25 * years))).normalize()
    stop = pd.Timestamp(until, tz="UTC") if until else None
    client = alpaca.Client(*alpaca.get_keys(), log=log) if any(ds["symbols"][s]["source"] == "alpaca" for s in symbols) else None
    failed = []
    for s in symbols:
        info = ds["symbols"][s]
        first = None
        if update:
            tf = store.read_meta(root, info["source"], s).get("timeframes", {})
            first = pd.Timestamp((tf.get("1Min") or tf.get("1Day") or {}).get("first", start))
            first = first.tz_localize("UTC") if first.tzinfo is None else first
        try:
            have = list(store.read_meta(root, "alpaca", s).get("timeframes", {})) if update else timeframes
            alpaca.fetch_symbol(root, client, s, info["vendor"], info["session"], have or timeframes,
                                first if update else start, stop + pd.Timedelta(days=1) if stop is not None else None,
                                update, log)
        except alpaca.AlpacaFatal:
            raise
        except alpaca.AlpacaError as exc:
            log(f"{s}: failed: {exc}")
            failed.append(s)
    return failed


# -- trade (tick) data ----------------------------------------------------------------------------

def fine_symbols(symbols: list[str]) -> list[tuple[str, str]]:
    """(symbol, vendor symbol) pairs; tick data exists for Alpaca (US) symbols only."""
    ds = datasets()
    bad = [s for s in symbols if s not in ds["symbols"] or ds["symbols"][s]["source"] != "alpaca"]
    if bad:
        raise ValueError(f"tick data needs Alpaca symbols (US stocks / ETFs); not: {', '.join(bad)}")
    return [(s, ds["symbols"][s]["vendor"]) for s in symbols]


def last_days(root: Path, symbol: str, n: int) -> list[str]:
    """The last n trading days of a symbol (from its stored 1Min bars; weekdays when there are none)."""
    df = store.read_bars(root, "alpaca", symbol, "1Min", since=pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=45))
    if len(df):
        d = df["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d").unique()
        return sorted(d)[-n:]
    return [x.strftime("%Y-%m-%d") for x in pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=n)]


def fetch_fine(root: Path, symbols: list[str], days: int = 3, since: str | None = None, until: str | None = None,
               day_list: list[str] | None = None, log=print, progress=None, should_stop=lambda: False,
               quotes: bool = False) -> dict:
    """Download RTH trades (and, opt-in, last-quote-per-second quotes) per symbol-day (files that exist are skipped,
    so Cancel / Retry resume). progress(symbol, day, i, n) is called before each symbol-day."""
    from stm.marketdata import alpaca

    pairs = fine_symbols(symbols)
    plan = []
    for s, vendor in pairs:
        if day_list:
            ds_ = list(day_list)
        elif since:
            ds_ = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(since, until or pd.Timestamp.now().normalize())]
        else:
            ds_ = last_days(root, s, days)
        plan += [(s, vendor, d) for d in ds_]
    client = alpaca.Client(*alpaca.get_keys(), log=log)
    out = {"done": 0, "skipped": 0, "incomplete": 0, "failed": [], "stopped": False, "total": len(plan),
           "quotes": {"done": 0, "skipped": 0, "incomplete": 0}}
    for i, (s, vendor, d) in enumerate(plan):
        if should_stop():
            out["stopped"] = True
            break
        if progress:
            progress(s, d, i, len(plan))
        try:
            r = alpaca.fetch_trades_day(root, client, s, vendor, d, should_stop)
        except alpaca.AlpacaFatal:
            raise
        except alpaca.AlpacaError as exc:
            log(f"{s} {d}: failed: {exc}")
            out["failed"].append(f"{s} {d}")
            continue
        if r == "stopped":
            out["stopped"] = True
            break
        out[r] += 1
        if quotes and r in ("done", "skipped"):
            try:
                rq = alpaca.fetch_quotes_day(root, client, s, vendor, d, should_stop)
            except alpaca.AlpacaFatal:
                raise
            except alpaca.AlpacaError as exc:
                log(f"{s} {d}: quotes failed: {exc}")
                out["failed"].append(f"{s} {d} quotes")
                continue
            if rq == "stopped":
                out["stopped"] = True
                break
            out["quotes"][rq] += 1
    return out
