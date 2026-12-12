"""Market screen: generate, list, inspect, chart, export."""

from __future__ import annotations

import re
import threading

import pandas as pd

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field

from stm.api.deps import clean, guard, job_ref, state
from stm.api.state import AppState

router = APIRouter(prefix="/api", tags=["markets"])
_FETCH_LOCK = threading.Lock()


class MarketIn(BaseModel):
    model_config = ConfigDict(extra="allow")         # unknown fields (the removed `mix` / `intraday` / `timeframe`) answer 400, see generate()
    preset: str = "realistic"
    symbols: int = 10
    years: float = 10
    seed: int = 42
    start: str = "2015-01-02"
    options: dict = Field(default_factory=dict)
    shocks: list[dict] = Field(default_factory=list)
    script: list[dict] = Field(default_factory=list)
    day: str | None = None           # real intraweek / forex: the (last) downloaded session to build (YYYY-MM-DD)
    days: int | None = None          # stocks intraweek: number of sessions (1-5), 1Min bars
    hours: float | None = None       # forex: the first N hours of the session (<= 24)


class ExportIn(BaseModel):
    symbols: list[str] | None = None


class FetchIn(BaseModel):
    symbols: list[str]
    timeframes: list[str] = Field(default_factory=lambda: ["1Day", "1Min"])
    years: float = 3.0
    fine: bool = False               # trades (tick data) instead of bars
    days: int = 3                    # fine: the last N trading days (ignored when `day` is given)
    day: str | None = None           # fine / forex: one session (YYYY-MM-DD)
    quotes: bool = False             # stocks: also the NBBO quotes (last per second)
    source: str | None = None        # forex: ctrader (default) | dukascopy (opt-in, personal use)


@router.post("/data/fetch")
@guard
def fetch_data(body: FetchIn, s: AppState = Depends(state)):
    from stm.marketdata import build as mdbuild

    syms = list(body.symbols)
    if not syms:
        raise ValueError("no symbols to fetch")

    def work_fine(ctx):
        def progress(sym, day, i, n):
            ctx.progress(i / max(n, 1), f"Downloading {sym} {day} ({i + 1} of {n})")

        r = mdbuild.fetch_fine(s.store.market_data_dir, syms, body.days, log=ctx.log, progress=progress,
                               should_stop=lambda: ctx.cancelled, day_list=[body.day] if body.day else None,
                               quotes=body.quotes)
        if r["stopped"]:
            ctx.progress(None, f"Cancelled. {r['done'] + r['skipped']} of {r['total']} symbol-days kept.")
        return r

    def work(ctx):
        failed: list[str] = []
        for i, sym in enumerate(syms):
            failed += mdbuild.fetch(s.store.market_data_dir, [sym], body.timeframes, body.years, log=ctx.log)
            ctx.progress((i + 1) / len(syms))
        return {"fetched": [x for x in syms if x not in failed], "failed": failed}

    def work_fx(ctx):
        from stm.marketdata import fxdata
        from stm.marketdata.ctrader import tokens

        src = body.source or "ctrader"
        ctx.progress(0.05, f"Downloading {len(syms)} pair(s) for {body.day}")
        r = fxdata.fetch_day(s.store.market_data_dir, src, syms, body.day, creds=tokens.load() if src == "ctrader" else None,
                             demo=True, accepted=src == "dukascopy", log=ctx.log, should_stop=lambda: ctx.cancelled)
        if r["stopped"]:
            ctx.progress(None, "Cancelled. Finished pairs are kept.")
        return r

    with _FETCH_LOCK:                                              # check+submit atomic: two POSTs cannot both pass
        if any(j.kind == "fetch" and j.status in ("queued", "running") for j in s.jobs.list()):
            raise ValueError("a data fetch is already running")    # concurrent fetches share parquet/.tmp files
        from stm.generator.candles import FX_MAJORS

        if all(x in FX_MAJORS for x in syms):                      # forex: bid / ask ticks of one session
            from stm.marketdata.ctrader import tokens

            if not body.day:
                raise ValueError("forex ticks are downloaded per day: give a day (YYYY-MM-DD)")
            pd.Timestamp(body.day)
            if (body.source or "ctrader") == "ctrader":
                try:
                    tokens.require(tokens.load(), "client_id", "client_secret", "access_token", "refresh_token")
                except tokens.CredentialsMissing as exc:
                    raise ValueError(str(exc)) from None
            return job_ref(s.jobs.submit("fetch", f"Ticks {body.day} for {len(syms)} pair(s)", work_fx))
        if body.fine:
            mdbuild.fine_symbols(syms)                             # 400 now for non-Alpaca symbols
            return job_ref(s.jobs.submit("fetch", f"Tick data for {len(syms)} symbol(s)", work_fine))
        return job_ref(s.jobs.submit("fetch", f"Fetch {len(syms)} symbol(s)", work))


class StocksIn(BaseModel):
    symbols: list[str]


class TickerIn(BaseModel):
    symbol: str


def _ticker(sym: str) -> str:
    t = sym.strip().upper()
    if not re.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?", t):
        raise ValueError(f"{sym!r} is not a ticker")
    return t


@router.get("/data/stocks")
@guard
def get_stocks(s: AppState = Depends(state)):
    from stm.marketdata import build as mdbuild
    p = mdbuild.datasets()["presets"][mdbuild.STOCKS_PRESET]
    return {"symbols": p["symbols"], "benchmark": p.get("benchmark")}


@router.post("/data/stocks/check")
@guard
def check_stock(body: TickerIn, s: AppState = Depends(state)):
    from stm.marketdata import alpaca
    t = _ticker(body.symbol)
    try:
        ok = alpaca.Client(*alpaca.get_keys()).asset_tradable(t)
    except alpaca.AlpacaError as exc:           # no keys / offline / rejected: not added
        raise ValueError(str(exc)) from None
    if not ok:
        raise ValueError(f"{t} is not a tradable US stock at Alpaca")
    return {"symbol": t}


@router.put("/data/stocks")
@guard
def put_stocks(body: StocksIn, s: AppState = Depends(state)):
    from stm.marketdata import build as mdbuild
    return {"symbols": mdbuild.save_stocks([_ticker(x) for x in body.symbols])}


@router.get("/data/fine")
@guard
def fine_status(asset: str = "stocks", s: AppState = Depends(state)):
    """Downloaded tick days, newest first: day, symbol count, symbol list, whether quotes exist (stocks)."""
    from stm.marketdata import fxdata, store as mdstore

    root = s.store.market_data_dir
    if asset == "forex":
        return [{"day": d, "symbols": len(p), "symbol_list": p, "quotes": False}
                for d, p in sorted(fxdata.tick_days(root).items(), reverse=True)]
    rows = mdstore.fine_days(root)
    from stm.marketdata import build as mdbuild
    win = mdbuild.session_windows(root, [r["day"] for r in rows])      # the server's calendar: holidays are not "missing"
    return [{**r, "sessions": win[r["day"]]} for r in rows]


@router.get("/data/fine/options")
@guard
def fine_options(asset: str = "stocks", s: AppState = Depends(state)):
    """The last 10 trading days that are finished and not downloaded yet (for the Download day select)."""
    from stm.marketdata import build as mdbuild, fxdata, store as mdstore

    root = s.store.market_data_dir
    now = pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)
    if asset == "forex":
        have = fxdata.tick_days(root)
        want = len(fxdata.MAJORS)
        cand = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=12)]
        cand = [d for d in cand if fxdata.window(d)[1] <= now and len(have.get(d, ())) < want]
    else:
        p = mdbuild.datasets()["presets"][mdbuild.STOCKS_PRESET]
        days = mdbuild.last_days(root, p.get("benchmark") or p["symbols"][0], 12)
        have = {r["day"]: r["symbols"] for r in mdstore.fine_days(root)}
        cand = [d for d in days if pd.Timestamp(f"{d} 16:00", tz="America/New_York") <= now
                and have.get(d, 0) < len(p["symbols"])]
    return sorted(cand, reverse=True)[:10]


@router.get("/data/depth")
@guard
def depth_status(s: AppState = Depends(state)):
    from stm.marketdata import store as mdstore
    return mdstore.depth_status(s.store.market_data_dir)


@router.delete("/data/fine/{symbol}")
@guard
def fine_delete(symbol: str, day: str | None = None, s: AppState = Depends(state)):
    from stm.marketdata import store as mdstore
    return {"deleted": mdstore.delete_trades(s.store.market_data_dir, "alpaca", symbol, day)}


@router.delete("/data/fine")
@guard
def fine_delete_all(day: str | None = None, asset: str = "stocks", s: AppState = Depends(state)):
    from stm.marketdata import fxdata, store as mdstore

    if asset == "forex":
        return {"deleted": fxdata.delete_ticks(s.store.market_data_dir, day)}
    return {"deleted": mdstore.delete_trades(s.store.market_data_dir, "alpaca", None, day)}


@router.get("/presets")
@guard
def presets(s: AppState = Depends(state)):
    from stm.generator import scenarios
    from stm.marketdata import build as mdbuild

    out = []
    for name in scenarios.available(s.store):
        sc = scenarios.get(name, s.store)
        out.append({"name": name, "kind": "synthetic", "description": sc.description,
                    "builtin": name in scenarios.PRESETS,
                    "scripted": bool(sc.script), "randomized": sc.process.randomize > 0, "shocks": sc.process.shocks,
                    "session": sc.process.session})
    for name in mdbuild.datasets()["presets"]:             # "Real data": coverage of what is downloaded
        c = mdbuild.coverage(s.store.market_data_dir, name)
        p = mdbuild.datasets()["presets"][name]
        out.append({"name": name, "kind": "real", "description": c["description"], "builtin": True,
                    "scripted": False, "randomized": False, "shocks": False, "session": c["session"],
                    "symbols": [r["symbol"] for r in c["symbols"]], "coverage": c,
                    "class": p["class"], "benchmark": p.get("benchmark"), "group": p["group"], })
    return out


@router.get("/markets")
@guard
def list_markets(s: AppState = Depends(state)):
    from stm.generator import storage
    return storage.list_saved(s.store)


@router.post("/markets")
@guard
def generate(body: MarketIn, s: AppState = Depends(state)):
    from stm.generator import MarketSpec, generate as gen, storage, ticks as gticks
    from stm.generator.universe import ONE_SESSION_YEARS
    from stm.marketdata import build as mdbuild

    if body.model_extra:
        raise ValueError(f"unknown field(s): {', '.join(body.model_extra)}")
    real = mdbuild.is_real(body.preset)
    if body.preset.startswith("real-") and not real:
        raise ValueError(mdbuild.unknown_preset(body.preset))
    if body.days is not None and not 1 <= body.days <= 5:
        raise ValueError("days must be 1 to 5")
    if body.hours is not None and not 0 < body.hours <= 24:
        raise ValueError("hours must be more than 0 and at most 24")
    if body.day and not real:
        raise ValueError("a day applies to real markets only")
    fx = body.preset in ("fx_majors",) or (real and mdbuild.datasets()["presets"][body.preset].get("class") == "forex")
    if fx and body.hours is None:
        raise ValueError("forex markets need hours (0 to 24)")
    if body.hours is not None and not fx:
        raise ValueError("hours applies to forex markets only")
    if body.days is not None and fx:
        raise ValueError("days applies to stocks markets only")
    timeframe = "1Min" if body.days or body.hours else "1Day"      # bar size follows the length
    if real:
        if (body.days or fx) and body.day:
            pd.Timestamp(body.day)                         # 400 now for a bad date
        elif body.days or fx:
            raise ValueError("give the (last) day to build")
        title = f"Build {body.preset} · {timeframe}" + (f" · {body.day}" if body.day else "")

        def build(ctx):
            ctx.progress(0.1, f"building {body.preset} · {timeframe}")
            m = mdbuild.build_market(s.store, body.preset, timeframe, day=body.day, days=body.days or 1,
                                     years=None if body.day else body.years)
            if body.hours:
                gticks.crop_hours(m, body.hours)
            ctx.progress(0.8, "saving")
            storage.save(s.store, m)
            return {"market_id": m.id, "market": _summary(m.meta)}

        return job_ref(s.jobs.submit("generate", title, build))
    intra = timeframe == "1Min"
    spec = MarketSpec(preset=body.preset, symbols=min(body.symbols, 7) if fx else body.symbols,
                      years=(body.days or 1) * ONE_SESSION_YEARS if intra else body.years, seed=body.seed,
                      timeframe=timeframe, start=body.start, options=body.options,
                      shocks=() if intra else tuple(body.shocks), script=tuple(body.script))
    spec.validate(s.store)

    def work(ctx):
        ctx.progress(0.1, f"generating {spec.preset} · seed {spec.seed}")
        m = gen(spec, s.store)
        if intra:
            ctx.progress(0.5, "making ticks and quotes")
            m.ticks, m.quotes = gticks.generate(m)
            m.meta["mode"] = "intraday"
            if body.hours:
                gticks.crop_hours(m, body.hours)
        ctx.progress(0.8, "saving")
        storage.save(s.store, m)
        return {"market_id": m.id, "market": _summary(m.meta)}

    return job_ref(s.jobs.submit("generate", f"Generate {spec.preset} · {spec.seed}", work))


def storage_asset(meta: dict) -> str:
    from stm.generator import storage
    return storage.market_asset(meta)[0]


def _open_meta(s: AppState, market_id: str) -> dict:
    from stm.generator import storage

    meta = storage.load_meta(s.store, market_id)
    if storage.market_asset(meta)[1]:
        raise ValueError(f"market {market_id} was built by a removed feature (hybrid or old forex) and cannot be opened")
    return meta


def _summary(meta: dict) -> dict:
    spec = meta.get("spec", {})
    per = meta.get("per_symbol", {})
    return clean({
        "id": meta["id"], "spec": spec, "kind": meta.get("kind", "synthetic"),
        "label": f"{spec.get('preset')} · {spec.get('seed')}", "hours": meta.get("hours"),
        "symbols": meta["symbols"], "timeframe": meta.get("timeframe"), "n_bars": meta.get("n_bars"),
        "asset": meta.get("asset") or storage_asset(meta), "mode": meta.get("mode") or ("intraday" if meta.get("n_days") == 1 else "daily"),
        "day": (meta.get("intraday") or {}).get("day"), "n_days": meta.get("n_days"),
        "intraday": meta.get("timeframe", "1Day") != "1Day",
        "real_sources": (meta.get("real") or {}).get("sources") or [],
        "first": meta.get("first_timestamp"), "last": meta.get("last_timestamp"),
        "regimes": meta.get("regimes"), "personality": meta.get("personality") or {},
        "shocks": {k: v for k, v in (meta.get("shocks") or {}).items() if k != "market_gaps"},
        "realism": {sym: (p.get("realism") or {}).get("checks") for sym, p in per.items()},
        "per_symbol": {sym: {k: p.get(k) for k in ("sector", "beta", "corr_with_index", "first_close", "last_close",
                                                   "halts", "regime_agreement",
                                                   "corr_with_real", "regime_agreement_real")} for sym, p in per.items()},
    })


@router.get("/markets/{market_id}")
@guard
def market(market_id: str, s: AppState = Depends(state)):
    from stm.generator import storage
    return _summary(_open_meta(s, market_id))


_CHART_CACHE: dict[tuple, object] = {}


def _chart_series(s: AppState, market_id: str, symbol: str):
    """ChartSeries of one symbol, cached while its files are unchanged (zooming re-reads nothing)."""
    from stm.analytics import chartdata
    from stm.generator import labels, storage

    meta = _open_meta(s, market_id)                       # relabels markets saved with older rules (once)
    folder = s.store.market_dir(market_id)
    stamp = tuple((folder / f).stat().st_mtime_ns if (folder / f).is_file() else 0
                  for f in (f"bars_{symbol}.parquet", f"regimes_{symbol}.parquet"))
    key = (str(folder), symbol, stamp)
    hit = _CHART_CACHE.get(key)
    if hit is None:
        bars = storage.load_bars(s.store, market_id, symbol)
        reg = storage.load_regimes(s.store, market_id, symbol)
        hit = chartdata.ChartSeries(bars, reg, meta.get("timeframe") or "1Day", 0 if meta.get("asset") == "forex" else 570)
        hit.summary = labels.summary(bars["timestamp"], hit.lab)
        if len(_CHART_CACHE) >= 6:
            _CHART_CACHE.pop(next(iter(_CHART_CACHE)))
        _CHART_CACHE[key] = hit
    return hit


@router.get("/markets/{market_id}/chart")
@guard
def chart(market_id: str, symbol: str = "SYM01", start: int | None = None, end: int | None = None,
                max: int = 160, points: int | None = None, size: str | None = None, s: AppState = Depends(state)):
    """Candles of bars [start, end) (default: all) at the finest calendar candle size that fits `max` candles
    (native bars when zoomed in), with the true-regime strip and fast / slow MA of that window,
    plus the symbol's regime summary. `size` (e.g. 5Min) asks for that candle size; it steps up to the next
    one that fits when the window is too long for it."""
    cs = _chart_series(s, market_id, symbol)
    win = cs.window(start, end, points or max, size)
    return clean({"symbol": symbol, **win, "summary": cs.summary})


@router.post("/markets/{market_id}/export")
@guard
def export(market_id: str, body: ExportIn | None = None, s: AppState = Depends(state)):
    from stm.generator import storage
    paths = storage.export_csv(s.store, market_id, (body.symbols if body else None) or None)
    return {"files": [str(p) for p in paths], "folder": str(s.store.export_dir("market"))}


@router.delete("/markets/{market_id}")
@guard
def delete(market_id: str, s: AppState = Depends(state)):
    from stm.generator import storage
    storage.delete(s.store, market_id)
    return {"deleted": market_id}
