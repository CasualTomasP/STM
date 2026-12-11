"""Shared machinery for robustness tests: one backtest job (picklable, runs in a
worker process), a parallel map, compact result metrics and the trial counter."""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

PASS, WATCH, FAIL = "Pass", "Watch", "Fail"


@dataclass
class Job:
    """Everything a worker needs to rebuild a backtest from scratch."""
    home: str                                 # app folder (custom presets / user strategies)
    strategy: str
    params: dict = field(default_factory=dict)
    profile: dict | None = None               # RiskProfile.to_dict(); None = Normal
    market: dict = field(default_factory=dict)  # MarketSpec fields, or {"market_id": ...}
    scenario: dict | None = None              # optional Scenario.to_dict() override (adversarial search)
    config: dict = field(default_factory=dict)  # RunConfig fields
    altered: dict | None = None               # e.g. {"noise": 0.2, "delay": 1}
    keep: tuple = ()                          # extra outputs: "trades", "daily"
    tag: object = None                        # caller's key, returned unchanged


@dataclass
class JobResult:
    tag: object
    ok: bool
    error: str = ""
    metrics: dict = field(default_factory=dict)
    trade_returns: list = field(default_factory=list)   # pnl / equity at entry
    daily_returns: list = field(default_factory=list)
    realism: dict | None = None
    days_per_year: float = 252.0                        # the market's trading days per year


_MARKET_CACHE: dict = {}


def _market(job: Job, store):
    from stm.generator import MarketSpec, generate, storage
    from stm.generator.scenarios import Scenario

    if "market_id" in job.market:
        key = ("id", job.market["market_id"])
        if key not in _MARKET_CACHE:
            _MARKET_CACHE.clear()
            _MARKET_CACHE[key] = storage.load(store, job.market["market_id"])
        return _MARKET_CACHE[key]
    spec = MarketSpec(**job.market)
    key = ("spec", json.dumps(job.market, sort_keys=True, default=str), json.dumps(job.scenario, sort_keys=True,
                                                                                  default=str))
    if key not in _MARKET_CACHE:
        if len(_MARKET_CACHE) > 4:
            _MARKET_CACHE.clear()
        scen = Scenario.from_dict(job.scenario) if job.scenario else None
        _MARKET_CACHE[key] = generate(spec, store, scenario=scen)
    return _MARKET_CACHE[key]


def _alter(market, altered: dict, seed: int):
    """Noise injection: multiplicative noise on OHLC (fraction of each bar's range)."""
    from stm.generator.universe import Market

    noise = float(altered.get("noise", 0.0))
    if noise <= 0:
        return market
    rng = np.random.default_rng(seed)
    bars = {}
    for s, df in market.bars.items():
        d = df.copy()
        rngs = (d["high"] - d["low"]).to_numpy(float)
        for col in ("open", "close"):
            d[col] = np.round(d[col].to_numpy(float) + noise * rngs * rng.standard_normal(len(d)), 2)
        d["high"] = np.maximum.reduce([d["high"].to_numpy(float), d["open"].to_numpy(float), d["close"].to_numpy(float)])
        d["low"] = np.minimum.reduce([d["low"].to_numpy(float), d["open"].to_numpy(float), d["close"].to_numpy(float)])
        d["low"] = np.maximum(d["low"], 0.01)
        bars[s] = d
    return Market(id=f"{market.id}-noise{noise:g}-{seed}", spec=market.spec, bars=bars, regimes=market.regimes, meta=market.meta)


class _Delayed:
    """Wraps a strategy so every signal is executed one bar later (entry-shift test)."""

    def __init__(self, inner, bars: int = 1):
        self.inner = inner
        self.bars = bars
        for a in ("id", "version", "param_values", "family"):
            setattr(self, a, getattr(inner, a))
        self.run_label = getattr(inner, "run_label", inner.label)
        self.label = self.run_label

    def init(self, ctx):
        self.inner.init(ctx)
        ctx.state.setdefault("_delay_q", [])

    def on_bar(self, ctx):
        q = ctx.state.setdefault("_delay_q", [])
        q.append(self.inner.on_bar(ctx) or [])
        return q.pop(0) if len(q) > self.bars else []


def run_job(job: Job) -> JobResult:
    from stm import config as cfgmod
    from stm.analytics.metrics import daily_equity, equity_metrics, trade_metrics
    from stm.engine.risk.profile import RiskProfile, builtin
    from stm.engine.runner import RunConfig, run_backtest
    from stm.strategies import registry
    from stm.workspace.store import Store

    try:
        store = Store.from_config(cfgmod.load(Path(job.home)))
        mkt = _market(job, store)
        if job.altered:
            mkt = _alter(mkt, job.altered, seed=int(job.altered.get("seed", 0)))
        strat = registry.create(job.strategy, job.params or None, store)
        if job.altered and job.altered.get("delay"):
            strat = _Delayed(strat, int(job.altered["delay"]))
        prof = RiskProfile.from_dict(job.profile) if job.profile else builtin("Normal")
        cfg = RunConfig(**{k: v for k, v in job.config.items() if k in RunConfig.__dataclass_fields__})
        res = run_backtest(mkt, strat, prof, cfg)
        eqm = equity_metrics(res.equity, cfg.capital, res.bars_per_year, res.days_per_year)
        tm = trade_metrics(res.trades)
        m = {
            "return_pct": eqm["net_profit_pct"], "cagr_pct": eqm["cagr_pct"], "max_dd_pct": eqm["max_drawdown_pct"],
            "sharpe": eqm["sharpe"], "calmar": eqm["calmar"], "trades": tm.get("total_trades", 0),
            "win_rate_pct": tm.get("percent_profitable"), "expectancy_r": tm.get("expectancy_r"),
            "fees": float(res.config.get("fees_paid", 0.0)), "years": eqm["years"],
            "fees_pct": float(res.config.get("fees_paid", 0.0)) / cfg.capital * 100.0,
        }
        out = JobResult(tag=job.tag, ok=True, metrics=m, days_per_year=res.days_per_year)
        if "trades" in job.keep and len(res.trades):
            eq = res.equity.set_index("timestamp")["equity"]
            ent = eq.reindex(res.trades["entry_time"], method="ffill").to_numpy(float)
            ent = np.where(np.isfinite(ent) & (ent > 0), ent, cfg.capital)
            out.trade_returns = (res.trades["pnl"].to_numpy(float) / ent).tolist()
            out.metrics["trade_r"] = [x for x in res.trades["r"].to_numpy(float).tolist() if x == x]
        if "daily" in job.keep:
            d = daily_equity(res.equity).to_numpy(float)
            dv = np.concatenate(([cfg.capital], d))
            out.daily_returns = (dv[1:] / dv[:-1] - 1.0).tolist()
        if "realism" in job.keep:
            meta = mkt.meta.get("per_symbol", {})
            out.realism = {"index": (meta.get("INDEX") or {}).get("realism"),
                           "index_close": [float(mkt.bars["INDEX"]["close"].iloc[0]),
                                           float(mkt.bars["INDEX"]["close"].iloc[-1])] if "INDEX" in mkt.bars else None}
        return out
    except Exception as exc:  # report, keep the suite going
        return JobResult(tag=job.tag, ok=False, error=f"{type(exc).__name__}: {exc}")


def run_jobs(jobs: list[Job], workers: int | None = None, progress=None) -> list[JobResult]:
    """Run jobs, in parallel worker processes when there are enough of them."""
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    out: list[JobResult] = []
    if workers <= 1 or len(jobs) < 6:
        for i, j in enumerate(jobs):
            out.append(run_job(j))
            if progress:
                progress(i + 1, len(jobs))
        return out
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(run_job, jobs, chunksize=1)):
            out.append(r)
            if progress:
                progress(i + 1, len(jobs))
    return out


def pct(values, q) -> float | None:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.percentile(v, q)) if v else None


def max_drawdown(returns: np.ndarray) -> float:
    curve = np.cumprod(1.0 + returns, axis=-1)
    curve = np.concatenate((np.ones(curve.shape[:-1] + (1,)), curve), axis=-1)
    return (curve / np.maximum.accumulate(curve, axis=-1) - 1.0).min(axis=-1)


# -- trial counter -------------------------------------------------------------------------

def family_of(strategy: str) -> str:
    return "+".join(sorted(p.split("@", 1)[0].strip() for p in strategy.split("+") if p.strip()))


def _trials_path(store) -> Path:
    return store.db_dir / "trials.json"


def record_trials(store, strategy: str, n: int, kind: str, note: str = "") -> int:
    """Count n attempts for the strategy family; returns the new total."""
    from stm.workspace.fileio import locked, write_atomic

    path = _trials_path(store)
    with locked(path):   # app threads and the MCP process all count trials
        data = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:   # never overwrite the counts with an empty file
                raise ValueError(f"{path} is damaged ({exc}); fix or delete it") from None
        fam = family_of(strategy)
        entry = data.setdefault(fam, {"count": 0, "by_kind": {}, "events": []})
        entry["count"] += int(n)
        entry["by_kind"][kind] = entry["by_kind"].get(kind, 0) + int(n)
        entry["events"] = (entry["events"] + [{"time": datetime.now().replace(microsecond=0).isoformat(sep=" "),
                                                "kind": kind, "n": int(n), "strategy": strategy, "note": note}])[-300:]
        write_atomic(path, json.dumps(data, indent=1))
    return entry["count"]


def trials(store, strategy: str) -> dict:
    path = _trials_path(store)
    if not path.is_file():
        return {"count": 0, "by_kind": {}, "events": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"count": 0, "by_kind": {}, "events": []}
    return data.get(family_of(strategy), {"count": 0, "by_kind": {}, "events": []})


@dataclass
class TestResult:
    __test__ = False            # not a pytest test class
    key: str
    name: str
    status: str                 # Pass / Watch / Fail
    result: str                 # one line, e.g. "Break-even at 22 bps"
    details: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)
