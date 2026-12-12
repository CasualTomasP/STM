"""Validate and lookahead probe (Strategy screen buttons, `stm strategy validate / probe`).

Validate: code loads (syntax / import), params valid against their specs,
constraints hold, a short backtest runs without errors, warmup bars derived
from the largest indicator lookback, lint for hard-coded indicator lengths.

Lookahead probe: re-run on copies of a market whose bars after t are replaced
by a different future, for several t; every decision up to t must be identical.

User code runs in a separate worker process with a timeout (run_isolated).
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

OK, WARN, ERR = "ok", "warn", "error"


@dataclass
class Report:
    ok: bool = True
    lines: list[tuple[str, str]] = field(default_factory=list)   # (ok|warn|error, text)
    warmup: int | None = None
    seconds: float = 0.0

    def add(self, status: str, text: str) -> None:
        self.lines.append((status, text))
        if status == ERR:
            self.ok = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Report":
        r = cls(ok=d.get("ok", False), warmup=d.get("warmup"), seconds=d.get("seconds", 0.0))
        r.lines = [tuple(x) for x in d.get("lines", [])]
        return r


def _probe_market(seed: int = 11, years: float = 3.0, symbols: int = 2):
    from stm.generator import MarketSpec, generate
    return generate(MarketSpec(preset="realistic", symbols=symbols, years=years, seed=seed))


def _source_lint(path) -> list[str]:
    from stm.indicators import CATALOGUE
    out = []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, OSError):
        return out
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "ctx" and n.func.attr in CATALOGUE):
            for a in n.args[:1]:
                if isinstance(a, ast.Constant) and isinstance(a.value, (int, float)) and not isinstance(a.value, bool) \
                        and a.value >= 2:
                    out.append(f"Line {n.lineno}: {n.func.attr} length is hard-coded; consider a param")
    return out


def _warmup_from_calls(calls) -> int:
    from stm.indicators import CATALOGUE
    w = 0
    for name, kw in calls:
        info = CATALOGUE.get(name)
        if info is None:
            continue
        try:
            w = max(w, info.warmup_bars(**{k: v for k, v in kw.items() if k in info.params}))
        except (TypeError, ValueError):
            continue
    return w


def _ctx_calls(engine) -> list:
    calls = []
    for ctx in engine.ctx.values():
        for key in ctx._cache:
            name, _src, args, kwargs = key
            from stm.indicators import CATALOGUE
            info = CATALOGUE.get(name)
            if info is None:
                continue
            kw = dict(zip(list(info.params), args))
            kw.update(dict(kwargs))
            calls.append((name, kw))
        dsl = ctx.state.get("dsl") if isinstance(ctx.state, dict) else None
        if dsl is not None:
            calls.extend(dsl.calls)
        for part in (ctx.state.get("_parts") or []) if isinstance(ctx.state, dict) else []:
            if isinstance(part, dict) and part.get("dsl") is not None:
                calls.extend(part["dsl"].calls)
    return calls


def validate(name: str, store=None, params: dict | None = None) -> Report:
    from stm.engine.runner import Engine, RunConfig
    from stm.strategies import registry, userstore
    from stm.strategies.params import ParamError, check_constraints, resolve

    t0 = time.perf_counter()
    rep = Report()
    base = name.split("@", 1)[0]
    try:
        cls = registry.get_class(name, store)
    except (userstore.StrategyLoadError, userstore.StrategyNotFound, ValueError) as exc:
        rep.add(ERR, str(exc))
        rep.seconds = time.perf_counter() - t0
        return rep
    # params
    try:
        for p in cls.params:
            p.coerce(p.default)
        _, values, _ = registry.values_for(name, store, params)
        resolved = resolve(cls.params, values)
        bad = check_constraints(cls.constraints, resolved)
        if bad:
            rep.add(ERR, "constraint violated: " + "; ".join(bad) + " with " +
                    ", ".join(f"{k}={v}" for k, v in resolved.items() if any(k in c for c in cls.constraints)))
        else:
            cons = f" · constraint {', '.join(cls.constraints)} ok" if cls.constraints else ""
            rep.add(OK, f"{len(cls.params)} params valid{cons}")
    except ParamError as exc:
        rep.add(ERR, f"params: {exc}")
        rep.seconds = time.perf_counter() - t0
        return rep
    for p in cls.params:
        if not p.help:
            rep.add(WARN, f"Param '{p.name}' has no help text; the UI hint will be empty.")
    # run
    strat = None
    try:
        strat = registry.create(name, params, store)
        mkt = _probe_market()
        eng = Engine(mkt, strat, config=RunConfig(capital=10_000.0))
        res = eng.run()
        rep.warmup = _warmup_from_calls(_ctx_calls(eng))
        n_sig = int((res.decisions["outcome"] != "ignored").sum()) if len(res.decisions) else 0
        rep.add(OK, f"warmup {rep.warmup} bars · test run: {len(res.trades)} trades, {n_sig} signals")
        if getattr(cls, "needs_intraday", False):
            rep.add(WARN, "needs an intraday market (1Hour or shorter); on daily bars it does nothing")
        elif len(res.trades) == 0:
            rep.add(WARN, "no trades in a 3-year test market; check the entry rules")
    except Exception as exc:  # user code
        tb = traceback.extract_tb(exc.__traceback__)
        user = [f for f in tb if "stm_user_" in f.filename or f.filename.endswith(("strategy.py",))]
        where = f"line {user[-1].lineno}: " if user else ""
        rep.add(ERR, f"runtime error in on_bar: {where}{type(exc).__name__}: {exc}")
    # lint
    if store is not None and userstore.kind(store, base) == "python":
        for w in _source_lint(userstore.code_file(store, base)):
            rep.add(WARN, w)
    else:
        from stm.strategies.dsl import DslStrategy, literal_warnings
        if issubclass(cls, DslStrategy):
            for w in literal_warnings(cls):
                rep.add(WARN, w)
    rep.seconds = time.perf_counter() - t0
    return rep


def _altered(market, t: int, other):
    """Copy of `market` whose bars after t come from `other`, rescaled to continue at the same price."""
    from stm.generator.universe import Market
    bars = {}
    for s, df in market.bars.items():
        alt = other.bars[s]
        k = float(df["close"].iloc[t]) / float(alt["close"].iloc[t])
        new = df.copy()
        for col in ("open", "high", "low", "close", "vwap"):
            new.loc[t + 1:, col] = alt[col].iloc[t + 1:].to_numpy() * k
        for col in ("volume", "trade_count", "liquidity"):
            if col in alt:
                new.loc[t + 1:, col] = alt[col].iloc[t + 1:].to_numpy()
        bars[s] = new
    return Market(id=market.id + f"-probe{t}", spec=market.spec, bars=bars, regimes=market.regimes, meta=market.meta)


def lookahead_probe(name: str, store=None, params: dict | None = None, samples: int = 4) -> Report:
    from stm.engine.runner import Engine, RunConfig
    from stm.strategies import registry

    t0 = time.perf_counter()
    rep = Report()
    try:
        mkt = _probe_market(seed=11)
        other = _probe_market(seed=12)
        base_eng = Engine(mkt, registry.create(name, params, store), config=RunConfig())
        base = base_eng.run().decisions
        rep.warmup = _warmup_from_calls(_ctx_calls(base_eng))
    except Exception as exc:
        rep.add(ERR, f"cannot run the strategy: {type(exc).__name__}: {exc}")
        return rep
    n = len(mkt.bars[mkt.symbols[1]])
    lo = min(max((rep.warmup or 0) + 20, 60), n - 60)
    ts = np.unique(np.linspace(lo, n - 40, samples).astype(int))
    timestamps = pd.DatetimeIndex(mkt.bars[mkt.symbols[1]]["timestamp"])
    cols = ["time", "symbol", "signal", "outcome", "qty", "rule"]
    for t in ts:
        cut = timestamps[t]
        res = Engine(_altered(mkt, int(t), other), registry.create(name, params, store), config=RunConfig()).run()
        a = base[base["time"] <= cut][cols].reset_index(drop=True)
        b = res.decisions[res.decisions["time"] <= cut][cols].reset_index(drop=True)
        if not a.equals(b):
            m = min(len(a), len(b))
            diff = next((i for i in range(m) if not a.iloc[i].equals(b.iloc[i])), m)
            when = (a.iloc[diff]["time"] if diff < len(a) else b.iloc[diff]["time"])
            rep.add(ERR, f"Lookahead probe failed: decisions at {str(when)[:10]} changed when bars after "
                         f"{str(cut)[:10]} were altered (the strategy reads future data)")
            rep.seconds = time.perf_counter() - t0
            return rep
    rep.add(OK, f"Lookahead probe passed (decisions unchanged when future bars altered; {len(ts)} cut points)")
    rep.seconds = time.perf_counter() - t0
    return rep


def worker_command(kind: str, name: str, home: str, params: dict | None = None) -> list[str]:
    args = ["_worker", kind, name, "--home", home]
    if params:
        args += ["--params", json.dumps(params)]
    if getattr(sys, "frozen", False):
        from stm.config import cli_executable
        return [cli_executable(), *args]
    return [sys.executable, "-m", "stm", *args]


def run_isolated(kind: str, name: str, home: str, params: dict | None = None, timeout: float = 120.0) -> Report:
    """Run validate / probe in a separate process (user code can't hang or crash the app)."""
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(worker_command(kind, name, home, params), capture_output=True, text=True,
                            timeout=timeout, encoding="utf-8", errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console flash
    except subprocess.TimeoutExpired:
        r = Report()
        r.add(ERR, f"{kind} timed out after {timeout:.0f} s (endless loop in the strategy?)")
        return r
    line = next((x for x in reversed(cp.stdout.splitlines()) if x.startswith("{")), None)
    if line is None:
        r = Report()
        err = (cp.stderr or cp.stdout).strip().splitlines()
        r.add(ERR, f"{kind} worker failed: {err[-1] if err else 'no output'}")
        r.seconds = time.perf_counter() - t0
        return r
    return Report.from_dict(json.loads(line))
