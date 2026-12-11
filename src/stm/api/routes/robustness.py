"""Robustness screen: tests, run the suite (job with progress), saved results, vault, trials."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from stm.api.deps import clean, guard, job_ref, state
from stm.api.state import AppState

router = APIRouter(prefix="/api", tags=["robustness"])


class RobustIn(BaseModel):
    strategy: str
    params: dict = Field(default_factory=dict)
    market_id: str | None = None
    preset: str = "realistic"
    symbols: int = 10
    years: float = 10
    seed: int = 42
    markets: int = 20
    tests: list[str] | None = None
    profile: str = "Normal"
    mc_limit: float = 15.0
    workers: int | None = None
    intrabar: bool = False
    decision_mode: str = "per_second"      # per_second | fast (differs only on days with tick data)
    instrument: str = "shares"             # shares | cfd (forex markets always use fx)


class VaultInit(BaseModel):
    preset: str = "realistic"
    seeds: int = 20
    symbols: int = 10
    years: float = 10


class VaultEval(BaseModel):
    strategy: str
    params: dict = Field(default_factory=dict)
    preset: str = "realistic"
    profile: str = "Normal"
    confirm: bool = False


def _suite_input(s: AppState, body, progress):
    from stm.engine.risk import store as rstore
    from stm.generator import storage
    from stm.robustness.context import SuiteInput
    from stm.strategies import registry

    registry.create(body.strategy, body.params or None, s.store)
    prof = rstore.load(s.store, body.profile)
    market_id = getattr(body, "market_id", None)
    if market_id:
        ms = storage.load_meta(s.store, market_id)["spec"]
        spec = {k: ms[k] for k in ("preset", "symbols", "years", "timeframe", "start") if k in ms}
        if body.preset:
            spec["preset"] = body.preset
        dev = {"market_id": market_id}
    else:
        spec = {"preset": body.preset, "symbols": getattr(body, "symbols", 10), "years": getattr(body, "years", 10)}
        dev = {**spec, "seed": getattr(body, "seed", 42)}
    return SuiteInput(home=s.home, store=s.store, strategy=body.strategy, params=body.params, profile=prof,
                      dev_market=dev, spec=spec, n_markets=getattr(body, "markets", 20),
                      workers=getattr(body, "workers", None),
                      config={"capital": s.cfg.starting_capital, "intrabar": getattr(body, "intrabar", False),
                              "decision_mode": getattr(body, "decision_mode", "per_second"),
                              "instrument": getattr(body, "instrument", "shares"),
                              "trades_root": str(s.store.market_data_dir) if getattr(body, "intrabar", False) else None},
                      mc_dd_limit=getattr(body, "mc_limit", 15.0), progress=progress)


@router.get("/robustness/tests")
async def tests():
    from stm.robustness import suite
    return {"tests": [{"key": k, "label": v[0], "default": k in suite.DEFAULT} for k, v in suite.TESTS.items()]}


@router.post("/robustness")
@guard
def run(body: RobustIn, s: AppState = Depends(state)):
    from stm.robustness import report, suite

    keys = suite.parse_tests(",".join(body.tests) if body.tests else "default")

    def work(ctx):
        state_ = {"done": 0}
        total = len(keys)

        def progress(label, i, n):
            ctx.progress((state_["done"] + i / max(n, 1)) / total, f"{label} {i}/{n}")

        def log(msg):
            if msg.startswith("  "):
                state_["done"] += 1
            ctx.log(msg.strip())

        si = _suite_input(s, body, progress)
        summary = suite.run_suite(si, keys, log=log)
        rb = suite.save(s.store, summary, report.render(summary))
        s.store.log_activity(f"Robustness {rb} for {body.strategy}: {summary['verdict']['verdict']}", source="user")
        return clean({"id": rb, **summary})

    return job_ref(s.jobs.submit("robustness", f"Robustness {body.strategy}", work, body.strategy))


@router.get("/robustness")
@guard
def saved(s: AppState = Depends(state)):
    from stm.robustness import suite
    return suite.list_saved(s.store)


@router.get("/robustness/{rb_id}")
@guard
def detail(rb_id: str, s: AppState = Depends(state)):
    import json

    f = s.store.db_dir / "robustness" / rb_id / "summary.json"
    if not rb_id.startswith("rb-") or not f.is_file():
        raise HTTPException(404, f"robustness run {rb_id} not found")
    return json.loads(f.read_text(encoding="utf-8"))


@router.get("/robustness/{rb_id}/report")
@guard
def rb_report(rb_id: str, s: AppState = Depends(state)):
    f = s.store.db_dir / "robustness" / rb_id / "report.html"
    if not rb_id.startswith("rb-") or not f.is_file():
        raise HTTPException(404, "no report")
    return FileResponse(f, media_type="text/html")


@router.get("/vault")
@guard
def vault_status(s: AppState = Depends(state)):
    from stm.robustness import vault
    st = vault.status(s.store)
    st.pop("log", None)
    return st


@router.post("/vault")
@guard
def vault_init(body: VaultInit, s: AppState = Depends(state)):
    from stm.robustness import vault
    st = vault.init(s.store, preset=body.preset, seeds=body.seeds, symbols=body.symbols, years=body.years)
    st.pop("log", None)
    return st


@router.post("/vault/evaluate")
@guard
def vault_eval(body: VaultEval, s: AppState = Depends(state)):
    from stm.robustness import multiverse, vault
    from stm.robustness.common import record_trials

    if not body.confirm:
        raise HTTPException(400, f"opening the vault is recorded (opened {vault.openings(s.store, body.strategy)}× so far); "
                                 "send confirm: true")

    def work(ctx):
        si = _suite_input(s, body, lambda label, i, n: ctx.progress(0.5 * i / max(n, 1) if "multi" in label
                                                                  else 0.5 + 0.5 * i / max(n, 1), f"{label} {i}/{n}"))
        dev = multiverse.multiverse(si)
        record_trials(s.store, body.strategy, dev.details.get("markets", 0), "robustness", "vault comparison")
        med = ((dev.details.get("percentiles") or {}).get("cagr_pct") or {}).get("p50")
        r = vault.evaluate(si, preset=body.preset, dev_median_cagr=med)
        s.store.log_activity(f"Vault opened for {body.strategy}: {r.status}", source="user")
        return clean({"development": dev.to_dict(), "vault": r.to_dict()})

    return job_ref(s.jobs.submit("vault", f"Vault · {body.strategy}", work, body.strategy))


@router.get("/trials/{strategy}")
@guard
def trials(strategy: str, s: AppState = Depends(state)):
    from stm.robustness.common import family_of, trials as tr
    t = tr(s.store, strategy)
    return {"family": family_of(strategy), "count": t["count"], "by_kind": t["by_kind"]}
