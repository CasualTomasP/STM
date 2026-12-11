"""Robustness suite: run selected tests, build the scorecard and the verdict,
save db/robustness/<rb_id>/ (summary.json + report.html), write the verdict to the run log."""

from __future__ import annotations

import json
import time
from datetime import datetime

from stm import __version__
from stm.robustness import adversarial, montecarlo, multiverse, stress, sweep, vault, walkforward
from stm.robustness.common import FAIL, PASS, WATCH, TestResult, record_trials, trials
from stm.robustness.context import SuiteInput

TESTS = {
    # key: (label, function) — the first nine are the Robustness screen's tests
    "multiverse": ("Multiverse", lambda si, o: multiverse.multiverse(si)),
    "null": ("Null test", lambda si, o: multiverse.null_test(si, n=o.get("null_markets", 10))),
    "lookahead": ("Lookahead probe", None),
    "sweep": ("Parameter sweep", lambda si, o: sweep.parameter_sweep(si, max_combos=o.get("max_combos", 60))),
    "walkforward": ("Walk-forward", lambda si, o: walkforward.walk_forward(si)),
    "montecarlo": ("Trade Monte Carlo", lambda si, o: montecarlo.trade_mc(si)),
    "costs": ("Cost sensitivity", lambda si, o: stress.cost_sensitivity(si)),
    "stats": ("Deflated Sharpe", None),
    "risk_sweep": ("Risk sweep", lambda si, o: stress.risk_sweep(si)),
    "adversarial": ("Adversarial search", lambda si, o: adversarial.search(
        si, iterations=o.get("adv_iterations", 4), population=o.get("adv_population", 12))),
    "period_split": ("Period split", lambda si, o: walkforward.period_split(si)),
    "scenarios": ("Scenario matrix", lambda si, o: stress.scenario_matrix(si)),
    "noise": ("Noise injection", lambda si, o: stress.noise_injection(si)),
}
DEFAULT = ("multiverse", "null", "lookahead", "sweep", "walkforward", "montecarlo", "costs", "stats", "risk_sweep")
CRITICAL = ("null", "lookahead")
# approximate number of backtests per test (for trial counting when a test doesn't report it)


def parse_tests(spec: str | None) -> list[str]:
    if not spec or spec == "default":
        return list(DEFAULT)
    if spec == "all":
        return list(TESTS)
    keys = [k.strip() for k in spec.split(",") if k.strip()]
    bad = [k for k in keys if k not in TESTS]
    if bad:
        raise ValueError(f"unknown test(s) {', '.join(bad)}; tests: {', '.join(TESTS)}, all, default")
    return keys


def verdict(results: list[TestResult]) -> dict:
    counts = {PASS: 0, WATCH: 0, FAIL: 0}
    for r in results:
        counts[r.status] = counts.get(r.status, 0) + 1
    fails = [r for r in results if r.status == FAIL]
    watches = [r for r in results if r.status == WATCH]
    crit = [r for r in fails if r.key in CRITICAL]
    if crit:
        v = "Rejected"
        reason = f"Fails the {crit[0].name.lower()}: {crit[0].result}"
    elif len(fails) >= 2:
        v = "Rejected"
        reason = "Fails " + ", ".join(r.name.lower() for r in fails[:3]) + "."
    elif fails or len(watches) > 2:
        v = "Promising"
        bits = []
        if fails:
            bits.append("fails " + fails[0].name.lower())
        if watches:
            bits.append("watch " + ", ".join(r.name.lower() for r in watches[:3]))
        reason = "Mostly holds up, but " + "; ".join(bits) + "."
    else:
        v = "Robust"
        reason = f"Passes {counts[PASS]} of {len(results)} tests" + (
            f"; watch {watches[0].name.lower()}." if watches else ".")
    return {"verdict": v, "reason": reason, "pass": counts[PASS], "watch": counts[WATCH], "fail": counts[FAIL]}


def run_suite(si: SuiteInput, tests: list[str], options: dict | None = None, log=None) -> dict:
    from stm.strategies import validate as val

    options = options or {}
    t0 = time.perf_counter()
    results: list[TestResult] = []
    backtests = 0
    sweep_sharpes = None
    for key in tests:
        if key == "stats":
            continue                      # last: it needs the final attempt count
        label, fn = TESTS[key]
        if log:
            log(f"running {label} ...")
        t1 = time.perf_counter()
        if key == "lookahead":
            rep = val.lookahead_probe(si.strategy, si.store, si.params or None)
            status = PASS if rep.ok else FAIL
            text = rep.lines[-1][1] if rep.lines else "no result"
            r = TestResult("lookahead", label, status, text.replace("Lookahead probe passed ", "Passed ")
                           .replace("Lookahead probe failed: ", ""), {"warmup": rep.warmup}, time.perf_counter() - t1)
            backtests += 5
        else:
            r = fn(si, options)
            backtests += _backtests(key, r, si)
            if key == "sweep" and r.details.get("rows"):
                sweep_sharpes = [x.get("sharpe") for x in r.details["rows"] if x.get("ok") and x.get("sharpe") is not None]
        results.append(r)
        if log:
            log(f"  {r.status:<5} {label}: {r.result}  ({r.seconds:.1f} s)")
    total = record_trials(si.store, si.strategy, backtests, "robustness", f"{len(tests)} tests")
    if "stats" in tests:
        if log:
            log("running Deflated Sharpe ...")
        r = montecarlo.statistical(si, n_trials=total, trial_sharpes=sweep_sharpes)
        results.insert(list(tests).index("stats") if "stats" in tests else len(results), r)
        if log:
            log(f"  {r.status:<5} Deflated Sharpe: {r.result}")
    order = {k: i for i, k in enumerate(tests)}
    results.sort(key=lambda r: order.get(r.key, 99))
    v = verdict(results)
    base = si.base_run()
    return {
        "format_version": 1,
        "meta": {"created": datetime.now().replace(microsecond=0).isoformat(sep=" "), "app": f"stm {__version__}",
                 "strategy": si.strategy, "params": si.params, "profile": si.profile.label if si.profile else "Normal@1.0",
                 "dev_market": si.dev_market, "spec": si.spec, "n_markets": si.n_markets, "tests": tests,
                 "seconds": time.perf_counter() - t0, "backtests": backtests, "attempts_total": total},
        "base": base.metrics if base.ok else {"error": base.error},
        "verdict": v,
        "results": [r.to_dict() for r in results],
    }


def _backtests(key: str, r: TestResult, si: SuiteInput) -> int:
    d = r.details or {}
    if key in ("multiverse",):
        return int(d.get("markets", si.n_markets))
    if key == "null":
        return int(d.get("n", 10))
    if key == "sweep":
        return int(d.get("variants", 0))
    if key == "walkforward":
        return int(d.get("trials", 0))
    if key == "costs":
        return len(d.get("curve", []))
    if key == "risk_sweep":
        return len(d.get("rows", []))
    if key == "adversarial":
        return int(d.get("evaluated", 0)) + int(d.get("rejected", 0))
    if key == "scenarios":
        return 2 * len(d.get("rows", []))
    if key == "noise":
        return 4
    if key == "period_split":
        return 4
    return 1


def save(store, summary: dict, html: str | None = None) -> str:
    d = store.db_dir / "robustness"
    d.mkdir(parents=True, exist_ok=True)
    n = 1 + max([int(p.name[3:]) for p in d.iterdir() if p.is_dir() and p.name.startswith("rb-") and p.name[3:].isdigit()]
                or [0])
    rb_id = f"rb-{n:04d}"
    out = d / rb_id
    out.mkdir()
    summary["meta"]["id"] = rb_id
    from stm.workspace.runs import dump_json
    dump_json(summary, out / "summary.json")
    if html is not None:
        (out / "report.html").write_text(html, encoding="utf-8")
    _write_verdict(store, summary)
    return rb_id


def _write_verdict(store, summary: dict) -> None:
    """Put the verdict on the newest run-log row of this strategy."""
    from stm.robustness.common import family_of
    from stm.workspace import runlog

    fam = family_of(summary["meta"]["strategy"])
    rows = runlog.read_rows(store.run_log_path)
    for row in reversed(rows):
        if family_of(row.get("strategy", "")) == fam:
            try:
                runlog.update_row(store.run_log_path, row["run_id"], verdict=summary["verdict"]["verdict"])
            except runlog.RunLogError:
                pass
            return


def list_saved(store) -> list[dict]:
    d = store.db_dir / "robustness"
    out = []
    if d.is_dir():
        for p in sorted(d.iterdir()):
            f = p / "summary.json"
            if f.is_file():
                s = json.loads(f.read_text(encoding="utf-8"))
                out.append({"id": p.name, "strategy": s["meta"]["strategy"], "verdict": s["verdict"]["verdict"],
                            "created": s["meta"]["created"], "pass": s["verdict"]["pass"],
                            "watch": s["verdict"]["watch"], "fail": s["verdict"]["fail"]})
    return out


__all__ = ["TESTS", "DEFAULT", "run_suite", "verdict", "save", "parse_tests", "trials", "vault"]
