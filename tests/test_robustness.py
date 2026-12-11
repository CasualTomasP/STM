"""Robustness: verdict rules, trial counting into the Deflated Sharpe test, holdout vault,
adversarial search, and generator shocks."""

import numpy as np
import pytest

from stm.engine.risk.profile import builtin
from stm.generator import INDEX_SYMBOL, MarketSpec, generate
from stm.robustness import adversarial, montecarlo, suite, vault
from stm.robustness.common import FAIL, PASS, WATCH, TestResult, record_trials, trials
from stm.robustness.context import SuiteInput


def tr(key, status):
    return TestResult(key, key.title(), status, "x")


# --- verdict ------------------------------------------------------------------------------

def test_verdict_rules():
    assert suite.verdict([tr("multiverse", PASS), tr("costs", PASS)])["verdict"] == "Robust"
    assert suite.verdict([tr("null", FAIL), tr("costs", PASS)])["verdict"] == "Rejected"          # critical
    assert suite.verdict([tr("lookahead", FAIL)])["verdict"] == "Rejected"
    assert suite.verdict([tr("sweep", FAIL), tr("costs", FAIL)])["verdict"] == "Rejected"
    assert suite.verdict([tr("sweep", FAIL), tr("costs", PASS)])["verdict"] == "Promising"
    v = suite.verdict([tr(k, WATCH) for k in ("a", "b", "c")])
    assert v["verdict"] == "Promising" and v["watch"] == 3


def test_parse_tests():
    assert suite.parse_tests(None) == list(suite.DEFAULT)
    assert suite.parse_tests("all") == list(suite.TESTS)
    assert suite.parse_tests("null, costs") == ["null", "costs"]
    with pytest.raises(ValueError):
        suite.parse_tests("null,bogus")


# --- Deflated Sharpe ----------------------------------------------------------------------

def test_more_attempts_raise_the_bar():
    assert montecarlo.expected_max_sharpe(1, 0.01) == 0.0
    a, b = montecarlo.expected_max_sharpe(10, 0.01), montecarlo.expected_max_sharpe(1000, 0.01)
    assert 0 < a < b


def test_psr_basics():
    rng = np.random.default_rng(0)
    good = rng.normal(0.002, 0.01, 2000)
    noise = rng.normal(0.0, 0.01, 2000)
    assert montecarlo.psr(good) > 0.99
    assert 0.05 < montecarlo.psr(noise) < 0.95


def test_trials_counted_per_family(ws):
    assert trials(ws, "ema_cross_rsi")["count"] == 0
    record_trials(ws, "ema_cross_rsi", 10, "sweep")
    total = record_trials(ws, "ema_cross_rsi@aggressive", 5, "backtest")
    assert total == 15 and trials(ws, "ema_cross_rsi@1.2")["by_kind"] == {"sweep": 10, "backtest": 5}
    assert trials(ws, "ma_cross")["count"] == 0


# --- suite on small markets -----------------------------------------------------------------

def si_for(ws, strategy="ma_cross", **kw):
    return SuiteInput(home=str(ws.db_dir.parent), store=ws, strategy=strategy, params={}, profile=builtin("Normal"),
                      dev_market={"preset": "realistic", "symbols": 2, "years": 3, "seed": 7},
                      spec={"preset": "realistic", "symbols": 2, "years": 3}, n_markets=3, workers=1, **kw)


def test_suite_records_trials_and_feeds_dsr(ws):
    out = suite.run_suite(si_for(ws), ["multiverse", "null", "costs", "stats"])
    keys = [r["key"] for r in out["results"]] if "results" in out else [r["key"] for r in out["scorecard"]]
    assert keys == ["multiverse", "null", "costs", "stats"]
    assert out["verdict"]["verdict"] in ("Rejected", "Promising", "Robust")
    n = trials(ws, "ma_cross")["count"]
    assert n > 0
    stats = next(r for r in (out.get("results") or out["scorecard"]) if r["key"] == "stats")
    assert f"after {n} attempts" in stats["result"]


# --- holdout vault ----------------------------------------------------------------------------

def test_vault_locks_seeds_logs_openings_and_downgrades(ws):
    st = vault.init(ws, preset="realistic", seeds=3, symbols=2, years=3)
    assert st["vaults"]["realistic"]["seeds"] == 3
    with pytest.raises(ValueError):
        vault.init(ws, preset="realistic", seeds=3)          # can't replace locked seeds
    locked = vault.locked_seeds(ws)
    assert len(locked) == 3
    si = si_for(ws)
    first = vault.evaluate(si, preset="realistic")
    second = vault.evaluate(si, preset="realistic")
    assert vault.openings(ws, "ma_cross") == 2
    assert second.details["openings"] == 2 and "downgraded" in second.result
    order = [PASS, WATCH, FAIL]
    assert order.index(second.status) >= order.index(first.status)
    assert trials(ws, "ma_cross")["by_kind"].get("vault") == 2
    assert len(vault.status(ws)["log"]) == 2


def test_dev_markets_never_use_vault_seeds(ws):
    from stm.robustness import multiverse

    si = si_for(ws)
    before = multiverse._seeds(si, 30)
    data = vault._read(ws)
    data["vaults"] = {"realistic": {"created": "x", "seeds": before[:5], "symbols": 2, "years": 3, "timeframe": "1Day"}}
    vault._write(ws, data)
    after = multiverse._seeds(si, 30)
    assert len(after) == 30 and not set(after) & set(before[:5])


# --- adversarial search -------------------------------------------------------------------------

def test_adversarial_search_finds_worse_than_average(ws):
    r = adversarial.search(si_for(ws), iterations=2, population=6)
    assert r.key == "adversarial" and r.status in (PASS, WATCH, FAIL)
    worst = r.details.get("worst") or []
    assert worst, r.details
    assert worst[0]["cagr_pct"] <= np.median([w["cagr_pct"] for w in worst]) + 1e-9


# --- shocks --------------------------------------------------------------------------------------

def test_injected_gap_and_halt():
    spec = MarketSpec(symbols=3, years=2, seed=5, shocks=[{"type": "gap", "day": 200, "size": -0.2},
                              {"type": "halt", "day": 300, "days": 2, "symbols": "SYM02"}])
    m = generate(spec)
    idx = m.bars[INDEX_SYMBOL]
    gap = np.log(idx["open"].iloc[200] / idx["close"].iloc[199])
    assert gap < -0.12
    s2 = m.bars["SYM02"]
    assert (s2["liquidity"].iloc[300:302] == 0).all() and (s2["volume"].iloc[300:302] == 0).all()
    assert (m.bars["SYM01"]["liquidity"].iloc[300:302] > 0).all()


def test_liquidity_crunch_and_correlation_spike():
    base = generate(MarketSpec(symbols=4, years=2, seed=8))
    m = generate(MarketSpec(symbols=4, years=2, seed=8, shocks=[
        {"type": "liquidity", "day": 100, "days": 20, "level": 0.2},
        {"type": "corr", "day": 300, "days": 60, "level": 0.95}]))
    assert m.bars["SYM01"]["liquidity"].iloc[100:120].max() <= 0.2 + 1e-9
    assert m.bars["SYM01"]["volume"].iloc[100:120].mean() < base.bars["SYM01"]["volume"].iloc[100:120].mean()

    def avg_corr(mk, lo, hi):
        r = np.array([np.diff(np.log(mk.bars[s]["close"].to_numpy()[lo:hi])) for s in ("SYM01", "SYM02", "SYM03", "SYM04")])
        c = np.corrcoef(r)
        return c[np.triu_indices(4, 1)].mean()

    assert avg_corr(m, 300, 360) > avg_corr(base, 300, 360) + 0.15
    assert avg_corr(m, 300, 360) > 0.55            # earnings / news gaps stay idiosyncratic
    pure = generate(MarketSpec(symbols=4, years=2, seed=8, options={"earnings": False, "shocks": False},
                               shocks=[{"type": "corr", "day": 300, "days": 60, "level": 0.95}]))
    assert avg_corr(pure, 300, 360) > 0.8          # ~ level^2 for the diffusion part


@pytest.mark.parametrize("ev", [
    {"type": "meteor", "day": 1}, {"type": "gap", "day": 1}, {"type": "gap", "day": 99999, "size": -0.1},
    {"type": "liquidity", "day": 1, "level": 0}, {"type": "corr", "day": 1, "level": 1.0},
    {"type": "halt", "day": 1, "symbols": "NOPE"}, {"type": "gap", "day": 1, "size": -0.1, "extra": 1},
])
def test_bad_shocks_rejected(ev):
    with pytest.raises(ValueError):
        generate(MarketSpec(symbols=2, years=1, seed=1, shocks=[ev]))


def test_damaged_trials_and_vault_files_are_never_overwritten(ws):
    t = ws.db_dir / "trials.json"
    t.write_text('{"ema_cross": {"count": 4', encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        record_trials(ws, "ema_cross_rsi", 1, "run")
    assert t.read_text(encoding="utf-8") == '{"ema_cross": {"count": 4'
    v = ws.db_dir / "vault" / "vault.json"
    v.parent.mkdir(parents=True, exist_ok=True)
    v.write_text('{"vaults": {', encoding="utf-8")
    with pytest.raises(ValueError, match="damaged"):
        vault.locked_seeds(ws)


def test_noisy_copies_get_distinct_ids():
    from stm.robustness.common import _alter

    m = generate(MarketSpec(symbols=1, years=1, seed=3))
    assert _alter(m, {"noise": 0.2}, seed=1).id != _alter(m, {"noise": 0.2}, seed=2).id


def test_vault_crashed_runs_cap_the_verdict(ws, monkeypatch):
    from stm.robustness.common import JobResult

    vault.init(ws, seeds=5, symbols=2, years=3)
    si = si_for(ws)
    good = {"cagr_pct": 12.0, "return_pct": 40.0, "max_dd_pct": -10.0, "sharpe": 1.0}
    monkeypatch.setattr(si, "run", lambda jobs, label="": [JobResult(i, True, metrics=good) for i in range(3)]
                        + [JobResult(i, False, error="boom") for i in (3, 4)])
    r = vault.evaluate(si)
    assert r.status == WATCH and "2 of 5 runs failed" in r.result
    monkeypatch.setattr(si, "run", lambda jobs, label="": [JobResult(i, False, error="boom") for i in range(5)])
    assert vault.evaluate(si).status == FAIL
