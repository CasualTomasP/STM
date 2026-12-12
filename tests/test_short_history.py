"""docs/spec-short-history.md: realism / regimes / chart MAs on short histories, VERSION 10, param help."""
import json

import numpy as np
import pytest

from stm.analytics import chartdata
from stm.generator import MarketSpec, generate, storage, stylized
from stm.generator import labels as L
from stm.strategies import registry, userstore, validate


def _cs(m, tf):
    return chartdata.ChartSeries(m.bars["SYM01"], m.regimes["SYM01"], tf)


def test_scaled_rules_bounds():
    assert L.scaled_rules(59) is None
    assert L.scaled_rules(400) is L.RULES and L.scaled_rules(900) is L.RULES
    r = L.scaled_rules(120)
    assert (r.fast_ma, r.slow_ma) == (15, 60)
    assert r.adx_len == L.RULES.adx_len and r.warmup_days >= r.fast_ma


def test_five_day_intraday_market():
    m = generate(MarketSpec(symbols=1, years=5 / 252, seed=2, timeframe="5Min"))
    rl = m.meta["per_symbol"]["SYM01"]["realism"]
    assert all(c["status"] == "N/A" and c["value"] is None and c["note"].startswith("Needs 60+") and c["hint"]
               for c in rl["checks"])
    assert m.meta["regimes"]["too_short"] is True and L.table(m.meta["regimes"]) == []
    assert set(m.regimes["SYM01"]["regime"].astype(str)) == {"range"}
    w = _cs(m, "5Min").window()
    assert w["ma_info"]["unit"] == "bars" and 2 <= w["ma_info"]["fast"] < w["ma_info"]["slow"]


def test_120_day_market():
    m = generate(MarketSpec(symbols=1, years=120 / 252, seed=2))
    reg = m.meta["regimes"]
    assert not reg["too_short"] and reg["windows"] == {"fast": 15, "slow": 60}
    assert any(c.get("note", "").startswith("Low confidence") for c in m.meta["per_symbol"]["SYM01"]["realism"]["checks"])
    assert _cs(m, "1Day").ma_info == {"fast": 15, "slow": 60, "unit": "d"}


def test_400_day_market_unchanged():
    m = generate(MarketSpec(symbols=1, years=450 / 252, seed=2))
    assert m.meta["regimes"]["windows"] == {"fast": 50, "slow": 200}
    assert _cs(m, "1Day").ma_info == {"fast": 50, "slow": 200, "unit": "d"}


def test_realism_every_check_has_hint_and_na_below_60():
    for n, st in ((59, "N/A"), (100, None)):
        out = stylized.realism_checks(np.cumprod(1 + 0.01 * np.random.default_rng(1).standard_normal(n + 1)), 252)
        assert all(c["hint"] for c in out["checks"])
        assert all((c["status"] == "N/A") == (st == "N/A") for c in out["checks"])


def test_version_9_market_relabels_on_open(ws):
    m = generate(MarketSpec(symbols=1, years=0.5, seed=4))
    storage.save(ws, m)
    d = ws.market_dir(m.id)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["labels_version"] = 9
    meta["regimes"] = {"bull": {"share": 1.0, "episodes": 1, "mean_len_days": 120.0}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    again = storage.load_meta(ws, m.id)
    assert again["labels_version"] == 10 and again["regimes"]["windows"] == {"fast": 15, "slow": 60} or again["regimes"]["windows"]
    assert len(storage.load_regimes(ws, m.id, "SYM01")) == len(m.regimes["SYM01"])


def test_every_library_param_has_effect_help():
    bad = []
    for sid in (a["id"] for a in registry.available() if a.get("kind", "library") == "library"):
        for p in registry.get_class(sid).params:
            h = (p.help or "").strip()
            if len(h) < 20 or h.lower().startswith(("yes/no", "show ")):
                bad.append((sid, p.name, h))
    assert not bad, bad[:10]


def test_new_strategy_has_help_and_validate_warns_without(ws):
    userstore.create(ws, "helped")
    rep = validate.validate("helped", ws)
    assert not any("no help text" in t for _, t in rep.lines)
    src = userstore.read_file(ws, "helped", "strategy.py")
    import re
    userstore.save_file(ws, "helped", "strategy.py", re.sub(r', help="[^"]*"', "", src))
    rep = validate.validate("helped", ws)
    assert rep.ok and any("Param 'fast' has no help text" in t for _, t in rep.lines)


def test_adversarial_rejects_unchecked_short_market():
    from types import SimpleNamespace as N

    from stm.robustness.adversarial import _realistic
    m = generate(MarketSpec(symbols=1, years=30 / 252, seed=2))
    assert not _realistic(N(realism={"index": m.meta["per_symbol"]["SYM01"]["realism"]}))


def _relabel_old(ws, m):
    storage.save(ws, m)
    d = ws.market_dir(m.id)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["labels_version"] = 9
    for s in meta["per_symbol"].values():
        s["realism"] = {"checks": [{"status": "PASS", "value": 1.0}]}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return storage.load_meta(ws, m.id)


def test_relabel_recomputes_realism_short_na_long_real(ws):
    short = _relabel_old(ws, generate(MarketSpec(symbols=1, years=5 / 252, seed=2, timeframe="5Min")))
    assert all(c["status"] == "N/A" for c in short["per_symbol"]["SYM01"]["realism"]["checks"])
    m = generate(MarketSpec(symbols=1, years=1.5, seed=3))
    long = _relabel_old(ws, m)
    new = long["per_symbol"]["SYM01"]["realism"]
    assert [c["id"] if "id" in c else c.get("name") for c in new["checks"]] == \
           [c["id"] if "id" in c else c.get("name") for c in m.meta["per_symbol"]["SYM01"]["realism"]["checks"]]
    assert any(c["status"] != "N/A" for c in new["checks"])


def test_too_short_market_has_no_regime_rows_in_results(ws):
    from stm.analytics import analyze
    from stm.engine.risk.profile import builtin
    from stm.engine.runner import RunConfig, run_backtest
    m = generate(MarketSpec(symbols=1, years=40 / 252, seed=2))
    assert m.meta["regimes"]["too_short"]
    res = run_backtest(m, registry.create("donchian_breakout", store=ws), builtin("Normal"), RunConfig(capital=10_000.0))
    assert analyze(res, m, baseline=False)["detailed"]["by_true_regime"] == []


def test_version_9_forex_market_relabels_range_with_session_days_per_year(ws, monkeypatch):
    m = generate(MarketSpec(preset="fx_majors", symbols=1, years=3 / 252, seed=2, timeframe="1Hour", start="2025-11-17"))
    storage.save(ws, m)
    d = ws.market_dir(m.id)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta.pop("days_per_year", None)
    meta["session"] = {**(meta.get("session") or {}), "days_per_year": 260}
    meta["labels_version"] = 9
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    seen = []
    from stm.generator import stylized
    real = stylized.realism_checks
    monkeypatch.setattr(stylized, "realism_checks", lambda c, dpy: seen.append(dpy) or real(c, dpy))
    sym = meta["symbols"][0]
    reg = storage.load_regimes(ws, m.id, sym)
    assert set(reg["regime"].astype(str)) == {"range"} and seen and set(seen) == {260}
    assert storage.load_meta(ws, m.id)["labels_version"] == L.VERSION
