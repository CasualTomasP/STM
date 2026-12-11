"""Risk layer: one test per rule at its threshold, pipeline order, tiers, profiles."""

import pandas as pd
import pytest

from stm.engine.risk import store as rstore
from stm.engine.risk.pipeline import EntryRequest, Holding, PortfolioView, RiskEngine
from stm.engine.risk.profile import RULES, ParamError, RiskProfile, builtin, with_overrides

T0 = pd.Timestamp("2020-01-06 16:00")   # Monday


def bare(**on) -> RiskProfile:
    """Every optional rule off; sizing = fixed fractional 1 %, no costs. Turn rules on with kwargs."""
    p = builtin("Normal")
    for r in RULES:
        if not r.always_on:
            p.set(r.key, "on", False)
    p.set("risk_per_trade", "on", True)
    for key, settings in on.items():
        p.set(key, "on", True)
        for k, v in (settings or {}).items():
            p.set(key, k, v)
    return p


def req(entry=100.0, stop=95.0, target=None, sym="AAA", direction=1, t=10, time=T0, **kw):
    return EntryRequest(symbol=sym, direction=direction, is_add=False, entry=entry, stop=stop, target=target,
                        size_pct=None, tag="", signal="Long" if direction > 0 else "Short", t=t, time=time, **kw)


def pv(equity=10_000.0, holdings=None, pending=None):
    return PortfolioView(equity=equity, holdings=holdings or {}, pending=pending or [], closed_r=[])


def engine(p, equity=10_000.0):
    e = RiskEngine(p, equity)
    e.on_bar_open(T0)
    return e


# --- sizing -------------------------------------------------------------------------

def test_fixed_fractional_size():
    d = engine(bare()).evaluate(req(), pv())
    assert d.accepted and d.qty == 20          # 1 % of 10k = 100 / 5 per share
    assert d.risk == pytest.approx(100.0)


def test_fixed_notional_and_size_pct():
    p = bare()
    p.set("sizing_method", "method", "fixed_notional")
    p.set("sizing_method", "notional", 2500)
    assert engine(p).evaluate(req(), pv()).qty == 25
    r = req()
    r.size_pct = 30.0
    assert engine(bare()).evaluate(r, pv()).qty == 30


def test_volatility_target_size():
    p = bare()
    p.set("sizing_method", "method", "volatility_target")
    p.set("sizing_method", "position_vol_pct", 10.0)
    d = engine(p).evaluate(req(realized_vol=lambda n: 0.25), pv())
    assert d.qty == 40                          # 10k x 0.10 / 0.25 = 4000 notional
    d = engine(p).evaluate(req(realized_vol=lambda n: float("nan")), pv())
    assert not d.accepted and d.rule == "sizing_method"


def test_fractional_shares():
    p = bare()
    p.set("sizing_method", "fractional_shares", True)
    assert engine(p).evaluate(req(stop=97.0), pv()).qty == pytest.approx(33.333333)


def test_kelly_needs_min_trades_then_caps():
    p = bare(kelly={"fraction": 0.5, "cap_pct": 2.0, "min_trades": 5})
    p.set("sizing_method", "method", "fractional_kelly")
    e = engine(p)
    view = pv()
    assert e.evaluate(req(), view).qty == 20     # < min trades: plain risk per trade
    view.closed_r = [2.0, 2.0, 2.0, -1.0, -1.0, 2.0]   # p=4/6, b=2 -> f=0.5 -> 0.5*50 % capped at 2 %
    assert e.evaluate(req(), view).qty == 40
    view.closed_r = [-1.0] * 6
    d = e.evaluate(req(), view)
    assert not d.accepted and "Kelly" in d.reason


# --- trade filters ----------------------------------------------------------------------

def test_signal_sanity():
    e = engine(bare())
    assert e.evaluate(req(stop=101.0), pv()).rule == "signal"
    assert e.evaluate(req(target=99.0), pv()).rule == "signal"
    assert e.evaluate(req(entry=float("nan")), pv()).rule == "signal"


def test_default_stop_types():
    p = bare(default_stop={"type": "atr", "atr_mult": 2.0, "atr_n": 14})
    d = engine(p).evaluate(req(stop=None, atr=lambda n: 2.5), pv())
    assert d.stop == pytest.approx(95.0)
    p.set("default_stop", "type", "fixed_pct")
    p.set("default_stop", "pct", 4.0)
    assert engine(p).evaluate(req(stop=None), pv()).stop == pytest.approx(96.0)
    d = engine(bare()).evaluate(req(stop=None), pv())
    assert not d.accepted and d.rule == "default_stop"


@pytest.mark.parametrize("stop,ok", [(92.0, True), (91.9, False)])
def test_max_stop_distance_threshold(stop, ok):
    d = engine(bare(max_stop_distance={"pct": 8.0})).evaluate(req(stop=stop), pv())
    assert d.accepted is ok
    if not ok:
        assert d.rule == "max_stop_distance"


@pytest.mark.parametrize("target,ok", [(107.5, True), (107.4, False)])
def test_min_reward_risk_threshold(target, ok):
    d = engine(bare(min_reward_risk={"r": 1.5})).evaluate(req(target=target), pv())
    assert d.accepted is ok
    if not ok:
        assert d.rule == "min_reward_risk" and d.actions[0][0] == "blocked"


# --- caps (shrink) ---------------------------------------------------------------------

def test_max_position_shrinks():
    e = engine(bare(max_position={"pct": 10.0}))
    d = e.evaluate(req(), pv())
    assert d.qty == 10 and d.requested_qty == 20
    assert e.log[-1]["action"] == "shrunk" and e.log[-1]["rule"] == "max_position"


def test_max_per_symbol_counts_existing_holding():
    d = engine(bare(max_per_symbol={"pct": 25.0})).evaluate(
        req(), pv(holdings={"AAA": Holding(qty=20, value=2000.0, open_risk=0.0)}))
    assert d.qty == 5


def test_correlation_cap_groups_correlated_symbols():
    p = bare(max_per_symbol={"pct": 25.0}, correlation_cap={"threshold": 0.7, "lookback": 60})
    hold = {"BBB": Holding(qty=20, value=2000.0, open_risk=0.0)}
    d = engine(p).evaluate(req(correlation=lambda s, n: 0.9), pv(holdings=hold))
    assert d.qty == 5 and "correlated with BBB" in d.actions[-1][2]
    d = engine(p).evaluate(req(correlation=lambda s, n: 0.5), pv(holdings=hold))
    assert d.qty == 20


def test_leverage_cap():
    p = bare(leverage_cap={"x": 1.0})
    hold = {"BBB": Holding(qty=95, value=9500.0, open_risk=0.0)}
    assert engine(p).evaluate(req(), pv(holdings=hold)).qty == 5
    p.set("leverage_cap", "x", 2.0)
    assert engine(p).evaluate(req(), pv(holdings=hold)).qty == 20


def test_gross_and_net_exposure():
    p = bare(gross_net={"gross_pct": 100.0, "net_pct": 50.0})
    hold = {"BBB": Holding(qty=40, value=4000.0, open_risk=0.0)}
    assert engine(p).evaluate(req(), pv(holdings=hold)).qty == 10      # net room 1000
    d = engine(p).evaluate(req(direction=-1, stop=105.0), pv(holdings=hold))
    assert d.qty == 20                                                 # short reduces net


def test_max_heat_shrinks_then_blocks():
    p = bare(max_heat={"pct": 6.0})
    hold = {"BBB": Holding(qty=1, value=100.0, open_risk=550.0)}
    d = engine(p).evaluate(req(), pv(holdings=hold))
    assert d.qty == 10                                   # room 50 / 5 per share
    hold["BBB"].open_risk = 600.0
    d = engine(p).evaluate(req(), pv(holdings=hold))
    assert not d.accepted and d.rule == "max_heat"


def test_max_open_positions():
    p = bare(max_open_positions={"n": 2})
    hold = {s: Holding(qty=1, value=100.0, open_risk=0.0) for s in ("B", "C")}
    d = engine(p).evaluate(req(), pv(holdings=hold))
    assert not d.accepted and d.rule == "max_open_positions"
    assert engine(p).evaluate(req(sym="B"), pv(holdings=hold)).accepted   # adding to an open symbol is fine
    one = {"B": hold["B"]}
    assert not engine(p).evaluate(req(), pv(holdings=one, pending=[("C", 100.0, 0.0)])).accepted


# --- circuit breakers ----------------------------------------------------------------------

def test_daily_loss_limit_and_next_day_reset():
    e = engine(bare(daily_loss={"pct": 2.0}))
    e.on_bar_close(1, T0, 9_810.0)                  # -1.9 %
    assert e.evaluate(req(), pv(9_810.0)).accepted
    e.on_bar_close(2, T0, 9_800.0)                  # -2.0 % -> halt
    d = e.evaluate(req(), pv(9_800.0))
    assert not d.accepted and d.rule == "daily_loss"
    assert e.halts[-1]["rule"] == "daily_loss"
    e.on_bar_open(T0 + pd.Timedelta(days=1))
    assert e.evaluate(req(), pv(9_800.0)).accepted


def test_weekly_and_monthly_limits():
    e = engine(bare(weekly_loss={"pct": 4.0}, monthly_loss={"pct": 8.0}))
    e.on_bar_close(1, T0, 9_600.0)
    assert e.evaluate(req(), pv(9_600.0)).rule == "weekly_loss"
    e.on_bar_open(T0 + pd.Timedelta(days=7))        # next week, same month
    assert e.evaluate(req(), pv(9_600.0)).accepted
    e.on_bar_close(2, T0 + pd.Timedelta(days=7), 9_200.0)
    assert e.evaluate(req(), pv(9_200.0)).rule in ("weekly_loss", "monthly_loss")


def test_drawdown_tiers_shrink_and_kill_with_manual_reset():
    p = bare(drawdown_tiers={"tier1_dd": 5.0, "tier1_mult": 0.5, "tier2_dd": 10.0, "tier2_mult": 0.25,
                             "kill_dd": 15.0, "resume_dd": 0.0})
    e = engine(p)
    e.on_bar_close(1, T0, 9_500.0)          # 5 % dd -> tier 1
    d = e.evaluate(req(), pv(9_500.0))
    assert d.qty == 9 and ("shrunk", "drawdown_tiers") == d.actions[0][:2]   # 95/5 = 19 x 0.5 -> 9
    e.on_bar_close(2, T0, 9_000.0)          # tier 2
    assert e.evaluate(req(), pv(9_000.0)).qty == 4
    e.on_bar_close(3, T0, 8_500.0)          # kill
    assert e.killed and e.evaluate(req(), pv(8_500.0)).rule == "drawdown_tiers"
    e.on_bar_close(4, T0, 10_000.0)         # recovered, but resume_dd = 0 -> manual reset only
    assert e.killed
    e.reset_kill_switch()
    assert e.evaluate(req(), pv(10_000.0)).accepted


def test_drawdown_auto_resume():
    p = bare(drawdown_tiers={"kill_dd": 15.0, "resume_dd": 5.0})
    e = engine(p)
    e.on_bar_close(1, T0, 8_500.0)
    assert e.killed
    e.on_bar_close(2, T0, 9_400.0)          # 6 % dd: still killed
    assert e.killed
    e.on_bar_close(3, T0, 9_500.0)          # 5 % -> resume
    assert not e.killed and "resumed" in e.halts[-1]["reason"]


def test_cooldown_after_losses():
    e = engine(bare(cooldown={"losses": 2, "bars": 5}))
    e.on_trade_closed(-10, 10, T0)
    assert e.evaluate(req(t=11), pv()).accepted
    e.on_trade_closed(-10, 11, T0)
    assert e.evaluate(req(t=16), pv()).rule == "cooldown"
    assert e.evaluate(req(t=17), pv()).accepted


def test_max_trades_per_day():
    e = engine(bare(max_trades={"n": 2, "period": "day"}))
    for _ in range(2):
        assert e.evaluate(req(), pv()).accepted
        e.count_entry(T0)
    assert e.evaluate(req(), pv()).rule == "max_trades"


def test_pipeline_order_breaker_before_filters():
    e = engine(bare(daily_loss={"pct": 2.0}, max_stop_distance={"pct": 1.0}))
    e.on_bar_close(1, T0, 9_700.0)
    assert e.evaluate(req(stop=50.0), pv(9_700.0)).rule == "daily_loss"


# --- removed rule ---------------------------------------------------------------------------

def test_old_regime_multipliers_rule_is_skipped():
    p = RiskProfile.from_dict({"name": "old", "rules": {"regime_multipliers": {"on": True, "bull": 1.0}}})
    assert "regime_multipliers" not in p.rules
    p.rules["regime_multipliers"] = {"on": True}
    assert "regime_multipliers" not in p.validate().rules
    with pytest.raises(ValueError):
        RiskProfile.from_dict({"rules": {"bogus_rule": {}}})


def test_vol_targeting():
    p = bare(vol_targeting={"target_pct": 15.0, "lookback": 20})
    assert engine(p).evaluate(req(realized_vol=lambda n: 0.30), pv()).qty == 10
    assert engine(p).evaluate(req(realized_vol=lambda n: 0.075), pv()).qty == 40


def test_every_block_and_shrink_is_logged():
    e = engine(bare(max_position={"pct": 10.0}, max_stop_distance={"pct": 1.0}))
    e.evaluate(req(stop=99.5), pv())
    e.evaluate(req(stop=90.0), pv())
    assert [(r["action"], r["rule"]) for r in e.log] == [("shrunk", "max_position"), ("blocked", "max_stop_distance")]
    assert all(r["reason"] for r in e.log)


# --- profiles -----------------------------------------------------------------------------

def test_builtin_profiles_differ():
    c, n, a = (builtin(x) for x in ("Conservative", "Normal", "Aggressive"))
    assert c.get("risk_per_trade", "pct") < n.get("risk_per_trade", "pct") < a.get("risk_per_trade", "pct")
    assert a.get("leverage_cap", "x") == 2.0 and n.rules_total == 26
    with pytest.raises(ValueError):
        builtin("Reckless")


def test_profile_validation():
    p = builtin("Normal")
    with pytest.raises(ParamError):
        p.set("risk_per_trade", "pct", 50)
    with pytest.raises(ParamError):
        p.set("sizing_method", "on", False)
    with pytest.raises(ParamError):
        p.set("nope", "on", True)
    assert p.apply({"max_heat.pct": 4, "cooldown": {"on": True}}) == ["max_heat.pct 6.0 → 4.0", "cooldown.on False → True"]
    assert RiskProfile.from_dict(p.to_dict()).rules == p.rules


def test_overrides_only_record_changes():
    p, applied = with_overrides(builtin("Normal"), {"risk_per_trade": 1.0, "slippage": 10})
    assert applied == {"slippage": 10.0} and p.get("slippage", "bps") == 10.0
    with pytest.raises(ParamError):
        with_overrides(builtin("Normal"), {"bogus": 1})


def test_profile_store_versions_and_reset(ws):
    st = ws
    p, lines = rstore.set_rules(st, "Normal", {"max_heat.pct": 4})
    assert p.version == "1.1" and lines
    p, _ = rstore.set_rules(st, "Normal", {"max_heat.pct": 3})
    assert p.version == "1.2"
    assert rstore.load(st, "Normal@1.1").get("max_heat", "pct") == 4.0
    assert rstore.history(st, "Normal")[-1] == "1.2"
    dup = rstore.duplicate(st, "Normal", "my_swing")
    assert dup.name == "my_swing" and dup.get("max_heat", "pct") == 3.0
    rstore.reset(st, "Normal")
    assert rstore.load(st, "Normal").get("max_heat", "pct") == 6.0
    with pytest.raises(rstore.ProfileNotFound):
        rstore.load(st, "ghost")
