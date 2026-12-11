"""Spec asset-modes M2: Shares | CFD cost mode (acceptance 1, 5, 11)."""

import pytest

from stm.engine.risk.profile import RiskProfile, builtin
from stm.engine.runner import RunConfig, run_backtest
from stm.strategies.signals import Long

from test_engine import free_profile, market, flat, scripted


def go(rows, plan, profile=None, **cfg):
    return run_backtest(market(rows), scripted(plan), profile or free_profile(), RunConfig(**cfg))


def test_shares_mode_is_the_default_and_unchanged():
    rows = flat(8)
    a = go(rows, {1: [Long(stop=95.0)]})
    b = go(rows, {1: [Long(stop=95.0)]}, instrument="shares")
    assert a.config["instrument"] == "shares" and a.config["financing_paid"] == 0.0
    assert a.trades.equals(b.trades) and a.equity.equals(b.equity)


def test_cfd_financing_over_friday_is_three_nights():
    # 2020-01-02 Thu, 01-03 Fri, 01-06 Mon ...; fill at Fri open, held over Fri close -> Mon = 3 calendar days
    rows = flat(8)
    r = go(rows, {0: [Long(stop=50.0)]}, instrument="cfd")
    qty = float(r.trades.iloc[0]["qty"])
    nights = 3 + 1 + 1 + 1 + 1 + 3       # closes of Fri 3, Mon, Tue, Wed, Thu, Fri 3 (bar 7 is the last)
    want = qty * 100.0 * (0.043 + 0.03) / 360.0 * nights
    assert r.config["financing_paid"] == pytest.approx(want, rel=1e-9)


def test_cfd_financing_single_friday():
    rows = flat(4)           # Thu, Fri, Mon, Tue; signal at bar 1 fills at Mon open, only Mon->Tue held
    r = go(rows, {0: [Long(stop=50.0)]}, instrument="cfd")
    qty = float(r.trades.iloc[0]["qty"])
    # fills Fri open (bar 1); closed at the end (bar 3). Held over Fri close (3 nights) and Mon close (1)
    assert r.config["financing_paid"] == pytest.approx(qty * 100.0 * 0.073 / 360.0 * 4, rel=1e-9)


def test_cfd_commission_default_zero_and_slider_override():
    rows = flat(6)
    plan = {0: [Long(stop=50.0)]}
    zero = go(rows, plan, instrument="cfd")
    paid = go(rows, plan, instrument="cfd", commission_pct=0.1)
    assert (zero.trades["fees"] == 0).all() if "fees" in zero.trades else True
    t0, t1 = zero.trades.iloc[0], paid.trades.iloc[0]
    fee_col = next(c for c in ("fees", "commission", "fee") if c in zero.trades.columns)
    assert t0[fee_col] == 0.0 and t1[fee_col] > 0.0
    assert t1[fee_col] == pytest.approx(0.001 * t1["qty"] * 100.0 * 2, rel=0.05)


def test_cfd_spread_default_2bps_applied_when_no_quotes():
    r = go(flat(6), {0: [Long(stop=50.0)]}, instrument="cfd")
    assert r.trades.iloc[0]["entry_price"] == pytest.approx(100.0 * (1 + 0.0001), rel=1e-12)


def test_cfd_margin_call_closes_everything():
    # 20 % margin, close-out below 50 % of margin used: a 10x leveraged-looking long that gaps down
    rows = flat(3) + [(100.0, 100.0, 40.0, 40.0)] * 5
    r = go(rows, {0: [Long(size_pct=400.0)]}, instrument="cfd", capital=10_000.0)
    assert (r.trades["exit_reason"] == "margin_call").all() and len(r.trades) == 1
    assert r.config["margin_calls"] == 1
    assert r.equity["equity"].min() >= 0.0


def test_cfd_entry_blocked_by_margin_rule():
    r = go(flat(6), {0: [Long(size_pct=600.0)]}, instrument="cfd", capital=10_000.0)
    blocked = r.risk_log[r.risk_log["rule"] == "margin"] if len(r.risk_log) else r.risk_log
    assert len(blocked) >= 1 and (blocked["action"] == "blocked").all()
    assert len(r.trades) == 0


def test_old_run_config_without_instrument_loads():
    old = {"capital": 5_000.0, "short_selling": False, "intrabar": False, "fees_paid": 1.0, "legacy": 1}
    rc = RunConfig(**{k: v for k, v in old.items() if k in RunConfig.__dataclass_fields__})
    assert rc.instrument == "shares" and rc.commission_pct is None and rc.capital == 5_000.0


def test_old_profile_without_cfd_fx_loads():
    p = builtin("Normal")
    d = p.to_dict()
    d.pop("cfd", None), d.pop("fx", None)
    q = RiskProfile.from_dict(d)
    assert q.cfd["margin_pct"] == 20.0 and q.cfd["commission_pct"] == 0.0 and q.fx["commission_per_lot"] == 3.0
