"""Engine on hand-built markets: fill timing, exits, costs, halts, risk wiring; end-to-end checks."""

import numpy as np
import pandas as pd
import pytest

from stm.engine.risk.profile import RULES, builtin
from stm.engine.runner import RunConfig, run_backtest
from stm.generator import MarketSpec, generate
from stm.generator.universe import Market
from stm.strategies import registry
from stm.strategies.base import Strategy
from stm.strategies.signals import Close, Long, Short, UpdateStop


def bars(rows, liquidity=None):
    """rows: list of (open, high, low, close)."""
    ts = pd.bdate_range("2020-01-02", periods=len(rows)) + pd.Timedelta(hours=16)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.insert(0, "timestamp", ts)
    df["volume"] = 1_000_000
    df["trade_count"] = 1000
    df["vwap"] = df["close"]
    if liquidity is not None:
        df["liquidity"] = liquidity
        df.loc[df["liquidity"] == 0, "volume"] = 0
    return df


def market(rows, **kw):
    return Market(id="hand-made", spec=MarketSpec(), bars={"AAA": bars(rows, **kw)}, regimes={})


def flat(n=10, px=100.0):
    return [(px, px + 1, px - 1, px)] * n


class Script(Strategy):
    id = "script"
    version = "1.0"
    plan: dict = {}

    def on_bar(self, ctx):
        return list(type(self).plan.get(ctx.t, []))


def scripted(plan):
    return type("S", (Script,), {"plan": plan})()


def free_profile(**settings):
    """No costs and no optional caps: exact fill prices."""
    p = builtin("Normal")
    for r in RULES:
        if not r.always_on:
            p.set(r.key, "on", False)
    p.set("risk_per_trade", "on", True)
    for k, v in settings.items():
        rule, name = k.split("__")
        p.set(rule, name, v)
    return p


CFG = RunConfig()


def run(rows, plan, profile=None, **cfg):
    c = RunConfig(**cfg)
    return run_backtest(market(rows), scripted(plan), profile or free_profile(), c)


# --- fill timing --------------------------------------------------------------------

def test_signal_fills_at_next_bar_open():
    rows = flat(6)
    rows[3] = (101.0, 102.0, 100.0, 101.5)
    r = run(rows, {2: [Long(stop=95.0)], 4: [Close()]})
    tr = r.trades.iloc[0]
    assert tr["entry_price"] == 101.0 and tr["entry_time"] == pd.Timestamp("2020-01-07 16:00")
    assert tr["exit_price"] == 100.0 and tr["exit_reason"] == "exit_signal"
    assert tr["qty"] == 20          # sized at the signal bar: 1 % of 10k / (close 100 - stop 95)


def test_process_orders_on_close_fills_at_signal_close():
    rows = flat(6)
    rows[2] = (100.0, 101.0, 99.0, 100.5)
    r = run(rows, {2: [Long(stop=95.0)]}, process_orders_on_close=True)
    assert r.trades.iloc[0]["entry_price"] == 100.5
    assert any("process_orders_on_close" in n for n in r.notes)


def test_open_position_closed_at_end_of_data():
    r = run(flat(5), {1: [Long(stop=95.0)]})
    assert r.trades.iloc[0]["exit_reason"] == "end_of_data"


# --- protective exits in the engine -----------------------------------------------------

def test_stop_before_target_on_same_bar():
    rows = flat(6)
    rows[3] = (100.0, 112.0, 94.0, 100.0)
    r = run(rows, {1: [Long(stop=95.0, target=110.0)]})
    tr = r.trades.iloc[0]
    assert tr["exit_reason"] == "stop" and tr["exit_price"] == 95.0 and tr["r"] == pytest.approx(-1.0)


def test_gap_through_stop_fills_at_open_and_costs_more_than_1r():
    rows = flat(6)
    rows[3] = (90.0, 91.0, 89.0, 90.0)
    r = run(rows, {1: [Long(stop=95.0)]}, profile=free_profile(gap_fills__on=True))
    tr = r.trades.iloc[0]
    assert tr["exit_price"] == 90.0 and tr["r"] == pytest.approx(-2.0)
    r = run(rows, {1: [Long(stop=95.0)]})          # gap fills off: optimistic fill at the stop
    assert r.trades.iloc[0]["exit_price"] == 95.0


def test_target_and_update_stop():
    rows = [(100.0 + i, 101.0 + i, 99.0 + i, 100.0 + i) for i in range(8)]
    r = run(rows, {1: [Long(stop=95.0, target=104.5)]})
    assert r.trades.iloc[0]["exit_reason"] == "target" and r.trades.iloc[0]["exit_price"] == 104.5
    rows2 = list(rows) + [(105.0, 105.5, 101.0, 102.0)]
    r = run(rows2, {1: [Long(stop=90.0)], 6: [UpdateStop(stop=103.0)], 7: [UpdateStop(stop=92.0)]})
    tr = r.trades.iloc[0]
    assert tr["exit_price"] == 103.0     # the looser UpdateStop on bar 7 was ignored


def test_limit_entry_valid_for_n_bars():
    rows = flat(8)
    rows[4] = (100.0, 101.0, 97.0, 99.0)
    r = run(rows, {1: [Long(limit=98.0, stop=95.0, valid_bars=3)]})
    assert r.trades.iloc[0]["entry_price"] == 98.0
    r = run(rows, {1: [Long(limit=98.0, stop=95.0, valid_bars=1)]})
    assert r.trades.empty


# --- costs -------------------------------------------------------------------------------

def test_costs_applied_on_both_fills():
    rows = flat(6)
    p = free_profile(commission__on=True, commission__pct=0.1, slippage__on=True, slippage__bps=10)
    r = run(rows, {1: [Long(stop=95.0)], 3: [Close()]}, profile=p)
    tr = r.trades.iloc[0]
    buy, sell = 100.0 * 1.001, 100.0 * 0.999
    assert tr["entry_price"] == pytest.approx(buy) and tr["exit_price"] == pytest.approx(sell)
    qty = tr["qty"]
    fees = qty * buy * 0.001 + qty * sell * 0.001
    assert tr["fees"] == pytest.approx(fees)
    assert tr["pnl"] == pytest.approx(qty * (sell - buy) - fees)
    assert r.equity["equity"].iloc[-1] == pytest.approx(10_000 + tr["pnl"])


# --- halts and liquidity --------------------------------------------------------------------

def test_no_fills_on_halted_bars():
    rows = flat(8)
    liq = [1.0] * 8
    liq[2] = liq[3] = 0.0
    m = market(rows, liquidity=liq)
    r = run_backtest(m, scripted({1: [Long(stop=95.0, valid_bars=5)]}), free_profile(), CFG)
    assert r.trades.iloc[0]["entry_time"] == pd.Timestamp("2020-01-08 16:00")    # bar 4, first open bar


def test_stop_during_halt_fills_at_reopen():
    rows = flat(8)
    rows[4] = (90.0, 91.0, 89.0, 90.0)
    liq = [1.0] * 8
    liq[3] = 0.0
    m = market(rows, liquidity=liq)
    r = run_backtest(m, scripted({1: [Long(stop=95.0)]}), free_profile(gap_fills__on=True), CFG)
    assert r.trades.iloc[0]["exit_price"] == 90.0


# --- risk wiring --------------------------------------------------------------------------

def test_blocked_signal_logged_and_no_trade():
    p = free_profile(max_stop_distance__on=True, max_stop_distance__pct=1.0)
    r = run(flat(6), {1: [Long(stop=90.0)]}, profile=p)
    assert r.trades.empty and r.summary()["blocked"] == 1
    assert r.risk_log.iloc[0]["rule"] == "max_stop_distance"


def test_short_selling_off_records_shadow_trade():
    rows = [(100.0 - i, 101.0 - i, 99.0 - i, 100.0 - i) for i in range(6)]
    r = run(rows, {1: [Short(stop=105.0)]}, short_selling=False)
    assert r.trades.empty and len(r.shadow_trades) == 1 and r.shadow_trades.iloc[0]["pnl"] > 0
    r = run(rows, {1: [Short(stop=105.0)]})
    assert len(r.trades) == 1 and r.trades.iloc[0]["side"] == "short"


def test_invalid_config():
    with pytest.raises(ValueError):
        run(flat(5), {}, symbols=["ZZZ"])
    with pytest.raises(ValueError):
        run(flat(5), {}, start_bar=4, end_bar=2)


# --- end to end ----------------------------------------------------------------------------

def test_null_market_ma_cross_loses_about_costs():
    """Zero-drift random walk: without costs the mean return is 0 within noise (no lookahead
    bias); with costs it is lower by about the costs."""
    no_cost = builtin("Normal")
    for r in ("commission", "spread", "slippage"):
        no_cost.set(r, "on", False)
    with_c, without = [], []
    for seed in range(24):
        m = generate(MarketSpec(preset="random_walk", symbols=4, years=5, seed=500 + seed))
        with_c.append(run_backtest(m, registry.create("ma_cross"), builtin("Normal")).summary()["return_pct"])
        without.append(run_backtest(m, registry.create("ma_cross"), no_cost).summary()["return_pct"])
    with_c, without = np.array(with_c), np.array(without)
    se = without.std(ddof=1) / np.sqrt(len(without))
    assert abs(without.mean()) < 3 * se
    assert with_c.mean() < without.mean()
    assert (with_c <= without + 1e-9).all()


def test_steady_bull_buy_and_hold_and_trend_positive():
    m = generate(MarketSpec(preset="steady_bull", symbols=4, years=5, seed=3))
    bh = run_backtest(m, registry.create("buy_and_hold"), builtin("Normal"))
    assert bh.summary()["return_pct"] > 0
    trend = run_backtest(m, registry.create("ma_cross"), builtin("Normal"))
    assert trend.summary()["return_pct"] > 0


def test_backtest_is_deterministic():
    m = generate(MarketSpec(symbols=3, years=3, seed=9))
    a = run_backtest(m, registry.create("rsi2"))
    b = run_backtest(m, registry.create("rsi2"))
    pd.testing.assert_frame_equal(a.trades, b.trades)
    pd.testing.assert_frame_equal(a.equity, b.equity)


def test_waiting_add_is_cancelled_when_the_position_is_stopped_out():
    from stm.strategies.signals import Add

    rows = flat(7)
    rows[3] = (100.0, 100.5, 94.0, 95.0)      # stop 95 hit, the Add's trigger 105 not reached
    rows[4] = (106.0, 107.0, 105.0, 106.0)    # would trigger the Add if it were still alive
    r = run(rows, {1: [Long(stop=95.0)], 2: [Add(trigger=105.0, stop=100.0, valid_bars=5)]})
    assert len(r.trades) == 1 and r.trades.iloc[0]["exit_reason"] == "stop"
    assert (r.decisions["outcome"] == "cancelled").any()


def test_summary_drawdown_counts_from_starting_capital():
    from stm.engine.runner import RunResult

    eq = pd.DataFrame({"equity": [9000.0, 9500.0]})
    res = RunResult("s", {}, builtin("Normal"), "m", ["AAA"], {"capital": 10_000.0}, pd.DataFrame(), eq,
                    pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())
    assert res.summary()["max_drawdown_pct"] == pytest.approx(-10.0)
