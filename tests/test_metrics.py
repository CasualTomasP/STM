"""Metrics on hand-built equity curves and trade lists."""

import math

import numpy as np
import pandas as pd
import pytest

from stm.analytics import metrics


def curve(values, start="2020-01-02"):
    ts = pd.bdate_range(start, periods=len(values)) + pd.Timedelta(hours=16)
    return pd.DataFrame({"timestamp": ts, "equity": values, "heat": 0.0, "gross": 0.0, "open_positions": 0})


def test_drawdown_series_and_periods():
    v = np.array([100, 120, 90, 130, 117, 117])
    dd = metrics.drawdown_series(v)
    assert dd[2] == pytest.approx(-0.25) and dd.min() == pytest.approx(-0.25)
    periods = metrics.drawdown_periods(v)
    assert periods[0] == {"start": 1, "trough": 2, "end": 3, "recovered": True, "depth": pytest.approx(-0.25)}
    assert periods[1]["recovered"] is False and periods[1]["depth"] == pytest.approx(-0.1)


def test_cagr_of_a_doubling_over_two_years():
    n = 2 * 252
    eq = curve(10_000 * 2 ** (np.arange(1, n + 1) / n))
    m = metrics.equity_metrics(eq, 10_000, 252)
    assert m["cagr_pct"] == pytest.approx((2 ** 0.5 - 1) * 100, rel=1e-6)
    assert m["net_profit_pct"] == pytest.approx(100.0)
    assert m["max_drawdown_pct"] == 0.0 and m["calmar"] is None


def test_sharpe_matches_formula():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0005, 0.01, 1000)
    eq = curve(10_000 * np.cumprod(1 + r))
    m = metrics.equity_metrics(eq, 10_000, 252)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * math.sqrt(252), rel=1e-9)
    assert m["volatility_pct"] == pytest.approx(r.std(ddof=1) * math.sqrt(252) * 100, rel=1e-9)
    down = math.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert m["sortino"] == pytest.approx(r.mean() / down * math.sqrt(252), rel=1e-9)
    k = math.ceil(0.05 * len(r))
    assert m["cvar95_pct"] == pytest.approx(np.sort(r)[:k].mean() * 100, rel=1e-9)


def test_max_drawdown_and_calmar():
    eq = curve([10_000, 12_000, 9_000, 11_000, 13_000])
    m = metrics.equity_metrics(eq, 10_000, 252)
    assert m["max_drawdown_pct"] == pytest.approx(-25.0)
    assert m["max_drawdown_abs"] == pytest.approx(-3_000)
    assert m["calmar"] == pytest.approx(m["cagr_pct"] / 100 / 0.25)
    assert m["longest_dd_bars"] == 3 and m["longest_dd_recovered"]


def test_intraday_bars_collapse_to_days():
    ts = pd.date_range("2020-01-02 09:30", periods=14, freq="30min")
    eq = pd.DataFrame({"timestamp": ts, "equity": np.linspace(100, 113, 14)})
    assert len(metrics.daily_equity(eq)) == 1


def test_trade_metrics():
    tr = pd.DataFrame({
        "pnl": [100.0, -50.0, -50.0, 200.0, -25.0], "r": [2.0, -1.0, -1.0, 4.0, -0.5],
        "bars_held": [5, 2, 3, 10, 1], "entry_price": [10.0] * 5, "qty": [10.0, 10, 10, 30, 10],
        "fees": [1.0] * 5, "mae_r": [-0.2, -1, -1, -0.5, -0.5], "mfe_r": [2.5, 0.3, 0.1, 4.2, 0.2],
    })
    m = metrics.trade_metrics(tr)
    assert m["total_trades"] == 5 and m["winning_trades"] == 2
    assert m["percent_profitable"] == pytest.approx(40.0)
    assert m["profit_factor"] == pytest.approx(300 / 125)
    assert m["expectancy_r"] == pytest.approx(0.7)
    assert m["longest_loss_streak"] == 2 and m["longest_win_streak"] == 1
    assert m["max_position_value"] == pytest.approx(300.0)
    assert metrics.trade_metrics(tr.iloc[:0]) == {"total_trades": 0}


def test_yearly_returns():
    eq = curve(np.linspace(10_000, 12_100, 2 * 252), start="2020-01-01")
    y = metrics.yearly_returns(eq, 10_000)
    total = np.prod(1 + y.to_numpy() / 100) if y.abs().max() > 1 else np.prod(1 + y.to_numpy())
    assert total == pytest.approx(1.21, rel=1e-6)
