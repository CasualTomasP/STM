"""M3 acceptance, build side: real presets become normal STM markets on local fixtures (no network), end of day
per session, days-per-year metrics, coverage / status, backtest on real US markets."""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import mdfix
from stm.analytics.metrics import equity_metrics
from stm.generator import storage
from stm.generator.candles import BAR_COLUMNS
from stm.marketdata import alpaca, build, sessions, store
from stm.strategies.base import Context, session_close_array
from stm.workspace.cli import app as cli_app


def _us_root(root, days=6, symbols=("SPY", "AAPL", "MSFT")):
    ds = mdfix.bdays("2024-03-04", days)
    for i, s in enumerate(symbols):
        mdfix.put_us(root, s, ds, seed=i + 1, start=100 + 20 * i)
    return ds


def _eod_flags(mk, sym):
    ts = pd.DatetimeIndex(mk.bars[sym]["timestamp"])
    arrays = {k: mk.bars[sym][k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
    ctx = Context(sym, arrays, ts, session_close_min=session_close_array(mk.meta["session"], ts))
    out = []
    for t in range(len(ts)):
        ctx.t = t
        out.append(ctx.is_last_bar_of_day)
    return ts, np.array(out)


def test_real_us_build_1day_and_intraday_grid(ws):
    _us_root(ws.market_data_dir)
    m = build.build_market(ws, "real-us-stocks", "1Day")
    assert m.symbols[0] == "INDEX" and set(m.symbols) == {"INDEX", "AAPL", "MSFT"}      # SPY is the INDEX; missing stocks dropped
    assert m.meta["kind"] == "real" and m.meta["bars_per_year"] == 252 and m.meta["n_days"] == 6
    assert m.meta["session"]["close_min"] == 960 and "GOOGL" in m.meta["real"]["missing"]
    m5 = build.build_market(ws, "real-us-stocks", "5Min")
    assert m5.meta["bars_per_day"] == 78 and m5.meta["n_bars"] == 78 * 6 and m5.meta["bars_per_year"] == 252 * 78
    ts = pd.DatetimeIndex(m5.bars["AAPL"]["timestamp"])
    assert ts[0].strftime("%H:%M") == "09:30" and ts[77].strftime("%H:%M") == "15:55"
    assert build.build_market(ws, "real-us-stocks", "1Hour").meta["bars_per_day"] == 7           # 6.5 h -> 7 bars
    for sym in m5.symbols:
        b = m5.bars[sym]
        assert (b.high >= b[["open", "close"]].max(axis=1) - 1e-9).all()
        assert (b.low <= b[["open", "close"]].min(axis=1) + 1e-9).all()
        assert (b.volume >= 0).all() and not b.isna().any().any()


def test_missing_data_errors_name_the_command(ws):
    with pytest.raises(build.DataMissing, match="stm data fetch --symbols"):
        build.build_market(ws, "real-us-stocks", "1Day")
    _us_root(ws.market_data_dir, symbols=("AAPL",))
    with pytest.raises(build.DataMissing):                    # the benchmark SPY is required
        build.build_market(ws, "real-us-stocks", "1Day")
    with pytest.raises(ValueError, match="unknown real-data preset"):
        build.build_market(ws, "real-nope", "1Day")
    with pytest.raises(ValueError, match="unknown timeframe"):
        build.build_market(ws, "real-us-stocks", "3Min")


def test_missing_session_bars_are_filled_flat_with_zero_volume(ws):
    root = ws.market_data_dir
    ds = mdfix.bdays("2024-03-04", 3)
    mdfix.put_us(root, "SPY", ds, 1)
    full = mdfix.put_us(root, "AAPL", ds, 2)
    day2 = full.timestamp.dt.tz_convert("America/New_York").dt.normalize() == pd.Timestamp(ds[1]).tz_localize("America/New_York")
    thin = full[~full.timestamp.isin(full[day2].iloc[100:110].timestamp)]
    store.clear_bars(root, "alpaca", "AAPL", "1Min")
    store.write_bars(root, "alpaca", "AAPL", "1Min", thin)
    store.refresh_meta(root, "alpaca", "AAPL", alpaca._base_meta("AAPL", "AAPL", "us"), "1Min")
    a = build.build_market(ws, "real-us-stocks", "1Min").bars["AAPL"]
    t = pd.DatetimeIndex(a.timestamp)
    lo = pd.Timestamp(ds[1]) + pd.Timedelta(hours=9, minutes=30 + 100)
    gap = a[(t >= lo) & (t < lo + pd.Timedelta(minutes=10))]
    assert len(gap) == 10 and (gap.volume == 0).all() and (gap.high == gap.low).all() and gap.close.nunique() == 1
    assert len(a) == 390 * 3


def test_early_close_day_shortens_the_grid_and_flags_the_last_bar(ws):
    root = ws.market_data_dir
    days = mdfix.bdays("2024-11-26", 3)                         # the 3rd day is cut at 13:00 ET (a half day)
    for i, s in enumerate(["SPY", *build.datasets()["presets"]["real-us-stocks"]["symbols"]]):
        m = mdfix.put_us(root, s, days, i + 1)
        et = m.timestamp.dt.tz_convert("America/New_York")
        cut = (et.dt.normalize() == pd.Timestamp(days[2]).tz_localize("America/New_York")) & (et.dt.hour >= 13)
        store.clear_bars(root, "alpaca", s, "1Min")
        store.write_bars(root, "alpaca", s, "1Min", m[~cut])
        store.refresh_meta(root, "alpaca", s, alpaca._base_meta(s, s, "us"), "1Min")
    mk = build.build_market(ws, "real-us-stocks", "1Min")
    assert mk.meta["session"]["close_by_day"][days[2].strftime("%Y-%m-%d")] == 13 * 60
    assert mk.meta["n_bars"] == 390 * 2 + 210
    ts, flags = _eod_flags(mk, "AAPL")
    assert [f"{t:%Y-%m-%d %H:%M}" for t in ts[flags]] == [f"{days[0]:%Y-%m-%d} 15:59", f"{days[1]:%Y-%m-%d} 15:59",
                                                          f"{days[2]:%Y-%m-%d} 12:59"]


def test_forex_reference_gives_the_clear_error(ws):
    with pytest.raises(ValueError, match="forex is no longer supported"):
        build.build_market(ws, "real-eurusd", "1Day")
    with pytest.raises(ValueError, match="forex pairs have bid / ask ticks only"):       # forex is back as intraday ticks (asset-modes M3)
        build.fetch(ws.market_data_dir, ["EURUSD"], ["1Day"])


def test_old_markets_keep_the_1600_close():
    assert session_close_array(None, pd.DatetimeIndex(["2024-01-02 15:00"])) == 960
    assert session_close_array({"close_min": 930}, pd.DatetimeIndex(["2024-01-02 15:00"])) == 930
    ts = pd.date_range("2024-01-02 09:30", periods=13, freq="30min")
    c = np.arange(13.0) + 100
    ctx = Context("A", {"open": c, "high": c, "low": c, "close": c, "volume": c}, ts)
    ctx.t = 12
    assert ctx.is_last_bar_of_day


def test_build_is_deterministic_and_round_trips_through_storage(ws):
    _us_root(ws.market_data_dir)
    a, b = build.build_market(ws, "real-us-stocks", "1Day"), build.build_market(ws, "real-us-stocks", "1Day")
    assert a.id == b.id
    storage.save(ws, a)
    assert storage.load_meta(ws, a.id)["kind"] == "real"
    loaded = storage.load(ws, a.id)
    assert list(loaded.bars) == list(a.bars)
    pd.testing.assert_frame_equal(loaded.bars["AAPL"].reset_index(drop=True), a.bars["AAPL"].reset_index(drop=True), check_dtype=False)


def _daily_symbol(root, source, sym, seed, start, vol, n, session_id):
    o, h, lo, c, v = mdfix._walk(n, seed, start, vol)
    idx = pd.Series(pd.bdate_range("2023-01-02", periods=n))
    ts = sessions.to_utc(idx, sessions.get(session_id))
    df = pd.DataFrame({"timestamp": ts, "open": o, "high": h, "low": lo, "close": c, "volume": v, "trade_count": v / 10,
                       "vwap": c})[list(BAR_COLUMNS)]
    base = alpaca._base_meta(sym, sym, session_id)
    store.write_bars(root, source, sym, "1Day", df)
    store.refresh_meta(root, source, sym, base, "1Day")


def test_library_strategy_backtests_on_real_markets(ws):
    from stm.engine.risk.profile import builtin
    from stm.engine.runner import RunConfig, run_backtest
    from stm.strategies import registry
    root = ws.market_data_dir
    for i, s in enumerate(("SPY", "AAPL", "MSFT")):
        _daily_symbol(root, "alpaca", s, i + 1, 100 + 10 * i, 0.012, 320, "us")
    mk, dpy = build.build_market(ws, "real-us-stocks", "1Day"), 252
    res = run_backtest(mk, registry.create("donchian_breakout", store=ws), builtin("Normal"), RunConfig(capital=10_000.0))
    assert res.days_per_year == dpy and len(res.equity) == len(mk.bars[mk.symbols[0]])


def test_equity_metrics_annualise_with_days_per_year():
    rng = np.random.default_rng(3)
    eq = 10_000 * np.cumprod(1 + rng.normal(0.0004, 0.01, 520))
    df = pd.DataFrame({"timestamp": pd.bdate_range("2022-01-03", periods=520), "equity": eq, "heat": 0.0, "gross": 0.0,
                       "cash": 0.0, "open_positions": 0, "drawdown": 0.0, "unrealized": 0.0})
    a, b = equity_metrics(df, 10_000.0, 1.0, 252.0), equity_metrics(df, 10_000.0, 1.0, 260.0)
    assert b["sharpe"] / a["sharpe"] == pytest.approx(np.sqrt(260 / 252))
    assert b["volatility_pct"] / a["volatility_pct"] == pytest.approx(np.sqrt(260 / 252))
    assert equity_metrics(df, 10_000.0, 1.0)["sharpe"] == pytest.approx(a["sharpe"])      # default stays 252


def test_status_and_coverage_report_what_is_stored_and_missing(ws):
    _us_root(ws.market_data_dir)
    assert {r["symbol"] for r in build.status(ws.market_data_dir)} == {"SPY", "AAPL", "MSFT"}
    cov = build.coverage(ws.market_data_dir, "real-us-stocks")
    assert cov["first"] and cov["last"] and set(cov["timeframes"]) == {"1Day", "1Min"}
    assert "GOOGL" in cov["missing"] and cov["command"].startswith("stm data fetch --symbols") and "GOOGL" in cov["command"]
    r = CliRunner().invoke(cli_app, ["data", "status", "--home", str(ws.db_dir.parent)])
    assert r.exit_code == 0 and "SPY" in r.output and "AAPL" in r.output and "real-us-stocks" in r.output


def test_ui_markets_route_lists_real_group_with_coverage(ws, tmp_path):
    from fastapi.testclient import TestClient

    from stm.api.app import create_app
    home = tmp_path / "h"
    from stm import config
    from stm.workspace.store import Store
    st = Store.from_config(config.load(home))
    st.init()
    _us_root(st.market_data_dir)
    with TestClient(create_app(home), base_url="http://127.0.0.1") as c:
        pres = c.get("/api/presets").json()
        real = [p for p in pres if p["name"].startswith("real-")]
        assert {p["name"] for p in real} == set(build.datasets()["presets"])
        us = next(p for p in real if p["name"] == "real-us-stocks")
        assert us["group"] and us["class"] == "stocks" and not {"synthetic", "calibrated"} & set(us)
        assert us["coverage"]["missing"] and us["coverage"]["command"].startswith("stm data fetch")
        assert "hybrid_timeframes" not in us
        assert not any("eurusd" in p["name"] for p in real)


def test_realism_uses_daily_closes_na_intraweek_raw_on_daily(ws):
    from stm.generator import labels as ml, stylized
    root = ws.market_data_dir
    for i, s in enumerate(("SPY", "AAPL", "MSFT")):
        _daily_symbol(root, "alpaca", s, i + 1, 100 + 10 * i, 0.012, 120, "us")
    d = build.build_market(ws, "real-us-stocks", "1Day")
    b = d.bars["AAPL"]
    assert d.meta["per_symbol"]["AAPL"]["realism"] == stylized.realism_checks(b["close"].to_numpy(float), 252.0)
    _us_root(root, days=6)
    w = build.build_market(ws, "real-us-stocks", "5Min")
    assert all(c["status"] == "N/A" for c in w.meta["per_symbol"]["AAPL"]["realism"]["checks"])
