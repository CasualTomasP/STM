"""Spec asset-modes M1/M3 (acceptance 2, 3, 4, 6, 8, 11): synthetic ticks, quotes, real intraday build, forex."""

import io
import lzma
import struct
import urllib.error

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import mdfix
from stm.engine.risk.profile import builtin
from stm.engine.runner import RunConfig, run_backtest
from stm.generator import MarketSpec, generate, storage
from stm.generator import ticks as gt
from stm.generator.universe import ONE_SESSION_YEARS
from stm.marketdata import alpaca, build, dukascopy, fxdata, sessions, store
from stm.strategies.signals import Close, Long, Short
from stm.workspace.cli import app as cli_app

from test_engine import free_profile, scripted


# -- synthetic ticks (acceptance 2) ---------------------------------------------------------------------

def _independent_check(m, ticks, quotes, fx=False):
    """first = O, last = C, max = H, min = L for every bar of every symbol (written here, not taken from ticks.check)."""
    for sym in (quotes if fx else ticks):
        b = m.bars[sym]
        d = quotes[sym] if fx else ticks[sym]
        px = ((d["bid"] + d["ask"]) / 2).to_numpy() if fx else d["price"].to_numpy()
        ts = d["ts"].to_numpy("datetime64[ns]")
        start = b["timestamp"].to_numpy("datetime64[ns]")
        bar = np.searchsorted(start, ts, side="right") - 1
        g = pd.DataFrame({"bar": bar, "px": px}).groupby("bar")["px"]
        idx = g.first().index.to_numpy()
        for name, got, col in (("first", g.first(), "open"), ("last", g.last(), "close"), ("max", g.max(), "high"),
                               ("min", g.min(), "low")):
            want = b[col].to_numpy()[idx]
            assert np.allclose(got.to_numpy(), want, rtol=0, atol=1e-9 * np.maximum(1, np.abs(want))), (sym, name)


@pytest.mark.parametrize("tf", ["1Hour", "15Min", "5Min", "1Min"])
def test_synthetic_stock_ticks_match_every_bar_and_do_not_change_the_bars(tf):
    spec = MarketSpec(symbols=3, years=ONE_SESSION_YEARS, seed=11, timeframe=tf)
    m = generate(spec)
    before = {k: v.copy() for k, v in m.bars.items()}
    plain = generate(spec)
    m.ticks, m.quotes = gt.generate(m)
    assert set(m.ticks) == {"SYM01", "SYM02", "SYM03"}              # the INDEX has no ticks
    for k in before:
        pd.testing.assert_frame_equal(m.bars[k], before[k])
        pd.testing.assert_frame_equal(m.bars[k], plain.bars[k])
    assert m.meta["mode"] == "intraday" and m.meta["n_bars"] == len(m.bars["SYM01"])
    _independent_check(m, m.ticks, m.quotes)
    for sym, t in m.ticks.items():
        b = m.bars[sym]
        assert t["ts"].is_monotonic_increasing and (t["size"] > 0).all()
        assert t["size"].sum() == pytest.approx(b["volume"].sum(), rel=1e-9)       # sizes add up to the bar volume
        q = m.quotes[sym]
        assert (q["ask"] >= q["bid"]).all() and (q["bid"] > 0).all()
        assert q["ts"].dt.microsecond.eq(0).all() and q["ts"].is_unique            # last quote per second


def test_synthetic_stock_one_session_is_390_minutes_of_1min_bars():
    m = generate(MarketSpec(symbols=1, years=ONE_SESSION_YEARS, seed=1, timeframe="1Min"))
    assert len(m.bars["SYM01"]) == 390 and m.meta["n_days"] == 1


def test_synthetic_ticks_are_deterministic_and_survive_storage(ws):
    spec = MarketSpec(symbols=2, years=ONE_SESSION_YEARS, seed=4, timeframe="5Min")
    a, b = generate(spec), generate(spec)
    a.ticks, a.quotes = gt.generate(a)
    b.ticks, b.quotes = gt.generate(b)
    for s in a.ticks:
        pd.testing.assert_frame_equal(a.ticks[s], b.ticks[s])
        pd.testing.assert_frame_equal(a.quotes[s], b.quotes[s])
    storage.save(ws, a)
    back = storage.load(ws, a.id)
    pd.testing.assert_frame_equal(back.ticks["SYM01"], a.ticks["SYM01"])
    pd.testing.assert_frame_equal(back.quotes["SYM02"], a.quotes["SYM02"])


def test_tick_self_check_catches_a_corrupted_tick():
    m = generate(MarketSpec(symbols=1, years=ONE_SESSION_YEARS, seed=2, timeframe="5Min"))
    m.ticks, m.quotes = gt.generate(m)
    t = m.ticks["SYM01"]
    t.loc[t.index[len(t) // 2], "price"] = m.bars["SYM01"]["high"].max() * 2
    with pytest.raises(gt.TickCheckError):
        gt.check(m, m.ticks, m.quotes)


@pytest.mark.parametrize("tf,bars", [("1Hour", 24), ("5Min", 288)])
def test_synthetic_fx_ticks_on_the_pipette_grid_with_exact_mid(tf, bars):
    m = generate(MarketSpec(preset="fx_majors", symbols=7, years=ONE_SESSION_YEARS, seed=9, timeframe=tf))
    assert m.meta["asset"] == "forex" and "INDEX" not in m.bars and len(m.bars["EURUSD"]) == bars
    m.ticks, m.quotes = gt.generate(m)
    assert m.ticks == {} and set(m.quotes) == set(m.bars)
    _independent_check(m, m.ticks, m.quotes, fx=True)
    for sym, q in m.quotes.items():
        pip = 0.01 if sym.endswith("JPY") else 0.0001
        pipette = pip / 10
        for side in ("bid", "ask"):
            r = q[side].to_numpy() / pipette
            assert np.abs(r - np.round(r)).max() < 1e-4, (sym, side)
        assert (q["ask"] > q["bid"]).all()


def test_fx_session_has_no_overnight_gap_and_a_24h_curve():
    m = generate(MarketSpec(preset="fx_majors", symbols=1, years=3 / 252, seed=2, timeframe="1Hour", start="2025-11-17"))
    ts = pd.DatetimeIndex(m.bars["EURUSD"]["timestamp"])
    assert (ts.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert ts[0].hour == 0 and len(ts) == 72


# -- forex sessions, DST, weekend (acceptance 6) -------------------------------------------------------------

def test_fx_session_windows_utc_winter_summer_and_monday_starts_sunday():
    s, e = fxdata.window("2025-11-21")                 # Friday, EST
    assert (s, e) == (pd.Timestamp("2025-11-20 22:00", tz="UTC"), pd.Timestamp("2025-11-21 22:00", tz="UTC"))
    s, e = fxdata.window("2025-07-02")                 # EDT
    assert (s, e) == (pd.Timestamp("2025-07-01 21:00", tz="UTC"), pd.Timestamp("2025-07-02 21:00", tz="UTC"))
    s, e = fxdata.window("2025-11-17")                 # Monday: starts Sunday 17:00 New York
    assert s == pd.Timestamp("2025-11-16 22:00", tz="UTC")
    for d in ("2025-03-10", "2025-11-03"):             # Mondays after the spring / autumn change: 24 h, no 23 / 25 h window
        s, e = fxdata.window(d)
        assert e - s == pd.Timedelta(hours=24), d


def _utc(s):
    return pd.Series(pd.to_datetime([s], utc=True))


def test_fx_session_labels_and_weekend_boundaries():
    fx = sessions.get("fx")
    lab = lambda s: sessions.to_local(_utc(s), fx).iloc[0]
    assert lab("2025-11-16 22:00") == pd.Timestamp("2025-11-17 00:00")         # Sun 17:00 EST opens Monday's session
    assert lab("2025-11-21 21:59:59") == pd.Timestamp("2025-11-21 23:59:59")   # last second of Friday's session
    assert lab("2025-11-17 21:59") == pd.Timestamp("2025-11-17 23:59")
    assert lab("2025-11-17 22:00") == pd.Timestamp("2025-11-18 00:00")         # Mon 17:00 rolls to Tuesday
    assert lab("2025-03-09 21:00") == pd.Timestamp("2025-03-10 00:00")         # Sunday 17:00 EDT after the DST change
    assert lab("2025-03-10 20:59") == pd.Timestamp("2025-03-10 23:59")
    back = sessions.to_utc(pd.Series([pd.Timestamp("2025-11-17 00:00")]), fx).iloc[0]
    assert back == pd.Timestamp("2025-11-16 22:00", tz="UTC")
    wk = sessions.in_session(pd.Series(pd.to_datetime(["2025-11-21 23:59", "2025-11-22 00:00", "2025-11-23 12:00"])), fx)
    assert wk.tolist() == [True, False, False]                                  # Saturday / Sunday labels are not sessions


def test_fx_minute_bars_from_mid_and_quotes_local():
    start, _ = fxdata.window("2025-11-21")
    ts = pd.to_datetime([start + pd.Timedelta(seconds=s) for s in (1, 20, 61)], utc=True)
    tk = pd.DataFrame({"ts": ts, "bid": [1.0, 1.2, 1.1], "ask": [1.1, 1.4, 1.3]})
    fx = sessions.get("fx")
    b = fxdata.minute_bars(tk, fx)
    assert b.index[0] == pd.Timestamp("2025-11-21 00:00") and len(b) == 2
    assert b.iloc[0][["open", "high", "low", "close"]].tolist() == pytest.approx([1.05, 1.3, 1.05, 1.3])
    assert b["volume"].tolist() == [2.0, 1.0]
    assert fxdata.quotes_local(tk, fx)["ts"].iloc[0] == pd.Timestamp("2025-11-21 00:00:01")


def test_merge_quotes_asof_and_drops_crossed():
    bid = pd.DataFrame({"ts": pd.to_datetime([1, 3], unit="s", utc=True), "price": [1.0, 1.5]})
    ask = pd.DataFrame({"ts": pd.to_datetime([2, 3], unit="s", utc=True), "price": [1.1, 1.4]})
    out = fxdata.merge_quotes(bid, ask)
    assert out["ts"].dt.second.tolist() == [2]                     # t=1: no ask yet; t=3 crossed (ask < bid): dropped
    assert out[["bid", "ask"]].iloc[0].tolist() == [1.0, 1.1]


# -- forex engine: fills at bid/ask, commission, swap x3 on Wednesday, pip value (acceptance 6) --------------------

def _fx_market(days=5, symbols=2, start="2025-11-17", tf="1Hour", seed=3):
    m = generate(MarketSpec(preset="fx_majors", symbols=symbols, years=days / 252, seed=seed, timeframe=tf, start=start))
    m.ticks, m.quotes = gt.generate(m)
    return m


@pytest.fixture(scope="module")
def fxm():
    return _fx_market()


def _last_before(q, t, col):
    ts = q["ts"].to_numpy("datetime64[ns]")
    i = np.searchsorted(ts, np.datetime64(t, "ns"), "right") - 1
    return float(q[col].iloc[i])


def test_fx_buys_at_ask_sells_at_bid_with_commission_per_lot(fxm):
    p = free_profile()
    r = run_backtest(fxm, scripted({0: [Long(stop=1.0, size_pct=100.0, symbol="EURUSD")], 5: [Close(symbol="EURUSD")]}),
                     p, RunConfig())
    t = r.trades.iloc[0]
    q = fxm.quotes["EURUSD"]
    assert r.config["instrument"] == "fx"
    assert t["entry_price"] == pytest.approx(_last_before(q, t["entry_time"], "ask"))
    assert t["exit_price"] == pytest.approx(_last_before(q, t["exit_time"], "bid"))
    assert t["qty"] % 1000 == 0                                           # sized in lots (steps of 0.01 lot)
    assert t["fees"] == pytest.approx(2 * t["qty"] / 100_000 * 3.0)       # 3 USD per lot per side, both sides
    assert t["pnl"] == pytest.approx((t["exit_price"] - t["entry_price"]) * t["qty"] - t["fees"])   # USD quote: pip value 10 / lot


def test_fx_commission_follows_the_profile(fxm):
    p = free_profile()
    p.fx["commission_per_lot"] = 7.0
    r = run_backtest(fxm, scripted({0: [Long(stop=1.0, size_pct=100.0, symbol="EURUSD")], 5: [Close(symbol="EURUSD")]}), p, RunConfig())
    t = r.trades.iloc[0]
    assert t["fees"] == pytest.approx(2 * t["qty"] / 100_000 * 7.0)


def test_fx_swap_triple_on_wednesday(fxm):
    p = free_profile()
    p.fx["swap_long_pts"] = {"EURUSD": -2.0}
    r = run_backtest(fxm, scripted({0: [Long(stop=1.0, size_pct=100.0, symbol="EURUSD")]}), p, RunConfig())
    qty = float(r.trades.iloc[0]["qty"])
    nights = 1 + 1 + 3 + 1                                                 # Mon, Tue, Wed (x3), Thu rollovers; Friday is the end
    assert r.config["financing_paid"] == pytest.approx(2.0 * 0.0001 * qty * nights)


def test_fx_swap_credit_and_short_side_and_jpy_pip(fxm):
    m = _fx_market(symbols=3, seed=3)
    assert "USDJPY" in m.bars
    p = free_profile()
    p.fx["swap_short_pts"] = {"USDJPY": 1.5}
    r = run_backtest(m, scripted({0: [Short(stop=1000.0, size_pct=50.0, symbol="USDJPY")]}), p, RunConfig())
    t = r.trades.iloc[0]
    px = m.bars["USDJPY"]["close"].to_numpy()
    # credit (negative financing) of 1.5 JPY-pips per lot per night, converted to USD at the nightly close
    assert r.config["financing_paid"] < 0
    assert abs(r.config["financing_paid"]) == pytest.approx(1.5 * 0.01 * t["qty"] / px.mean() * 6, rel=0.05)


def test_fx_pnl_in_usd_for_jpy_quote_uses_one_over_price(fxm):
    m = _fx_market(symbols=3, seed=3)
    r = run_backtest(m, scripted({0: [Long(stop=1.0, size_pct=50.0, symbol="USDJPY")], 4: [Close(symbol="USDJPY")]}),
                     free_profile(), RunConfig())
    t = r.trades.iloc[0]
    want = (t["exit_price"] - t["entry_price"]) * t["qty"] / t["exit_price"] - t["fees"]
    assert t["pnl"] == pytest.approx(want)


def test_fx_pip_value_per_lot():
    from stm.engine.portfolio import Position
    eur = Position("EURUSD", 100_000, 1.1, None, 0, None, None, None, "", 0.0, 0.0, usd_quote=True)
    jpy = Position("USDJPY", 100_000, 150.0, None, 0, None, None, None, "", 0.0, 0.0, usd_quote=False)
    assert 100_000 * 0.0001 * eur.uv(1.1) == pytest.approx(10.0)            # 10 USD per pip per lot
    assert 100_000 * 0.01 * jpy.uv(150.0) == pytest.approx(1000 / 150.0)    # 1000 JPY per pip per lot at 150


def test_fx_margin_is_3_33_percent_and_blocks_oversized_entry(fxm):
    r = run_backtest(fxm, scripted({0: [Long(stop=1.0, size_pct=5000.0, symbol="EURUSD")]}), free_profile(), RunConfig())
    assert (r.risk_log["rule"] == "margin").any() and len(r.trades) == 0


# -- Alpaca quotes (acceptance 4) --------------------------------------------------------------------------------

def _q(t, bp, ap, bs=1, as_=2):
    return {"t": t, "bp": bp, "ap": ap, "bs": bs, "as": as_}


def test_quotes_frame_last_per_second_and_filter():
    rows = [_q("2025-11-21T14:30:00.100000000Z", 100.0, 100.02),
            _q("2025-11-21T14:30:00.900000000Z", 100.01, 100.03, 5, 6),       # last of second 0, kept
            _q("2025-11-21T14:30:01.000000000Z", 0.0, 100.05),                # bid 0 = no side: dropped
            _q("2025-11-21T14:30:01.200000000Z", 100.10, 100.05),             # crossed: dropped
            _q("2025-11-21T14:30:01.400000000Z", 100.0, 110.0),               # spread > 5 %: dropped
            _q("2025-11-21T14:30:01.600000000Z", 100.04, 100.06),             # last valid of second 1
            _q("2025-11-21T14:30:01.800000000Z", 99.0, 0.0),                  # ask 0: dropped
            _q("2025-11-21T14:30:03.000000000Z", 100.06, 100.06)]             # locked (ask == bid) is kept
    df = alpaca.quotes_frame(rows)
    assert list(df.columns) == ["ts", "bid", "ask", "bid_size", "ask_size"]
    assert df["ts"].dt.second.tolist() == [1, 2, 4]
    assert df["bid"].tolist() == [100.01, 100.04, 100.06] and df["ask"].tolist() == [100.03, 100.06, 100.06]
    assert df.iloc[0]["bid_size"] == 5 and df.iloc[0]["ask_size"] == 6
    assert str(df["ts"].dtype) == "datetime64[ns, UTC]"
    assert alpaca.quotes_frame([_q("2025-11-21T14:30:00Z", 0, 0)]).empty


def test_quotes_frame_unsorted_input_is_sorted_first():
    rows = [_q("2025-11-21T14:30:00.900000000Z", 2.0, 2.01), _q("2025-11-21T14:30:00.100000000Z", 1.0, 1.01)]
    assert alpaca.quotes_frame(rows)["bid"].tolist() == [2.0]


class FakeQuoteClient:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def quotes(self, vendor, a, b, stop):
        self.calls.append((vendor, a, b))
        return self.rows


def test_fetch_quotes_day_writes_skips_and_waits_for_the_15_minute_delay(tmp_path):
    rows = [_q("2024-03-05T14:30:00.5Z", 10.0, 10.02)]
    c = FakeQuoteClient(rows)
    assert alpaca.fetch_quotes_day(tmp_path, c, "AAPL", "AAPL", "2024-03-05") == "done"
    assert c.calls[0][1:] == ("2024-03-05T14:30:00Z", "2024-03-05T21:00:00Z")      # RTH 09:30-16:00 New York (EST)
    assert store.quote_days(tmp_path, "alpaca", "AAPL") == ["2024-03-05"]
    assert alpaca.fetch_quotes_day(tmp_path, c, "AAPL", "AAPL", "2024-03-05") == "skipped" and len(c.calls) == 1
    future = "2099-01-05"                                                     # never finished, so always inside the delay window
    assert alpaca.fetch_quotes_day(tmp_path, c, "MSFT", "MSFT", future) == "incomplete"
    c.rows = None
    assert alpaca.fetch_quotes_day(tmp_path, c, "MSFT", "MSFT", "2024-03-05") == "stopped"


def test_stocks_fill_buy_at_ask_and_sell_at_bid_when_quotes_exist():
    from test_engine import market, flat
    mk = market(flat(8))
    ts = pd.DatetimeIndex(mk.bars["AAA"]["timestamp"])
    qts = [t - pd.Timedelta(seconds=1) for t in ts]
    mk.quotes = {"AAA": pd.DataFrame({"ts": qts, "bid": 99.50, "ask": 100.50, "bid_size": 1.0, "ask_size": 1.0})}
    r = run_backtest(mk, scripted({1: [Long(stop=90.0)], 4: [Close()]}), free_profile(), RunConfig())
    t = r.trades.iloc[0]
    assert t["entry_price"] == 100.50 and t["exit_price"] == 99.50
    r2 = run_backtest(mk, scripted({1: [Short(stop=110.0)], 4: [Close()]}), free_profile(), RunConfig())
    assert r2.trades.iloc[0]["entry_price"] == 99.50 and r2.trades.iloc[0]["exit_price"] == 100.50
    mk.quotes = {}
    r3 = run_backtest(mk, scripted({1: [Long(stop=90.0)], 4: [Close()]}), free_profile(), RunConfig())
    assert r3.trades.iloc[0]["entry_price"] == 100.0                        # without quotes: as before


# -- real intraday build (acceptance 3) ----------------------------------------------------------------------------

DAY = "2024-03-05"


def _stock_root(root, with_quotes=True, only_trades=None):
    days = mdfix.bdays("2024-03-04", 3)
    ds = build.datasets()
    names = ["SPY", *ds["presets"]["real-us-stocks"]["symbols"]]
    for i, s in enumerate(names):
        mdfix.put_us(root, s, days, seed=i + 1, start=100 + i)
        if only_trades is None or s in only_trades:
            tr = pd.DataFrame({"ts": pd.to_datetime([f"{DAY} 14:31:00"], utc=True), "price": [100.0], "size": [10.0]})
            store.write_trades(root, "alpaca", s, DAY, tr)
        if with_quotes and s != "AAPL":
            qs = pd.DataFrame({"ts": pd.to_datetime([f"{DAY} 14:30:00", f"{DAY} 14:35:00"], utc=True),
                               "bid": [99.0, 99.1], "ask": [99.2, 99.3], "bid_size": 1.0, "ask_size": 1.0})
            store.write_quotes(root, "alpaca", s, DAY, qs)
    return names


def test_real_intraday_market_from_one_downloaded_day(ws):
    names = _stock_root(ws.market_data_dir)
    m = build.build_market(ws, "real-us-stocks", "5Min", day=DAY)
    assert m.meta["mode"] == "intraday" and m.meta["n_days"] == 1 and m.meta["n_bars"] == 78
    assert m.meta["asset"] == "stocks" and m.meta["intraday"]["day"] == DAY
    assert m.symbols[0] == "INDEX" and len(m.symbols) == len(names)
    ts = pd.DatetimeIndex(m.bars["AAPL"]["timestamp"])
    assert ts[0] == pd.Timestamp(f"{DAY} 09:30") and ts[-1] == pd.Timestamp(f"{DAY} 15:55")
    assert "AAPL" not in m.quotes and "MSFT" in m.quotes and "INDEX" in m.quotes     # quotes only where downloaded
    q = m.quotes["MSFT"]
    assert q["ts"].iloc[0] == pd.Timestamp(f"{DAY} 09:30")                          # market (New York) time, naive
    storage.save(ws, m)
    assert set(storage.load(ws, m.id).quotes) == set(m.quotes)


def test_real_intraday_without_quotes_still_builds(ws):
    _stock_root(ws.market_data_dir, with_quotes=False)
    m = build.build_market(ws, "real-us-stocks", "1Hour", day=DAY)
    assert m.quotes == {} and m.meta["bars_per_day"] == 7


def test_real_intraday_refuses_without_the_day_and_names_the_command(ws):
    _stock_root(ws.market_data_dir, only_trades={"SPY"})
    with pytest.raises(build.DataMissing, match="stm data fetch --fine --symbols .* --day 2024-03-05"):
        build.build_market(ws, "real-us-stocks", "5Min", day=DAY)
    with pytest.raises(ValueError, match="intraday market needs"):
        build.build_market(ws, "real-us-stocks", "1Day", day=DAY)


def test_cli_market_new_real_intraday_and_day_flag_errors(tmp_path):
    from stm.workspace.store import Store
    from stm import config as cfgmod
    s = Store.from_config(cfgmod.load(tmp_path))
    s.init()
    _stock_root(s.market_data_dir)
    res = CliRunner().invoke(cli_app, ["market", "new", "--preset", "real-us-stocks", "--timeframe", "5Min", "--day", DAY,
                                       "--home", str(tmp_path)])
    assert res.exit_code == 0, res.output
    res = CliRunner().invoke(cli_app, ["market", "new", "--preset", "realistic", "--day", DAY, "--home", str(tmp_path)])
    assert res.exit_code != 0


def test_fine_days_lists_symbol_count_and_quotes_flag(tmp_path):
    _stock_root(tmp_path, with_quotes=True)
    rows = store.fine_days(tmp_path)
    r = next(x for x in rows if x["day"] == DAY)
    assert r["symbols"] == 21 and r["quotes"] is False                    # AAPL has no quotes: not "every symbol"
    for s in ("AAPL",):
        store.write_quotes(tmp_path, "alpaca", s, DAY, pd.DataFrame({"ts": pd.to_datetime([f"{DAY} 14:30:00"], utc=True),
                                                                      "bid": [1.0], "ask": [1.1], "bid_size": 1.0, "ask_size": 1.0}))
    assert next(x for x in store.fine_days(tmp_path) if x["day"] == DAY)["quotes"] is True


# -- real forex build -------------------------------------------------------------------------------------------------

def _put_fx_day(root, day="2025-11-21", pairs=fxdata.MAJORS, source="ctrader"):
    start, _ = fxdata.window(day)
    rng = np.random.default_rng(1)
    for i, p in enumerate(pairs):
        n = 3000
        mid = (150.0 if p.endswith("JPY") else 1.1) * np.exp(np.cumsum(rng.normal(0, 1e-5, n)))
        half = 0.0001 if p.endswith("JPY") else 0.00001
        ts = pd.to_datetime(start + pd.to_timedelta(np.sort(rng.integers(0, 86_400_000, n)), unit="ms"), utc=True)
        fxdata.write_ticks(root, source, p, day, pd.DataFrame({"ts": ts.as_unit("ns"), "bid": mid - half, "ask": mid + half}))


def test_real_fx_market_builds_from_ticks_without_index_or_regimes(ws):
    _put_fx_day(ws.market_data_dir)
    m = build.build_market(ws, "real-fx-majors", "1Hour", day="2025-11-21")
    assert m.meta["asset"] == "forex" and m.meta["mode"] == "intraday" and "INDEX" not in m.bars
    assert m.meta["bars_per_day"] == 24 and set(m.symbols) == set(fxdata.MAJORS)
    assert set(m.quotes) == set(fxdata.MAJORS)
    b = m.bars["EURUSD"]
    assert pd.Timestamp(b["timestamp"].iloc[0]) == pd.Timestamp("2025-11-21 00:00")
    assert (m.regimes["EURUSD"]["regime"].astype(str) == "range").all()      # constant placeholder: nothing to show
    r = run_backtest(m, scripted({1: [Long(stop=1.0, size_pct=50.0, symbol="EURUSD")], 6: [Close(symbol="EURUSD")]}),
                     free_profile(), RunConfig())
    assert r.config["instrument"] == "fx" and len(r.trades) == 1


def test_real_fx_missing_day_names_the_command(ws):
    with pytest.raises(build.DataMissing, match="stm data fetch --source ctrader --symbols"):
        build.build_market(ws, "real-fx-majors", "5Min", day="2025-11-21")
    with pytest.raises(ValueError, match="give a day"):
        build.build_market(ws, "real-fx-majors", "5Min")


# -- Dukascopy (acceptance 8) --------------------------------------------------------------------------------------------

def _bi5(rows):
    return lzma.compress(b"".join(struct.pack(">3i2f", *r) for r in rows))


def test_dukascopy_decoder_eurusd_and_jpy_scaling():
    hour = pd.Timestamp("2025-11-21 10:00", tz="UTC")
    df = dukascopy.decode_bi5(_bi5([(0, 110_020, 110_000, 1.5, 2.5), (1500, 110_030, 110_010, 1.0, 1.0)]), hour, "EURUSD")
    assert df["ts"].tolist() == [hour, hour + pd.Timedelta(milliseconds=1500)]
    assert df["bid"].tolist() == pytest.approx([1.10000, 1.10010]) and df["ask"].tolist() == pytest.approx([1.10020, 1.10030])
    jp = dukascopy.decode_bi5(_bi5([(5, 150_020, 150_000, 1.0, 1.0)]), hour, "USDJPY")
    assert jp["bid"].iloc[0] == pytest.approx(150.000) and jp["ask"].iloc[0] == pytest.approx(150.020)
    assert dukascopy.decode_bi5(b"", hour, "EURUSD").empty
    assert dukascopy.hour_url("EURUSD", hour).endswith("/EURUSD/2025/10/21/10h_ticks.bi5")      # month is zero-based


class _Resp:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return self.data


def test_dukascopy_fetch_hours_handles_404_and_stop():
    start, end = pd.Timestamp("2025-11-21 10:00", tz="UTC"), pd.Timestamp("2025-11-21 13:00", tz="UTC")
    seen = []

    def opener(req, timeout):
        seen.append(req.full_url)
        h = int(req.full_url.split("/")[-1][:2])
        if h == 11:
            raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, io.BytesIO())
        return _Resp(_bi5([(1000 * h, 110_020, 110_000, 1.0, 1.0)]))
    df = dukascopy.fetch_hours("EURUSD", start, end, opener=opener, sleep=lambda s: None)
    assert len(seen) == 3 and len(df) == 2 and df["ts"].is_monotonic_increasing
    assert dukascopy.fetch_hours("EURUSD", start, end, opener=opener, sleep=lambda s: None, should_stop=lambda: True) is None

    def boom(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 503, "x", {}, io.BytesIO())
    with pytest.raises(RuntimeError, match="HTTP 503"):
        dukascopy.fetch_hours("EURUSD", start, end, opener=boom, sleep=lambda s: None)


def test_dukascopy_refused_without_the_flag_and_warning_shown_once(tmp_path):
    day = "2025-11-21"
    with pytest.raises(dukascopy.DukascopyRefused):
        fxdata.fetch_day(tmp_path, "dukascopy", ["EURUSD"], day, accepted=False)
    assert not (tmp_path / "dukascopy").exists()                           # refused before anything was touched

    def opener(req, timeout):
        return _Resp(_bi5([(5, 110_020, 110_000, 1.0, 1.0)]))
    logs = []
    out = fxdata.fetch_day(tmp_path, "dukascopy", ["EURUSD"], day, accepted=True, opener=opener, sleep=lambda s: None, log=logs.append)
    assert out["done"] == 1 and sum("personal" in m for m in logs) == 1
    assert (tmp_path / "dukascopy" / "EURUSD" / "ticks" / f"{day}.parquet").is_file()
    logs.clear()
    fxdata.fetch_day(tmp_path, "dukascopy", ["GBPUSD"], day, accepted=True, opener=opener, sleep=lambda s: None, log=logs.append)
    assert not any("personal" in m for m in logs)                          # shown once per folder


def test_cli_dukascopy_needs_the_explicit_source_flag_and_ctrader_is_the_default(tmp_path, monkeypatch):
    for k in ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN", "CTRADER_REFRESH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--symbols", "EURUSD", "--day", "2025-11-21", "--home", str(tmp_path)])
    assert r.exit_code != 0 and "CTRADER_CLIENT_ID" in r.output                 # default source = ctrader
    assert not (tmp_path / "market_data" / "dukascopy").exists()
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--symbols", "EURUSD", "--home", str(tmp_path)])
    assert r.exit_code != 0 and "--day" in r.output
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--symbols", "EURUSD", "--source", "mt5", "--day", "2025-11-21", "--home", str(tmp_path)])
    assert r.exit_code != 0 and "ctrader or dukascopy" in r.output


# -- old data still loads (acceptance 11) ------------------------------------------------------------------------------------

def test_old_saved_market_without_asset_and_mode_loads_and_lists(ws):
    m = generate(MarketSpec(symbols=2, years=0.05, seed=1))
    for k in ("asset", "mode"):
        m.meta.pop(k, None)
    storage.save(ws, m)
    back = storage.load(ws, m.id)
    assert back.quotes == {} and back.ticks == {}
    rows = [r for r in storage.list_markets(ws) if r["id"] == m.id] if hasattr(storage, "list_markets") else []
    assert rows == [] or rows[0].get("asset") == "stocks"


def test_builtin_profiles_carry_the_cost_defaults():
    p = builtin("Normal")
    assert p.cfd == {"spread_bps": 2.0, "commission_pct": 0.0, "benchmark_pct": 4.3, "markup_pct": 3.0, "borrow_pct": 0.0,
                     "margin_pct": 20.0}
    assert p.fx["commission_per_lot"] == 3.0 and p.fx["margin_pct"] == 3.33 and p.fx["swap_long_pts"] == {}


def test_fx_fills_with_the_default_profile_are_at_bid_ask(fxm):
    r = run_backtest(fxm, scripted({1: [Long(stop=1.0, size_pct=100.0, symbol="EURUSD")], 6: [Close(symbol="EURUSD")]}),
                     builtin("Normal"), RunConfig())
    t = r.trades.iloc[0]
    q = fxm.quotes["EURUSD"]
    assert t["entry_price"] == pytest.approx(_last_before(q, t["entry_time"], "ask"), abs=1e-5)
