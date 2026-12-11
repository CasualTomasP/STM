"""Intrabar (sub-bar) engine, tick replay steps, trade filter, trade store."""

import numpy as np
import pandas as pd
import pytest

from stm.engine import substeps
from stm.engine.runner import RunConfig, run_backtest
from stm.generator import MarketSpec
from stm.generator.universe import Market
from stm.marketdata import alpaca, store
from stm.strategies.base import Strategy
from stm.strategies.signals import Long

from test_engine import free_profile


class Rec(Strategy):
    id = "rec"
    version = "1.0"

    def __init__(self, entry_at=None, double=False):
        super().__init__()
        self.calls, self.entry_at, self.double = [], entry_at, double

    def on_bar(self, ctx):
        self.calls.append((ctx.t, ctx.open[0], ctx.high[0], ctx.low[0], ctx.close[0], ctx.volume[0],
                           ctx.close[1] if ctx.t else None))
        if ctx.t == self.entry_at:
            return [Long(stop=1.0, tag="a")] + ([Long(stop=1.0, tag="b")] if self.double else [])
        return []


def mk(rows):
    ts = pd.bdate_range("2020-01-02", periods=len(rows)) + pd.Timedelta(hours=16)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"])
    df.insert(0, "timestamp", ts)
    df["volume"] = 1000.0
    df["trade_count"] = 10
    df["vwap"] = df["close"]
    return Market(id="m", spec=MarketSpec(), bars={"AAA": df}, regimes={})


def go(m, strat, **cfg):
    return run_backtest(m, strat, free_profile(), RunConfig(**cfg))


ROWS = [(100, 101, 99, 100), (100, 103, 98, 102), (102, 104, 101, 103), (103, 105, 100, 101)] * 2


def test_off_is_default_and_equal():
    assert RunConfig().intrabar is False and RunConfig().decision_mode == "per_second"
    a, b = go(mk(ROWS), Rec(2)), go(mk(ROWS), Rec(2), intrabar=False)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    assert not any("intrabar" in n for n in a.notes)


def test_ac2_last_substep_is_stored_bar_and_history_closed():
    s = Rec()
    r = go(mk(ROWS), s, intrabar=True)
    for t in range(len(ROWS) - 1):
        calls = [c for c in s.calls if c[0] == t]
        assert len(calls) == 4                                   # 4-point fallback, K = 4
        assert calls[-1][1:6] == (*ROWS[t], 1000.0)
        for x in calls[:-1]:                                     # forming: same open, partial volume
            assert x[1] == ROWS[t][0] and x[5] < 1000.0
        if t:                                                    # later bars see closed history
            assert all(x[6] == ROWS[t - 1][3] for x in calls)
    assert any("4-point path" in x for x in r.notes)


def test_ac2_state_written_only_at_last_substep():
    class St(Rec):
        def on_bar(self, ctx):
            self.calls.append((ctx.t, ctx.state.get("n", 0)))
            ctx.state["n"] = ctx.state.get("n", 0) + 1
            return []
    s = St()
    go(mk(ROWS), s, intrabar=True)
    for t, seen in s.calls:
        assert seen == t, (t, seen)


def test_ac3_future_bar_change_does_not_change_earlier_decisions():
    rows2 = list(ROWS)
    rows2[-1] = (103, 150, 50, 120)
    s1, s2 = Rec(), Rec()
    go(mk(ROWS), s1, intrabar=True)
    go(mk(rows2), s2, intrabar=True)
    last = len(ROWS) - 1
    assert [c for c in s1.calls if c[0] < last] == [c for c in s2.calls if c[0] < last]


def test_ac4_guard_blocks_second_entry_within_bar():
    r = go(mk(ROWS), Rec(entry_at=2, double=True), intrabar=True)
    g = r.decisions[r.decisions["rule"] == "intrabar_guard"]
    assert len(g) >= 1                                           # "b" blocked; SKIP dedup: one row per reason per bar
    assert g.duplicated(subset=[c for c in ("bar", "symbol", "reason") if c in g.columns]).sum() == 0


def test_ac5_stored_subbars_used_and_missing_bar_falls_back():
    m = mk(ROWS)
    rows = []
    for t, (o, h, l, c) in enumerate(ROWS):
        pts = [(o, o, o, o), (o, h, o, h), (h, h, l, l), (l, c, l, c)]
        rows += [(t, k, *p, 250.0) for k, p in enumerate(pts)]
    m.subbars = {"AAA": pd.DataFrame(rows, columns=["bar", "k", "open", "high", "low", "close", "volume"])}
    assert not any("4-point" in x for x in go(m, Rec(), intrabar=True).notes)
    m.subbars["AAA"] = m.subbars["AAA"][m.subbars["AAA"]["bar"] != 3]
    r = go(m, Rec(), intrabar=True)
    assert any("1 bar(s)" in x and "4-point" in x for x in r.notes)


# -- tick replay steps ---------------------------------------------------------------------

def _ticks():
    t = (np.array([0.1, 0.2, 0.9, 1.5, 1.6, 5.0]) * substeps.NS).astype("int64")
    return t, np.array([10.0, 10.0, 11.0, 11.0, 9.0, 9.0]), np.ones(6)


def _steps(ticks, mode):
    return substeps.tick_steps({"A": ticks}, {"A": 10.0}, 0, 60 * substeps.NS, mode)


def test_per_second_one_step_per_second_with_trades():
    st = _steps(_ticks(), "per_second")
    assert st.active["A"].sum() == 3 + 1 and st.K == 4          # seconds 0, 1, 5 + closing step
    assert list(st.c["A"][:3]) == [11.0, 9.0, 9.0]
    assert st.nxt["A"][0] == 11.0                                # fill = next trade after the decision


def test_fast_one_step_per_price_change():
    st = _steps(_ticks(), "fast")
    assert st.active["A"].sum() == 2 + 1
    assert list(st.c["A"][:2]) == [11.0, 9.0]


def test_tick_steps_no_lookahead():
    t, p, z = _ticks()
    p2 = p.copy()
    p2[-1] = 50.0
    a, b = _steps((t, p, z), "per_second"), _steps((t, p2, z), "per_second")
    assert list(a.c["A"][:2]) == list(b.c["A"][:2]) and list(a.nxt["A"][:1]) == list(b.nxt["A"][:1])


# -- condition filter vs Perun ----------------------------------------------------------------

PERUN_OK = {"C": set("@ABDFKLOTXY56"), "AB": set(" EFKLOTX56")}      # Perun src/perun/data/alpaca.py PRICE_OK


def test_eligible_conditions_match_perun_price_eligible():
    bad = []
    for tape, ok in (("C", PERUN_OK["C"]), ("A", PERUN_OK["AB"]), ("B", PERUN_OK["AB"])):
        for ch in " @ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
            row = {"t": "2026-01-02T15:00:00Z", "p": 10.0, "s": 100, "c": [ch], "z": tape}
            if (len(alpaca.trades_frame([row])) == 1) != (ch in ok):
                bad.append((tape, ch))
    assert not bad, bad


# -- trade store ------------------------------------------------------------------------------

def test_store_trades_delete_leaves_bars(tmp_path):
    df = pd.DataFrame({"ts": pd.to_datetime(["2026-01-02T15:00:00Z"], utc=True), "price": [1.0], "size": [1.0]})
    store.write_trades(tmp_path, "alpaca", "SPY", "2026-01-02", df)
    bar = tmp_path / "alpaca" / "SPY" / "1Min.parquet"
    bar.write_text("x")
    assert store.trade_days(tmp_path, "alpaca", "SPY") == ["2026-01-02"]
    assert store.trades_status(tmp_path)[0]["days"] == 1
    assert store.delete_trades(tmp_path, "alpaca", "SPY") == 1
    assert bar.exists() and store.trade_days(tmp_path, "alpaca", "SPY") == []


# -- fine-tune pairing, API ---------------------------------------------------------------------

def test_pair_new_dropped_paired():
    from stm.workspace.finetune import _pair
    b = pd.DataFrame([dict(symbol="A", side="long", entry_time="2026-01-05 10:00:00", exit_time="x", entry_price=1, exit_price=2, qty=1, pnl=1, r=1, exit_reason="s"),
                      dict(symbol="A", side="long", entry_time="2026-01-06 10:00:00", exit_time="x", entry_price=1, exit_price=2, qty=1, pnl=1, r=1, exit_reason="s")])
    f = pd.DataFrame([dict(symbol="A", side="long", entry_time="2026-01-05 10:00:00", exit_time="y", entry_price=1.1, exit_price=2, qty=1, pnl=1, r=1, exit_reason="s"),
                      dict(symbol="B", side="long", entry_time="2026-01-07 10:00:00", exit_time="y", entry_price=1, exit_price=2, qty=1, pnl=1, r=1, exit_reason="s")])
    rows = _pair(b, f)
    assert [(r["symbol"], r["status"]) for r in rows] == [("A", "paired"), ("A", "dropped"), ("B", "new")]
    assert rows[0]["bar_entry_price"] == 1 and rows[0]["entry_price"] == 1.1


def test_api_fine_endpoints_and_400_for_synthetic_run(tmp_path):
    from fastapi.testclient import TestClient
    from stm.api.server import create_app
    from test_api import wait

    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as c:
        mid = wait(c, c.post("/api/markets", json={"symbols": 2, "years": 1, "seed": 3}).json())
        mid = mid.get("id") or mid["market_id"]
        run = wait(c, c.post("/api/backtest", json={"strategy": "ema_cross_rsi", "market_id": mid, "intrabar": True}).json())["run_id"]
        r = c.post(f"/api/runs/{run}/fine-tune", json={})
        assert r.status_code == 400 and "real" in r.text.lower()
        assert c.post(f"/api/runs/{run}/fine-tune", json={"decision_mode": "bogus"}).status_code in (400, 422)
        assert c.get(f"/api/runs/{run}/fine-tune").status_code in (404, 400)
        assert c.get("/api/data/fine").json() == []
        assert c.delete("/api/data/fine").json() == {"deleted": 0}
        assert c.delete("/api/data/fine/SPY").json() == {"deleted": 0}
        assert c.post("/api/data/fetch", json={"symbols": ["NOPE"], "fine": True}).status_code == 400


# -- engine on covered days (tick replay) ------------------------------------------------------

def _real_market(rows):
    m = mk(rows)
    m.bars["AAA"]["timestamp"] = pd.bdate_range("2020-01-02", periods=len(rows))        # daily bar stamp = local midnight
    m.meta = {"kind": "real", "real": {"sources": ["alpaca"]}, "session": {"tz": "America/New_York"}}
    return m


def _write_day(root, day, prices):
    # RTH 09:30 NY = 14:30 UTC (January); one trade per second from the open
    ts = pd.Timestamp(f"{day} 14:30:00", tz="UTC") + pd.to_timedelta(np.arange(len(prices)), unit="s")
    store.write_trades(root, "alpaca", "AAA", day, pd.DataFrame({"ts": ts, "price": prices, "size": 1.0}))


def test_tick_replay_used_on_covered_day_only(tmp_path):
    rows = [(100, 101, 99, 100)] * 6
    _write_day(tmp_path, "2020-01-08", [100.0, 101.0, 100.5, 102.0, 99.0])
    kw = dict(intrabar=True, trades_root=str(tmp_path))
    s1, s2, s3 = Rec(), Rec(), Rec()
    r1 = go(_real_market(rows), s1, decision_mode="per_second", **kw)
    r2 = go(_real_market(rows), s2, decision_mode="fast", **kw)
    r0 = go(_real_market(rows), s3, intrabar=True)                         # no trade root: plain intrabar
    assert r1.config["used_ticks"] and r2.config["used_ticks"] and not r0.config["used_ticks"]
    day = pd.Timestamp("2020-01-08")
    bar_t = list(pd.bdate_range("2020-01-02", periods=6)).index(day)
    n_ps = sum(c[0] == bar_t for c in s1.calls)
    n_fast = sum(c[0] == bar_t for c in s2.calls)
    assert n_ps == 5 + 1 and n_fast == 4 + 1                                # 5 seconds with trades / 4 price changes, + close
    for t in range(5):                                                     # uncovered days equal the 1Min/4-point intrabar result
        if t != bar_t:
            assert [c for c in s1.calls if c[0] == t] == [c for c in s3.calls if c[0] == t]
    assert any("tick replay" in n for n in r1.notes)


def test_without_trade_data_modes_equal(tmp_path):
    rows = [(100, 101, 99, 100)] * 5
    a = go(_real_market(rows), Rec(2), intrabar=True, decision_mode="per_second", trades_root=str(tmp_path))
    b = go(_real_market(rows), Rec(2), intrabar=True, decision_mode="fast", trades_root=str(tmp_path))
    pd.testing.assert_frame_equal(a.trades, b.trades)
    assert not a.config["used_ticks"]


def test_fetch_trades_day_skips_present_and_stop_keeps_nothing_partial(tmp_path):
    class Fake:
        n = 0

        def trades(self, v, a, b, should_stop):
            Fake.n += 1
            if should_stop():
                return None
            return [{"t": "2020-01-08T14:31:00Z", "p": 10.0, "s": 5, "c": [" "]}]

    day = "2020-01-08"
    assert alpaca.fetch_trades_day(tmp_path, Fake(), "AAA", "AAA", day, lambda: True) == "stopped"
    assert store.trade_days(tmp_path, "alpaca", "AAA") == []              # cancelled: no partial file
    assert alpaca.fetch_trades_day(tmp_path, Fake(), "AAA", "AAA", day) == "done"
    n = Fake.n
    assert alpaca.fetch_trades_day(tmp_path, Fake(), "AAA", "AAA", day) == "skipped" and Fake.n == n


def test_trades_frame_drops_zero_and_sorts():
    rows = [{"t": "2020-01-08T14:32:00Z", "p": 10.0, "s": 5, "c": []}, {"t": "2020-01-08T14:31:00Z", "p": 11.0, "s": 5},
            {"t": "2020-01-08T14:33:00Z", "p": 0.0, "s": 5}, {"t": "2020-01-08T14:34:00Z", "p": 9.0, "s": 0}]
    d = alpaca.trades_frame(rows)
    assert list(d["price"]) == [11.0, 10.0]


def test_runs_row_keeps_tick_marker_with_user_note(ws, tmp_path):
    from stm.analytics import analyze
    from stm.workspace import runlog, runs
    rows = [(100, 101, 99, 100)] * 6
    _write_day(tmp_path, "2020-01-08", [100.0, 101.0, 100.5, 102.0, 99.0])
    m = _real_market(rows)
    res = go(m, Rec(), intrabar=True, trades_root=str(tmp_path))
    assert res.config["used_ticks"]
    runs.save_run(ws, res, analyze(res, m, baseline=False), market=m, notes="my own note")
    assert runlog.read_rows(ws.run_log_path)[-1]["used_ticks"] == "true"
