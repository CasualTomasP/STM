"""Spec asset-modes API side (acceptance 1, 3, 4, 7, 11): fetch / fine / depth routes, instrument on runs, markets list."""

import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import mdfix
from stm import config
from stm.api.server import create_app
from stm.generator import MarketSpec, generate, storage
from stm.generator import ticks as gt
from stm.generator.universe import ONE_SESSION_YEARS
from stm.marketdata import build, fxdata, store
from stm.workspace.store import Store

DAY = "2024-03-05"


def _wait(c, ref):
    for _ in range(300):
        j = c.get(ref["url"]).json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("timeout")


@pytest.fixture
def c(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for k in ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN", "CTRADER_REFRESH_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as cl:
        cl.root = tmp_path / "h" / "market_data"
        cl.st = Store.from_config(config.load(tmp_path / "h"))
        yield cl


def test_stock_fetch_fine_passes_day_and_quotes(c, monkeypatch):
    seen = {}

    def fake(root, symbols, days, **kw):
        seen.update(symbols=list(symbols), days=days, day_list=kw.get("day_list"), quotes=kw.get("quotes"))
        return {"done": 1, "skipped": 0, "incomplete": 0, "failed": [], "stopped": False, "total": 1,
                "quotes": {"done": 1, "skipped": 0, "incomplete": 0}}
    monkeypatch.setattr(build, "fetch_fine", fake)
    r = c.post("/api/data/fetch", json={"symbols": ["AAPL"], "fine": True, "day": DAY, "quotes": True})
    assert r.status_code == 200 and _wait(c, r.json())["status"] == "done"
    assert seen["day_list"] == [DAY] and seen["quotes"] is True
    r = c.post("/api/data/fetch", json={"symbols": ["AAPL"], "fine": True, "day": DAY})
    _wait(c, r.json())
    assert seen["quotes"] is False                                   # quotes are opt-in per download


def test_forex_fetch_needs_a_day_and_credentials_and_defaults_to_ctrader(c):
    r = c.post("/api/data/fetch", json={"symbols": ["EURUSD"]})
    assert r.status_code == 400 and "day" in r.text
    r = c.post("/api/data/fetch", json={"symbols": ["EURUSD"], "day": "2025-11-21"})
    assert r.status_code == 400 and "CTRADER_CLIENT_ID" in r.text     # default source is cTrader, no silent Dukascopy
    assert not (c.root / "dukascopy").exists()


def test_forex_fine_rows_options_depth_and_delete(c):
    assert c.get("/api/data/fine?asset=forex").json() == []
    assert c.get("/api/data/depth").json() == {"days": 0, "gap_days": 0}
    day = c.get("/api/data/fine/options?asset=forex").json()[0]       # a finished recent session
    start, _ = fxdata.window(day)
    df = pd.DataFrame({"ts": pd.to_datetime([start + pd.Timedelta(seconds=5)], utc=True).as_unit("ns"), "bid": [1.1], "ask": [1.1002]})
    for p in ("EURUSD", "GBPUSD"):
        fxdata.write_ticks(c.root, "ctrader", p, day, df)
    rows = c.get("/api/data/fine?asset=forex").json()
    assert rows == [{"day": day, "symbols": 2, "symbol_list": ["EURUSD", "GBPUSD"], "quotes": False}]
    opts = c.get("/api/data/fine/options?asset=forex").json()
    assert day in opts and len(opts) <= 10 and opts == sorted(opts, reverse=True)   # a partial day is still offered
    dep = c.root / "ctrader" / "EURUSD" / "depth"
    dep.mkdir(parents=True)
    pd.DataFrame({"ts": pd.to_datetime([f"{day} 10:00"], utc=True), "op": ["add"], "id": [1], "side": ["bid"],
                  "price": [1.1], "size": [1.0]}).to_parquet(dep / f"{day}.parquet")
    (dep / "gaps.json").write_text('{"gaps": [{"start": "%sT10:00:00.000Z", "end": "%sT10:01:00.000Z"}]}' % (day, day))
    assert c.get("/api/data/depth").json() == {"days": 1, "gap_days": 1}
    assert c.delete(f"/api/data/fine?asset=forex&day={day}").json()["deleted"] == 2
    assert (dep / f"{day}.parquet").is_file()                    # depth is not tick data: kept
    assert c.get("/api/data/fine?asset=forex").json() == []


def test_stock_fine_rows_and_options(c):
    days = mdfix.bdays("2024-03-04", 3)
    ds = build.datasets()["presets"]["real-us-stocks"]
    for i, s in enumerate([ds["benchmark"], *ds["symbols"]]):
        mdfix.put_us(c.root, s, days, seed=i + 1)
    ts = pd.DataFrame({"ts": pd.to_datetime([f"{DAY} 14:31"], utc=True), "price": [1.0], "size": [1.0]})
    store.write_trades(c.root, "alpaca", "AAPL", DAY, ts)
    store.write_trades(c.root, "alpaca", "MSFT", DAY, ts)
    store.write_quotes(c.root, "alpaca", "AAPL", DAY, pd.DataFrame({"ts": ts["ts"], "bid": [1.0], "ask": [1.1], "bid_size": 1.0, "ask_size": 1.0}))
    rows = c.get("/api/data/fine").json()
    assert rows[0]["day"] == DAY and rows[0]["symbols"] == 2 and rows[0]["quotes"] is False   # MSFT has no quotes: not "all"
    opts = c.get("/api/data/fine/options").json()
    assert 0 < len(opts) <= 10 and opts == sorted(opts, reverse=True) and DAY not in opts


def test_markets_list_has_asset_mode_and_flags_old_forex_unsupported(c):
    syn = generate(MarketSpec(symbols=2, years=0.05, seed=1))
    intra = generate(MarketSpec(symbols=2, years=ONE_SESSION_YEARS, seed=1, timeframe="5Min"))
    intra.ticks, intra.quotes = gt.generate(intra)
    fx = generate(MarketSpec(preset="fx_majors", symbols=3, years=ONE_SESSION_YEARS, seed=1, timeframe="1Hour"))
    fx.ticks, fx.quotes = gt.generate(fx)
    old = generate(MarketSpec(symbols=2, years=0.05, seed=2))
    old.meta.pop("asset", None)
    old.meta["spec"]["preset"] = "real-eurusd"
    old.meta["id"] = old.id = "real-eurusd-1Day-20200101-20200301-abc123"
    for m in (syn, intra, fx, old):
        storage.save(c.st, m)
    got = {m["id"]: m for m in c.get("/api/markets").json()}
    assert (got[syn.id]["asset"], got[syn.id]["mode"], got[syn.id]["unsupported"]) == ("stocks", "daily", False)
    assert (got[intra.id]["asset"], got[intra.id]["mode"]) == ("stocks", "intraday")
    assert (got[fx.id]["asset"], got[fx.id]["mode"]) == ("forex", "intraday")
    assert got[old.id]["asset"] == "forex" and got[old.id]["unsupported"] is True
    assert c.get(f"/api/markets/{intra.id}").status_code == 200


def test_presets_list_has_forex_real_and_synthetic(c):
    ps = {p["name"]: p for p in c.get("/api/presets").json()}
    assert ps["real-fx-majors"]["class"] == "forex" and ps["fx_majors"]["session"] == "fx"
    assert len(ps["real-fx-majors"]["symbols"]) == 7 and not ps["real-fx-majors"].get("benchmark")


def test_backtest_instrument_cfd_is_tagged_and_forex_forces_fx(c):
    syn = generate(MarketSpec(symbols=2, years=0.3, seed=3))
    storage.save(c.st, syn)
    fx = generate(MarketSpec(preset="fx_majors", symbols=2, years=ONE_SESSION_YEARS, seed=1, timeframe="1Hour"))
    fx.ticks, fx.quotes = gt.generate(fx)
    storage.save(c.st, fx)
    body = {"strategy": "ema_cross_rsi", "market_id": syn.id, "instrument": "cfd", "baseline": False}
    j = _wait(c, c.post("/api/backtest", json=body).json())
    assert j["status"] == "done", j
    runs = c.get("/api/runs").json()
    assert "CFD" in str(runs)                                           # muted CFD tag in the Runs table
    j = _wait(c, c.post("/api/backtest", json={**body, "market_id": fx.id, "instrument": "shares"}).json())
    assert j["status"] == "done", j
    assert "FX" in str(c.get("/api/runs").json())
    r = c.post("/api/backtest", json={**body, "instrument": "bogus"})
    assert r.status_code == 400
