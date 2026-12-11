"""Spec market-simplify: intraweek / forex-hours markets, hybrid removal, API contract (no network)."""

import json
import time

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import mdfix
from stm import config
from stm.api.server import create_app
from stm.generator import MarketSpec, generate, storage, ticks as gt
from stm.generator.universe import ONE_SESSION_YEARS
from stm.marketdata import build, store
from stm.workspace.store import Store


def _wait(c, ref):
    for _ in range(600):
        j = c.get(ref["url"]).json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("timeout")


@pytest.fixture
def c(tmp_path, monkeypatch):
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as cl:
        cl.st = Store.from_config(config.load(tmp_path / "h"))
        yield cl


def _post(c, **body):
    r = c.post("/api/markets", json=body)
    return r, (_wait(c, r.json()) if r.status_code == 200 else None)


# AC1 --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [{"mix": 0.5}, {"intraday": True}, {"timeframe": "1Min"}])
def test_removed_fields_are_rejected(c, extra):
    assert c.post("/api/markets", json={"symbols": 2, "years": 1, **extra}).status_code in (400, 422)


def test_removed_fields_answer_400(c):
    assert c.post("/api/markets", json={"symbols": 2, "years": 1, "mix": 0.5}).status_code == 400


@pytest.mark.parametrize("body", [{"days": 0}, {"days": 6}, {"hours": 4}, {"preset": "fx_majors"},
                                  {"preset": "fx_majors", "hours": 25}, {"preset": "fx_majors", "hours": 4, "days": 1}])
def test_bad_days_hours_answer_400(c, body):
    assert c.post("/api/markets", json={"symbols": 2, **body}).status_code == 400


def test_presets_drop_hybrid_keys(c):
    for p in c.get("/api/presets").json():
        assert not {"synthetic", "calibrated", "hybrid_timeframes"} & set(p)


def _hybrid(c):
    m = generate(MarketSpec(preset="realistic", symbols=2, years=0.3, seed=1))
    m.meta["kind"] = "hybrid"
    storage.save(c.st, m)
    return m.id


def test_hybrid_saved_market_lists_unsupported(c):
    mid = _hybrid(c)
    assert next(x for x in c.get("/api/markets").json() if x["id"] == mid)["unsupported"] is True


def test_hybrid_saved_market_cannot_be_opened(c):
    assert c.get(f"/api/markets/{_hybrid(c)}/chart?symbol=SYM01").status_code >= 400


# AC2 / AC3 --------------------------------------------------------------------------------------------------------
def test_synthetic_intraweek_ticks_match_bars(c):
    r, j = _post(c, symbols=3, seed=7, days=3)
    assert j["status"] == "done", j
    mid = j["result"]["market_id"]
    meta = json.loads((c.st.market_dir(mid) / "meta.json").read_text())
    assert meta["timeframe"] == "1Min" and meta["n_days"] == 3 and meta["mode"] == "intraday"
    m = storage.load(c.st, mid)
    gt.check(m, m.ticks, m.quotes)
    assert len(next(iter(m.bars.values()))) == 3 * 390


def test_synthetic_five_sessions_accepted(c):
    r, j = _post(c, symbols=2, seed=3, days=5)
    assert j["status"] == "done", j
    m = storage.load(c.st, j["result"]["market_id"])
    assert m.meta["n_days"] == 5 and m.meta["timeframe"] == "1Min"
    assert len(next(iter(m.bars.values()))) == 5 * 390


def test_daily_unchanged_for_same_seed(c):
    r, j = _post(c, symbols=3, years=1, seed=5)
    mid = j["result"]["market_id"]
    ref = generate(MarketSpec(preset="realistic", symbols=3, years=1, seed=5, timeframe="1Day"))
    got = storage.load_bars(c.st, mid, "SYM01")
    pd.testing.assert_frame_equal(got.reset_index(drop=True), ref.bars["SYM01"].reset_index(drop=True), check_dtype=False)


def _stock_days(root, tr_days, bars_days=("2024-03-04", "2024-03-05", "2024-03-06")):
    ds = build.datasets()
    names = ["SPY", *ds["presets"]["real-us-stocks"]["symbols"]]
    for i, s in enumerate(names):
        mdfix.put_us(root, s, list(pd.bdate_range(bars_days[0], bars_days[-1])), seed=i + 1, start=100 + i)
        for d in tr_days:
            tr = pd.DataFrame({"ts": pd.to_datetime([f"{d} 14:31:00"], utc=True), "price": [100.0], "size": [10.0]})
            store.write_trades(root, "alpaca", s, d, tr)


def test_real_intraweek_builds_from_consecutive_days(ws):
    _stock_days(ws.market_data_dir, ["2024-03-04", "2024-03-05", "2024-03-06"])
    m = build.build_market(ws, "real-us-stocks", "1Min", day="2024-03-06", days=3)
    assert m.meta["n_days"] == 3 and m.meta["timeframe"] == "1Min"
    assert len(m.bars["SPY" if "SPY" in m.bars else "INDEX"]) == 3 * 390


def test_real_intraweek_missing_day_names_it(ws):
    _stock_days(ws.market_data_dir, ["2024-03-06"])
    with pytest.raises(build.DataMissing, match="2024-03-05"):
        build.build_market(ws, "real-us-stocks", "1Min", day="2024-03-06", days=2)


# AC4 --------------------------------------------------------------------------------------------------------------
def test_forex_hours_crop_synthetic(c):
    r, j = _post(c, preset="fx_majors", symbols=2, seed=3, hours=4, start="2025-11-17")
    assert j["status"] == "done", j
    mid = j["result"]["market_id"]
    m = storage.load(c.st, mid)
    ts = m.bars["EURUSD"]["timestamp"]
    assert ts.iloc[-1] - ts.iloc[0] < pd.Timedelta(hours=4) and len(ts) == 240
    cut = ts.iloc[0] + pd.Timedelta(hours=4)
    for d in (m.ticks, m.quotes):
        for df in d.values():
            assert (df["ts"] < cut).all() and len(df)
    gt.check(m, m.ticks, m.quotes)


def test_cli_days_hours_and_mix_removed(tmp_path):
    from typer.testing import CliRunner
    from stm.workspace.cli import app
    r = CliRunner()
    h = str(tmp_path)
    assert r.invoke(app, ["market", "new", "--symbols", "2", "--days", "2", "--home", h]).exit_code == 0
    assert r.invoke(app, ["market", "new", "--preset", "fx_majors", "--symbols", "2", "--hours", "2", "--home", h]).exit_code == 0
    assert r.invoke(app, ["market", "new", "--mix", "0.5", "--home", h]).exit_code != 0
    assert r.invoke(app, ["market", "new", "--days", "9", "--home", h]).exit_code != 0
    assert r.invoke(app, ["market", "new", "--symbols", "2", "--days", "6", "--home", h]).exit_code != 0
    assert r.invoke(app, ["market", "new", "--symbols", "2", "--days", "5", "--home", h]).exit_code == 0


# M6 static checks: template / JS / CSS
def _ui(*p):
    from pathlib import Path
    import stm
    return (Path(stm.__file__).parent / "ui").joinpath(*p).read_text(encoding="utf-8")


def test_market_tweaks_static():
    import re
    js, html, css = _ui("static", "js", "market.js"), _ui("templates", "market.html"), _ui("static", "css", "app.css")
    stops = re.search(r"STOCK_STOPS = \[(.*?)\];", js).group(1)
    assert stops.count("{") == 13 and "15" not in stops and "20" not in stops
    assert re.findall(r"y: (\d+) \}", stops)[-1] == "10" and "STOCK_DEFAULT = 12" in js
    assert "f-seed" not in html and "f-seed" not in js and "Math.random() * 2 ** 31" in js.replace("2**31", "2 ** 31")
    for gone in ("inject", "shock-state", "parseShocks", "shockLabel"):
        assert gone not in js and gone not in html
    assert 'id="rnd-shocks"' in html and "shocks: false" in js
    assert 'data-hours="0.25"' in html and 'data-hours="0.0833"' in html and 'id="r-1d"' in html
    assert re.search(r"minBars = .*\? 5 : 20", js) and ".side.narrow" not in css
    assert not re.search(r"\.side[^{]*\{[^}]*width:\s*220px", css)
    for t in ("risk", "strategy"):
        assert "narrow" not in _ui("templates", t + ".html")


# retest loop 1 ---------------------------------------------------------------------------------------------------
def test_hybrid_get_400_but_delete_and_export_still_work(c):
    mid = _hybrid(c)
    assert c.get(f"/api/markets/{mid}").status_code == 400
    assert c.post(f"/api/markets/{mid}/export", json={}).status_code == 200
    assert c.delete(f"/api/markets/{mid}").json() == {"deleted": mid}
    assert all(x["id"] != mid for x in c.get("/api/markets").json())


def test_normal_market_routes_unchanged(c):
    r, j = _post(c, symbols=2, years=0.3, seed=1)
    mid = j["result"]["market_id"]
    assert c.get(f"/api/markets/{mid}").status_code == 200
    assert c.get(f"/api/markets/{mid}/chart?symbol=SYM01").status_code == 200
    assert c.get("/api/markets/nope").status_code in (400, 404)


def test_fine_status_rows_carry_sessions_and_skip_holidays(c):
    _stock_days(c.st.market_data_dir, ["2024-03-06"])
    rows = c.get("/api/data/fine").json()
    r = next(x for x in rows if x["day"] == "2024-03-06")
    assert {"day", "symbols", "symbol_list", "quotes"} <= set(r)               # old consumers' keys stay
    assert r["sessions"][-1] == "2024-03-06" and len(r["sessions"]) <= 4 and r["sessions"] == sorted(r["sessions"])


def test_real_forex_hours_crop_on_fixtures(ws):
    from test_asset_modes import _put_fx_day
    from stm.marketdata import fxdata
    _put_fx_day(ws.market_data_dir)
    m = build.build_market(ws, "real-fx-majors", "1Min", day="2025-11-21")
    gt.crop_hours(m, 2)
    for s in m.bars:
        ts = m.bars[s]["timestamp"]
        assert len(ts) == 120 and ts.iloc[-1] - ts.iloc[0] < pd.Timedelta(hours=2)
    cut = m.bars["EURUSD"]["timestamp"].iloc[0] + pd.Timedelta(hours=2)
    for d in (m.ticks, m.quotes):
        for df in d.values():
            assert len(df) and (df["ts"] < cut).all()
    assert m.meta["hours"] == 2 and m.meta["n_bars"] == 120
