"""Spec asset-modes acceptance 10: the Market switches, per-state controls, saved-markets filter, tick UI rule, forex
Backtest switch (headless Edge / Chrome through tests/cdp_edge.py; skipped when there is no browser)."""

import json
import time
from pathlib import Path

import pandas as pd
import pytest

import cdp_edge
import mdfix
from stm import config
from stm.api.server import start
from stm.generator import MarketSpec, generate, storage
from stm.generator import ticks as gt
from stm.generator.universe import ONE_SESSION_YEARS
from stm.marketdata import build, fxdata, store
from stm.workspace.store import Store

UI = Path(__file__).resolve().parents[1] / "src" / "stm" / "ui"
DAY = "2024-03-05"


def _fx_day(root):
    start, _ = fxdata.window("2025-11-21")
    df = pd.DataFrame({"ts": pd.to_datetime([start + pd.Timedelta(seconds=5)], utc=True).as_unit("ns"), "bid": [1.1], "ask": [1.1002]})
    for p in fxdata.MAJORS:
        fxdata.write_ticks(root, "ctrader", p, "2025-11-21", df)


@pytest.fixture(scope="module")
def ids(tmp_path_factory):
    home = tmp_path_factory.mktemp("uimodes")
    st = Store.from_config(config.load(home))
    st.init()
    ds = build.datasets()["presets"]["real-us-stocks"]
    for i, s in enumerate([ds["benchmark"], *ds["symbols"]]):
        mdfix.put_daily(st.market_data_dir, "alpaca", s, i + 1, 100 + 4 * i, 0.01, 300, "us")
        tr = pd.DataFrame({"ts": pd.to_datetime([f"{DAY} 14:31"], utc=True), "price": [1.0], "size": [1.0]})
        store.write_trades(st.market_data_dir, "alpaca", s, DAY, tr)
    _fx_day(st.market_data_dir)
    out = {}
    daily = generate(MarketSpec(symbols=3, years=1, seed=1), st)
    intra = generate(MarketSpec(symbols=2, years=ONE_SESSION_YEARS, seed=1, timeframe="5Min"), st)
    intra.ticks, intra.quotes = gt.generate(intra)
    fx = generate(MarketSpec(preset="fx_majors", symbols=3, years=ONE_SESSION_YEARS, seed=1, timeframe="1Hour"), st)
    fx.ticks, fx.quotes = gt.generate(fx)
    old = generate(MarketSpec(symbols=2, years=0.05, seed=2), st)
    old.meta.pop("asset", None)
    old.meta["spec"]["preset"] = "real-eurusd"
    old.meta["id"] = old.id = "real-eurusd-1Day-20200101-20200301-abc123"
    for k, m in (("daily", daily), ("intra", intra), ("fx", fx), ("old", old)):
        storage.save(st, m)
        out[k] = m.id
    srv, th, url, pf = start(home, None)
    out["url"] = url
    yield out
    srv.should_exit = True
    th.join(10)


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    if cdp_edge.EDGE is None:
        pytest.skip("no Edge / Chrome found")
    proc, ws = cdp_edge.launch(str(tmp_path_factory.mktemp("edgemodes")), port=9342)
    ws.call("Page.enable")
    yield ws
    proc.kill()


def js(ws, expr):
    return json.loads(cdp_edge.ev(ws, f"JSON.stringify({expr})"))


def load(ws, url):
    ws.call("Emulation.setDeviceMetricsOverride", width=1280, height=720, deviceScaleFactor=1, mobile=False)
    ws.call("Page.navigate", url=url)
    for _ in range(60):
        time.sleep(0.25)
        if cdp_edge.ev(ws, "document.readyState") == "complete" and cdp_edge.ev(ws, "!!document.querySelector('#seg-asset')"):
            break
    cdp_edge.ev(ws, "localStorage.clear(); sessionStorage.clear()")
    ws.call("Page.navigate", url=url)                                    # again, with no remembered state
    for _ in range(60):
        time.sleep(0.25)
        if cdp_edge.ev(ws, "document.readyState") == "complete" and cdp_edge.ev(ws, "!!document.querySelector('#seg-asset')"):
            break
    time.sleep(0.8)


def click(ws, group, v):
    cdp_edge.ev(ws, f"document.querySelector('#{group} [data-v=\"{v}\"]').click()")
    time.sleep(0.6)


def key(ws, k):
    code = {"ArrowRight": 39, "ArrowLeft": 37, "ArrowDown": 40, "ArrowUp": 38, "Home": 36, "End": 35}[k]
    for t in ("keyDown", "keyUp"):
        ws.call("Input.dispatchKeyEvent", type=t, key=k, code=k, windowsVirtualKeyCode=code, nativeVirtualKeyCode=code)
    time.sleep(0.5)


VIS = "(id)=>{const e=document.getElementById(id); return !!e && !e.hidden && !e.closest('[hidden]') && e.offsetParent!==null}"


def state(ws):
    return js(ws, """(()=>{const v=%s; const o={};
      for (const id of ['seg-src','real-box','syn-box','preset','f-syms','day-box','shock-box','tick-section','depth-line','regimes-card','strip','legend']) o[id]=v(id);
      o.gen=document.getElementById('gen').textContent;
      o.asset=document.querySelector('#seg-asset [aria-checked=true]').dataset.v; return o})()""" % VIS)


def test_switches_are_radiogroups_32px_with_one_tab_stop(ids, browser):
    load(browser, ids["url"] + "/market")
    d = js(browser, """(()=>{const g=(id)=>{const e=document.getElementById(id);const bs=[...e.querySelectorAll('button')];
      return {role:e.getAttribute('role'), label:e.getAttribute('aria-label'), roles:bs.map(b=>b.getAttribute('role')),
              checked:bs.map(b=>b.getAttribute('aria-checked')), tab:bs.map(b=>b.tabIndex), h:bs.map(b=>b.getBoundingClientRect().height),
              w:bs.map(b=>b.getBoundingClientRect().width)}};
      return {a:g('seg-asset'), m:g('seg-src'), s:g('seg-src')}})()""")
    for k, label in (("a", "Asset class"), ("m", "Data source")):
        g = d[k]
        assert g["role"] == "radiogroup" and g["roles"] == ["radio", "radio"] and sorted(g["checked"]) == ["false", "true"]
        assert sorted(g["tab"]) == [-1, 0]                               # roving tabindex: one tab stop per group
        assert all(abs(h - 32) < 1.0 for h in g["h"]) and abs(g["w"][0] - g["w"][1]) < 2     # 32 px, flex:1
        if label:
            assert g["label"] == label
    assert d["s"]["label"] == "Data source" and d["s"]["role"] == "radiogroup"
    css = (UI / "static" / "css" / "app.css").read_text(encoding="utf-8").replace(" ", "")
    assert ".seg.zbtn{flex:1;height:32px;}" in css


def test_arrow_home_end_keys_move_and_select_and_focus_stays(ids, browser):
    load(browser, ids["url"] + "/market")
    cdp_edge.ev(browser, "document.querySelector('#seg-asset [aria-checked=true]').focus()")
    key(browser, "ArrowRight")
    assert js(browser, "[document.activeElement.dataset.v, document.querySelector('#seg-asset [aria-checked=true]').dataset.v]") == ["forex", "forex"]
    assert js(browser, "document.getElementById('seg-src').offsetParent !== null")     # same Build layout for forex
    key(browser, "ArrowRight")                                          # wraps to the first
    assert js(browser, "document.activeElement.dataset.v") == "stocks"
    key(browser, "End")
    assert js(browser, "document.activeElement.dataset.v") == "forex"
    key(browser, "Home")
    assert js(browser, "document.activeElement.dataset.v") == "stocks"
    key(browser, "ArrowLeft")
    assert js(browser, "document.activeElement.dataset.v") == "forex"
    key(browser, "ArrowUp")
    assert js(browser, "document.activeElement.dataset.v") == "stocks"
    key(browser, "ArrowDown")
    assert js(browser, "document.activeElement.dataset.v") == "forex"


def test_real_intraday_day_select_lists_downloaded_days_and_gates_build(ids, browser):
    load(browser, ids["url"] + "/market")
    click(browser, "seg-src", "real")
    cdp_edge.ev(browser, "(()=>{const l=document.getElementById('len'); l.value=0; l.dispatchEvent(new Event('input',{bubbles:true}))})()")   # first stop: 1 day (Intraweek)
    time.sleep(0.6)
    d = js(browser, """({opts:[...document.querySelectorAll('#day option')].map(o=>o.textContent), dis:document.getElementById('day').disabled,
                        gen:document.getElementById('gen').disabled, est:document.getElementById('tick-est').textContent,
                        list:document.getElementById('tick-list').textContent, dl:[...document.querySelectorAll('#tick-day option')].length})""")
    assert d["opts"] == ["Tue 5 Mar 2024"] and not d["dis"] and not d["gen"]
    assert "5 Mar 2024" in d["list"] and "21 symbols" in d["list"] and "20 stocks" in d["est"]
    assert 0 < d["dl"] <= 10


def test_saved_markets_filter_follows_asset_only(ids, browser):
    load(browser, ids["url"] + "/market")
    rows = lambda: js(browser, "[...document.querySelectorAll('#saved .saved-row')].map(r=>[r.dataset.id||null, r.getAttribute('aria-disabled'), r.textContent])")
    found = lambda i: [r for r in rows() if r[0] == ids[i]]
    assert found("daily") and found("intra") and not found("fx") and not found("old")         # Stocks: daily and intraweek together
    click(browser, "seg-asset", "forex")
    assert found("fx") and not found("intra") and not found("daily")
    unsupported = [r for r in rows() if r[1] == "true"]
    assert len(unsupported) == 1 and "Unsupported" in unsupported[0][2] and unsupported[0][0] is None      # disabled, not clickable
    cdp_edge.ev(browser, "document.querySelector('#saved .saved-row[aria-disabled]').click()")
    time.sleep(0.4)
    assert js(browser, "document.querySelector('#seg-asset [aria-checked=true]').dataset.v") == "forex"


def test_opening_a_market_of_another_kind_moves_the_switches(ids, browser):
    load(browser, ids["url"] + "/market?market=" + ids["fx"])
    time.sleep(1.0)
    s = state(browser)
    assert s["asset"] == "forex" and not s["regimes-card"] and not s["strip"]
    assert "INDEX" not in js(browser, "[...document.querySelectorAll('#sym option')].map(o=>o.textContent)")
    load(browser, ids["url"] + "/market?market=" + ids["intra"])
    time.sleep(1.0)
    s = state(browser)
    assert s["asset"] == "stocks" and s["seg-src"] and s["regimes-card"] and not s["tick-section"]


def test_backtest_instrument_switch_forex_disabled_and_cfd_enabled(ids, browser):
    load(browser, ids["url"] + "/backtest?market=" + ids["daily"])
    time.sleep(1.5)
    d = js(browser, "({dis:[...document.querySelectorAll('#instr [role=radio]')].map(b=>b.disabled), h:[...document.querySelectorAll('#instr button')].map(b=>b.getBoundingClientRect().height), comm:document.getElementById('comm').disabled})")
    assert d["dis"] == [False, False] and not d["comm"] and all(abs(h - 32) < 1 for h in d["h"])
    cdp_edge.ev(browser, "document.querySelector('#instr [data-v=cfd]').click()")
    time.sleep(0.4)
    d = js(browser, "({link:!document.getElementById('cfd-link').hidden, comm:document.getElementById('comm').disabled, sub:document.getElementById('instr-sub').textContent})")
    assert d["link"] and not d["comm"] and "financing" in d["sub"]                  # the Commission slider stays enabled in CFD
    load(browser, ids["url"] + "/backtest?market=" + ids["fx"])
    time.sleep(1.5)
    d = js(browser, "({dis:[...document.querySelectorAll('#instr [role=radio]')].map(b=>b.disabled), title:document.getElementById('instr').dataset.tip, sub:document.getElementById('instr-sub').textContent, link:document.getElementById('cfd-link').hidden})")
    assert d["dis"] == [True, True] and d["title"] == "Forex always uses spread and swap." and d["link"]
    assert d["sub"].startswith("Forex:")


def test_risk_screen_has_cfd_and_fx_cost_groups(ids, browser):
    load(browser, ids["url"] + "/robustness/risk")
    time.sleep(1.5)
    txt = cdp_edge.ev(browser, "document.body.innerText")
    assert "CFD costs" in txt and "FX costs" in txt
