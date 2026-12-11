"""M5a (scalable window) and the M4 Market slider: static checks always, real-browser checks when Edge / Chrome exists
(headless, via tests/cdp_edge.py; skipped otherwise)."""

import json
import re
import time
from pathlib import Path

import pytest

import cdp_edge
import mdfix
from stm import config
from stm.api.server import start
from stm.generator import MarketSpec, generate, storage
from stm.marketdata import build
from stm.workspace.store import Store

UI = Path(__file__).resolve().parents[1] / "src" / "stm" / "ui"
TEMPLATES = sorted((UI / "templates").glob("*.html"))


def test_fit_js_loaded_first_and_viewport_meta():
    shell = (UI / "templates" / "shell.html").read_text(encoding="utf-8")
    scripts = re.findall(r'<script src="([^"]+)"', shell)
    assert scripts[0] == "/static/js/fit.js", scripts
    assert 'content="width=device-width, initial-scale=1"' in shell
    fit = (UI / "static" / "js" / "fit.js").read_text(encoding="utf-8")
    assert "720" in fit and "1280" in fit and "--s" in fit and "STM.scale" in fit


def test_css_stage_rules():
    css = ((UI / "static" / "css" / "app.css").read_text(encoding="utf-8")
           + (UI / "static" / "css" / "tokens.css").read_text(encoding="utf-8")).replace(" ", "")
    assert "scale(var(--s" in css and "overflow:hidden" in css
    assert "min-width:1300px" not in css                          # the old centred-frame rule is gone


def test_window_is_resizable_with_the_agreed_minimum():
    src = (UI.parent / "api" / "server.py").read_text(encoding="utf-8")
    assert "resizable=True" in src and "min_size=(1152, 648)" in src


def test_svgcharts_accepts_a_percent_height_and_no_chart_has_a_fixed_pixel_height():
    js = (UI / "static" / "js" / "svgcharts.js").read_text(encoding="utf-8")
    assert 'typeof heightPx === "number"' in js
    for t in TEMPLATES:
        txt = t.read_text(encoding="utf-8")
        for m in re.finditer(r'id="(chart[\w-]*|equity[\w-]*|regime[\w-]*)"[^>]*style="[^"]*(?<![-\w])height:\s*\d+px', txt):
            pytest.fail(f"{t.name}: fixed pixel height on chart container {m.group(1)}")


def test_hover_uses_layout_pixels_not_scaled_rect_values():
    js = (UI / "static" / "js" / "market.js").read_text(encoding="utf-8")
    body = js[js.index("function hover(e)"):js.index("function wireChart")]
    assert "offsetLeft" in body and "offsetWidth" in body and "getBoundingClientRect" not in body


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    home = tmp_path_factory.mktemp("uihome")
    st = Store.from_config(config.load(home))
    st.init()
    ds = build.datasets()["presets"]["real-us-stocks"]
    for i, s in enumerate([ds["benchmark"], *ds["symbols"]]):
        mdfix.put_daily(st.market_data_dir, "alpaca", s, i + 1, 100 + 4 * i, 0.01, 500, "us")
    storage.save(st, generate(MarketSpec(symbols=3, years=1, seed=1), st))
    srv, th, url, pf = start(home, None)
    yield url
    srv.should_exit = True
    th.join(10)


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    if cdp_edge.EDGE is None:
        pytest.skip("no Edge / Chrome found")
    proc, ws = cdp_edge.launch(str(tmp_path_factory.mktemp("edge")), port=9341)
    ws.call("Page.enable")
    yield ws
    proc.kill()


def _load(ws, url, w, h):
    ws.call("Emulation.setDeviceMetricsOverride", width=w, height=h, deviceScaleFactor=1, mobile=False)
    ws.call("Page.navigate", url=url)
    for _ in range(40):
        time.sleep(0.25)
        if cdp_edge.ev(ws, "document.readyState") == "complete" and cdp_edge.ev(ws, "!!document.querySelector('#chart svg')"):
            break


@pytest.mark.parametrize("w,h,scale", [(1280, 720, 1.0), (1920, 1080, 1.5), (1152, 648, 0.9), (1920, 720, 1.0)])
def test_market_screen_scales_without_scrollbars(server, browser, w, h, scale):
    _load(browser, server + "/market", w, h)
    d = json.loads(cdp_edge.ev(browser, """JSON.stringify({s: +getComputedStyle(document.documentElement).getPropertyValue('--s'),
        sw: document.documentElement.scrollWidth, sh: document.documentElement.scrollHeight, iw: innerWidth, ih: innerHeight,
        chart: document.getElementById('chart').getBoundingClientRect().width, side: document.querySelector('.side').offsetWidth})"""))
    assert d["s"] == pytest.approx(scale) and d["sw"] <= d["iw"] and d["sh"] <= d["ih"]
    assert d["side"] == 260                                          # side panels keep their width at any window size
    if (w, h) == (1920, 720):
        assert d["chart"] > 1500                                     # the main area took the extra width
    if (w, h) == (1920, 1080):
        assert d["chart"] == pytest.approx(950 * 1.5, rel=0.02)       # charts fill their cards at scale 1.5


@pytest.mark.parametrize("w,h", [(1280, 720), (1920, 1080)])
def test_hover_tooltip_sits_at_the_cursor_at_any_scale(server, browser, w, h):
    _load(browser, server + "/market", w, h)
    r = json.loads(cdp_edge.ev(browser, "JSON.stringify((()=>{const c=document.getElementById('chart').getBoundingClientRect(); return [c.left,c.top,c.width,c.height]})())"))
    for fx in (0.2, 0.5, 0.8):
        x, y = r[0] + r[2] * fx, r[1] + r[3] * 0.5
        browser.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        time.sleep(0.3)
        m = json.loads(cdp_edge.ev(browser, "JSON.stringify({c: document.getElementById('chart-cross').getBoundingClientRect().left, hidden: document.getElementById('chart-tip').hidden})"))
        assert not m["hidden"] and abs(m["c"] - x) < 12, (fx, m, x)


def test_every_screen_fits_the_window_at_1920(server, browser):
    for page in ("/market", "/strategy", "/backtest", "/robustness", "/robustness/risk", "/runs"):
        browser.call("Emulation.setDeviceMetricsOverride", width=1920, height=1080, deviceScaleFactor=1, mobile=False)
        browser.call("Page.navigate", url=server + page)
        time.sleep(2.0)
        d = json.loads(cdp_edge.ev(browser, "JSON.stringify({sw: document.documentElement.scrollWidth, sh: document.documentElement.scrollHeight})"))
        assert d["sw"] <= 1920 and d["sh"] <= 1080, (page, d)
