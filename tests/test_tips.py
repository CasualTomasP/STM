"""Spec tooltips acceptance 1-4 in headless Edge / Chrome (tests/cdp_edge.py; skipped without a browser)."""

import json
import time

import pytest

import cdp_edge
from stm import config
from stm.api.server import start
from stm.workspace.store import Store


@pytest.fixture(scope="module")
def url(tmp_path_factory):
    home = tmp_path_factory.mktemp("tips")
    Store.from_config(config.load(home)).init()
    srv, th, u, pf = start(home, None)
    yield u.rstrip("/")
    srv.should_exit = True
    th.join(10)


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    if cdp_edge.EDGE is None:
        pytest.skip("no Edge / Chrome found")
    proc, w = cdp_edge.launch(str(tmp_path_factory.mktemp("edgetips")), port=9343)
    w.call("Page.enable")
    yield w
    proc.kill()


def js(w, expr):
    return json.loads(cdp_edge.ev(w, f"JSON.stringify({expr})"))


def load(w, u):
    w.call("Emulation.setDeviceMetricsOverride", width=1280, height=720, deviceScaleFactor=1, mobile=False)
    w.call("Page.navigate", url=u)
    for _ in range(60):
        time.sleep(0.25)
        if cdp_edge.ev(w, "document.readyState") == "complete" and cdp_edge.ev(w, "!!document.getElementById('tipcloud')"):
            break
    time.sleep(0.8)


def over(w, sel):
    cdp_edge.ev(w, f"document.querySelector({sel!r}).dispatchEvent(new MouseEvent('mouseover',{{bubbles:true}}))")


def ctrl(w, down):
    cdp_edge.ev(w, f"document.dispatchEvent(new KeyboardEvent('{'keydown' if down else 'keyup'}',{{key:'Control',bubbles:true}}))")


CLOUD = "(()=>{const c=document.getElementById('tipcloud');return c.classList.contains('show')?c.textContent:''})()"


def test_hover_ctrl_persist_and_no_title(ws, url):
    load(ws, url + "/robustness/risk")
    cdp_edge.ev(ws, "localStorage.clear()")
    load(ws, url + "/robustness/risk")
    assert js(ws, "document.querySelectorAll('.tip').length") == 0                 # AC2: no "i" buttons
    assert js(ws, "document.querySelectorAll('[title]:not(#tipcloud)').length") == 0   # AC4
    over(ws, "#apply")
    time.sleep(0.7)
    assert "backtest" in js(ws, CLOUD)                                              # AC1 hover
    cdp_edge.ev(ws, "document.getElementById('hints-pill').click()")               # Hints off
    assert js(ws, CLOUD) == ""
    over(ws, "#new")
    time.sleep(0.7)
    assert js(ws, CLOUD) == ""                                                      # AC3: off -> no hover cloud
    ctrl(ws, True)
    assert js(ws, CLOUD) != ""                                                      # Ctrl shows at once
    ctrl(ws, False)
    assert js(ws, CLOUD) == ""
    load(ws, url + "/backtest")                                                     # survives reload + screen change
    assert js(ws, "document.getElementById('hints-pill').getAttribute('aria-pressed')") == "false"


def test_stale_cloud_and_disabled(ws, url):
    load(ws, url + "/backtest")
    cdp_edge.ev(ws, "localStorage.setItem('stm.hints','1')")
    load(ws, url + "/backtest")
    over(ws, "#run")
    time.sleep(0.7)
    assert js(ws, CLOUD) != ""
    cdp_edge.ev(ws, "document.querySelector('#run').remove()")                      # element removed under the pointer
    cdp_edge.ev(ws, "document.querySelector('#slip').dispatchEvent(new MouseEvent('mouseout',{bubbles:true,relatedTarget:null}))")
    assert js(ws, CLOUD) == ""
    r = js(ws, "['#ft-open','#comm'].map(s=>{const e=document.querySelector(s);return e?[s,e.disabled,!!e.closest('[data-tip]')]:[s,'missing']})")
    print(r)


def move(w, sel):
    cdp_edge.ev(w, f"document.querySelector({sel!r}).scrollIntoView({{block:'center'}})")
    time.sleep(0.2)
    r = js(w, f"(()=>{{const b=document.querySelector({sel!r}).getBoundingClientRect();return [b.x+b.width/2,b.y+b.height/2]}})()")
    w.call("Input.dispatchMouseEvent", type="mouseMoved", x=1, y=1)
    w.call("Input.dispatchMouseEvent", type="mouseMoved", x=r[0], y=r[1])
    time.sleep(0.8)


def test_disabled_real_mouse(ws, url):
    load(ws, url + "/backtest")
    for s in ("#run", "#ft-open", "#comm", "#slip"):
        print(s, js(ws, f"[document.querySelector({s!r}).disabled, document.querySelector({s!r}).dataset.tip||null]"))
        move(ws, s)
        print("  cloud:", js(ws, CLOUD))



def test_param_help(ws, url):
    load(ws, url + "/backtest")
    time.sleep(1)
    tips = js(ws, "[...document.querySelectorAll('#params [data-tip], #params [title]')].map(e=>e.dataset.tip||'')")
    print(tips)
    assert any("200-bar" in t for t in tips)      # use_gate help
    assert all(t for t in tips)



def test_disabled_controls_show_cloud(ws, url):
    load(ws, url + "/backtest")
    cdp_edge.ev(ws, "localStorage.setItem('stm.hints','1')")
    load(ws, url + "/backtest")
    assert js(ws, "document.getElementById('ft-open').disabled")
    cdp_edge.ev(ws, "document.getElementById('ft-open').hidden=false")             # hidden without an intraday market
    move(ws, "#ft-open")                                                            # finding 1: real mouse over a disabled button
    assert "backtest" in js(ws, CLOUD).lower()
    # finding 2: a disabled Shares/CFD button hands the hover to #instr's own data-tip
    cdp_edge.ev(ws, "const i=document.getElementById('instr');i.dataset.tip='FOREXTIP';i.querySelector('.zbtn').disabled=true")
    move(ws, "#instr .zbtn")
    assert js(ws, CLOUD) == "FOREXTIP"

def test_enabled_ft_open_own_hint(ws, url):
    load(ws, url + "/backtest")
    cdp_edge.ev(ws, "localStorage.setItem('stm.hints','1')")
    load(ws, url + "/backtest")
    cdp_edge.ev(ws, "const b=document.getElementById('ft-open');b.hidden=false;b.disabled=false;document.getElementById('ft-wrap').title='';window.__c=0;b.addEventListener('click',()=>window.__c++)")
    move(ws, "#ft-open")
    assert "last 5 days" in js(ws, CLOUD)
    r = js(ws, "(()=>{const b=document.getElementById('ft-open').getBoundingClientRect();return [b.x+b.width/2,b.y+b.height/2]})()")
    for t in ("mousePressed", "mouseReleased"):
        ws.call("Input.dispatchMouseEvent", type=t, x=r[0], y=r[1], button="left", clickCount=1)
    assert js(ws, "window.__c") == 1
