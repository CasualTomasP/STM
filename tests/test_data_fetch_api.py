"""POST /api/data/fetch with build.fetch monkeypatched."""
import threading
import time

from fastapi.testclient import TestClient

from stm.api.server import create_app
from stm.marketdata import build


def _wait(c, ref):
    for _ in range(100):
        j = c.get(ref['url']).json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.05)
    raise AssertionError("timeout")


def test_fetch_args_failed_list_progress_and_errors(tmp_path, monkeypatch):
    calls = []

    def fake(root, symbols, timeframes, years, log=print, **kw):
        calls.append((root, list(symbols), timeframes, years))      # called once per symbol
        for s in symbols:
            log(f"{s}: ok")
        return ["AAPL"] if "AAPL" in symbols else []

    monkeypatch.setattr(build, "fetch", fake)
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as c:
        r = c.post("/api/data/fetch", json={"symbols": ["SPY", "AAPL"]})
        assert r.status_code == 200, r.text
        j = _wait(c, r.json())
        assert j["status"] == "done", j
        assert j["result"] == {"fetched": ["SPY"], "failed": ["AAPL"]}
        assert j["progress"] == 1.0
        assert [x[1] for x in calls] == [["SPY"], ["AAPL"]]
        assert all(x[2] == ["1Day", "1Min"] and x[3] == 3.0 and x[0].name == "market_data" for x in calls)
        calls.clear()
        r = c.post("/api/data/fetch", json={"symbols": ["SPY"], "timeframes": ["1Day"], "years": 1.5})
        _wait(c, r.json())
        assert calls[0][2] == ["1Day"] and calls[0][3] == 1.5
        r = c.post("/api/data/fetch", json={"symbols": []})
        assert r.status_code == 400 and "no symbols" in r.text
        monkeypatch.undo()
        j = _wait(c, c.post("/api/data/fetch", json={"symbols": ["NOPE"]}).json())
        assert j["status"] == "error" and "unknown symbol" in str(j)


def test_fetch_progress_per_symbol_and_fatal_error(tmp_path, monkeypatch):
    from stm.marketdata import alpaca
    gate, seen = threading.Event(), {}

    def fake(root, symbols, timeframes, years, log=print, **kw):
        if symbols == ["B"]:
            assert gate.wait(10)                                      # ref is assigned
            seen["mid"] = c.get(ref["url"]).json()["progress"]       # after A, before B
            if seen.get("fatal"):
                raise alpaca.AlpacaFatal("keys missing")
        return []

    monkeypatch.setattr(build, "fetch", fake)
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as c:
        ref = c.post("/api/data/fetch", json={"symbols": ["A", "B"]}).json()
        gate.set()
        j = _wait(c, ref)
        assert seen["mid"] == 0.5 and j["progress"] == 1.0 and j["result"]["failed"] == []
        seen["fatal"] = True
        ref = c.post("/api/data/fetch", json={"symbols": ["A", "B"]}).json()
        j = _wait(c, ref)
        assert j["status"] == "error" and "keys missing" in str(j)


def test_second_fetch_refused_while_running_generate_not_blocking(tmp_path, monkeypatch):
    gate = threading.Event()

    def slow(root, symbols, timeframes, years, log=print, **kw):
        assert gate.wait(10)
        return []

    monkeypatch.setattr(build, "fetch", slow)
    app = create_app(tmp_path / "h")
    with TestClient(app, base_url="http://127.0.0.1") as c:
        ref = c.post("/api/data/fetch", json={"symbols": ["SPY"]}).json()
        r = c.post("/api/data/fetch", json={"symbols": ["AAPL"]})
        assert r.status_code == 400 and "already running" in r.text
        gate.set()
        assert _wait(c, ref)["status"] == "done"
        r = c.post("/api/data/fetch", json={"symbols": ["AAPL"]})       # finished job no longer blocks
        assert r.status_code == 200, r.text
        assert _wait(c, r.json())["status"] == "done"

        gate.clear()                                                   # a running generate job does not block a fetch
        app.state.stm.jobs.submit("generate", "slow", lambda ctx: gate.wait(10))
        r = c.post("/api/data/fetch", json={"symbols": ["SPY"]})
        assert r.status_code == 200, r.text
        gate.set()
        assert _wait(c, r.json())["status"] == "done"


def test_concurrent_posts_exactly_one_accepted(tmp_path, monkeypatch):
    gate, go = threading.Event(), threading.Barrier(2)
    monkeypatch.setattr(build, "fetch", lambda *a, **k: (gate.wait(10), [])[1])
    codes = []
    with TestClient(create_app(tmp_path / "h"), base_url="http://127.0.0.1") as c:
        def post():
            go.wait()
            codes.append(c.post("/api/data/fetch", json={"symbols": ["SPY"]}).status_code)

        ts = [threading.Thread(target=post) for _ in range(2)]
        [t.start() for t in ts]
        [t.join(10) for t in ts]
        gate.set()
        assert sorted(codes) == [200, 400]
