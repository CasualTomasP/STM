"""M3 acceptance, download side, on local fixtures only (no network): sessions, Alpaca client (pagination, 429, 5xx, 401, delay, resume, drift), keys, CLI."""

import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import mdfix
from stm.marketdata import alpaca, build, sessions, store
from stm.workspace.cli import app as cli_app


@pytest.fixture
def root(ws):
    return ws.market_data_dir


# -- sessions ---------------------------------------------------------------------------------------

def test_sessions_are_plain_data_with_calendar_rules():
    assert {"us", "lse", "fx"} <= set(sessions.SESSIONS)
    assert sessions.get("us").days_per_year == 252
    tse = mdfix.TSE                                                 # a session with a lunch break and a close change
    assert tse.close_min("2024-11-04") == 15 * 60 and tse.close_min("2024-11-05") == 15 * 60 + 30
    assert len(tse.segments_on("2024-11-04")) == 2                  # lunch break
    with pytest.raises(ValueError, match="unknown session"):
        sessions.get("mars")


def test_utc_local_conversion():
    t = pd.Series(pd.to_datetime(["2024-03-04 00:00"]).tz_localize("UTC"))
    assert sessions.to_local(t, mdfix.TSE).iloc[0] == pd.Timestamp("2024-03-04 09:00")


def test_in_session_handles_lunch_and_close_change():
    loc = pd.Series(pd.to_datetime(["2024-11-04 11:29", "2024-11-04 11:30", "2024-11-04 12:30", "2024-11-04 15:00",
                                    "2024-11-05 15:00", "2024-11-05 15:30", "2024-11-09 10:00"]))
    assert list(sessions.in_session(loc, mdfix.TSE)) == [True, False, True, False, True, False, False]


def test_no_tls_verification_is_disabled_anywhere():
    import inspect
    src = inspect.getsource(alpaca)
    for bad in ("_create_unverified_context", "CERT_NONE", "verify=False", "check_hostname = False"):
        assert bad not in src


# -- Alpaca client ----------------------------------------------------------------------------------------

class Resp:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def http_error(code, headers=None):
    import email.message
    h = email.message.Message()
    for k, v in (headers or {}).items():
        h[k] = v
    return urllib.error.HTTPError("https://x", code, "msg", h, None)


@pytest.fixture
def net(monkeypatch):
    st = SimpleNamespace(script=[], sleeps=[], urls=[])

    def fake_urlopen(req, timeout=None):
        st.urls.append(req.full_url)
        item = st.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return Resp(item)

    monkeypatch.setattr(alpaca.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(alpaca.time, "sleep", lambda s: st.sleeps.append(s))
    return st


def test_client_follows_next_page_token_and_concatenates(net):
    row = lambda t: {"t": t, "o": 1, "h": 2, "l": 0.5, "c": 1.5, "v": 100, "n": 5, "vw": 1.4}  # noqa: E731
    net.script = [{"bars": {"AAPL": [row("2024-01-02T14:30:00Z")]}, "next_page_token": "TOK1"},
                  {"bars": {"AAPL": [row("2024-01-02T14:31:00Z")]}, "next_page_token": None}]
    df = alpaca.Client("k", "s").bars("AAPL", "1Min", "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z")
    assert len(df) == 2 and "page_token=TOK1" in net.urls[1] and "page_token" not in net.urls[0]
    assert "feed=sip" in net.urls[0] and "adjustment=split" in net.urls[0]
    assert (df.volume > 0).all()


def test_client_429_waits_for_reset_and_5xx_backs_off(net):
    import time as _t
    net.script = [http_error(429, {"X-RateLimit-Reset": str(int(_t.time()) + 7)}), http_error(503), http_error(500), {"bars": {}}]
    assert alpaca.Client("k", "s").get("/v2/stocks/bars", {}) == {"bars": {}}
    waits = [s for s in net.sleeps if s >= 1]
    assert 6 <= waits[0] <= 10                      # the rate-limit reset, not a fixed minute
    assert waits[1:] == [2, 4]                      # exponential backoff on 5xx


@pytest.mark.parametrize("code", [401, 403])
def test_client_401_403_stop_with_clear_message_no_retry(net, code):
    net.script = [http_error(code)]
    with pytest.raises(alpaca.AlpacaFatal, match=r"rejected.*ALPACA_KEY"):
        alpaca.Client("KEYVALUE", "SECRETVALUE").get("/x", {})
    assert len(net.urls) == 1


def test_client_other_4xx_is_error_not_fatal(net):
    net.script = [http_error(404)]
    with pytest.raises(alpaca.AlpacaError) as e:
        alpaca.Client("k", "s").get("/x", {})
    assert not isinstance(e.value, alpaca.AlpacaFatal)


def test_keys_missing_stops_with_message_and_alternate_names(monkeypatch):
    for k in ("ALPACA_KEY", "ALPACA_SECRET", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(alpaca.AlpacaFatal, match="ALPACA_KEY"):
        alpaca.get_keys()
    monkeypatch.setenv("APCA_API_KEY_ID", "a")
    monkeypatch.setenv("APCA_API_SECRET_KEY", "b")
    assert alpaca.get_keys() == ("a", "b")
    monkeypatch.setenv("ALPACA_KEY", "c")
    monkeypatch.setenv("ALPACA_SECRET", "d")
    assert alpaca.get_keys() == ("c", "d")


def test_cli_fetch_without_keys_fails_cleanly_and_keys_never_hit_disk(ws, monkeypatch):
    for k in ("ALPACA_KEY", "ALPACA_SECRET", "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    home = str(ws.db_dir.parent)
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--symbols", "AAPL", "--home", home])
    assert r.exit_code != 0 and "ALPACA_KEY" in r.output
    monkeypatch.setenv("ALPACA_KEY", "SENTINEL-KEY-12345")
    monkeypatch.setenv("ALPACA_SECRET", "SENTINEL-SECRET-67890")
    monkeypatch.setattr(alpaca.urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(http_error(401)))
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--symbols", "AAPL", "--home", home])
    assert r.exit_code != 0 and "SENTINEL" not in r.output
    for f in Path(home).rglob("*"):
        if f.is_file() and f.stat().st_size < 5_000_000:
            assert b"SENTINEL" not in f.read_bytes(), f


def test_cli_fetch_unknown_symbol_and_preset(ws):
    home = str(ws.db_dir.parent)
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--symbols", "NOPE", "--home", home])
    assert r.exit_code != 0 and "unknown symbol" in r.output
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--preset", "nope", "--home", home])
    assert r.exit_code != 0 and "unknown real-data preset" in r.output
    r = CliRunner().invoke(cli_app, ["data", "fetch", "--home", home])
    assert r.exit_code != 0


# -- Alpaca fetch / update (fake client over a master dataset) ---------------------------------------------------

class MasterClient:
    """bars(vendor, tf, start, end) = the master frame cut to [start, end]; records every request."""

    def __init__(self, master1d, master1m):
        self.m = {"1Day": master1d, "1Min": master1m}
        self.calls = []

    def bars(self, vendor, tf, start, end):
        self.calls.append((tf, start, end))
        d = self.m[tf]
        return d[(d.timestamp >= pd.Timestamp(start)) & (d.timestamp <= pd.Timestamp(end))].reset_index(drop=True)


def _recent_masters(n_days, extended=False):
    days = list(pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=3), periods=n_days))
    segs = ((4 * 60, 20 * 60),) if extended else sessions.get("us").segments
    m = mdfix.minute_frame(mdfix.session_minutes(days, segs), "America/New_York", 11, 100.0)
    return mdfix.daily_from_minutes(m, "America/New_York"), m


def test_fetch_keeps_rth_only_and_update_downloads_only_new_bars(root):
    d_all, m_all = _recent_masters(8, extended=True)
    cut = d_all.timestamp.iloc[4]
    client = MasterClient(d_all[d_all.timestamp < cut], m_all[m_all.timestamp < cut])
    since = d_all.timestamp.iloc[0] - pd.Timedelta(days=1)
    alpaca.fetch_symbol(root, client, "AAPL", "AAPL", "us", ["1Day", "1Min"], since, log=lambda m: None)
    stored = store.read_bars(root, "alpaca", "AAPL", "1Min")
    et = stored.timestamp.dt.tz_convert("America/New_York")
    mins = et.dt.hour * 60 + et.dt.minute
    assert len(stored) and mins.min() >= 570 and mins.max() < 960          # extended hours stripped, DST-aware
    assert (stored.volume > 0).all()
    n_first, last_before = len(stored), stored.timestamp.iloc[-1]
    client.m = {"1Day": d_all, "1Min": m_all}                               # the source grows
    client.calls.clear()
    alpaca.fetch_symbol(root, client, "AAPL", "AAPL", "us", ["1Day", "1Min"], since, update=True, log=lambda m: None)
    one_min = [c for c in client.calls if c[0] == "1Min"]
    assert one_min and all(pd.Timestamp(c[1]) >= last_before - pd.Timedelta(days=1) for c in one_min)
    after = store.read_bars(root, "alpaca", "AAPL", "1Min")
    assert len(after) > n_first and after.timestamp.is_unique and after.timestamp.is_monotonic_increasing
    day = store.read_bars(root, "alpaca", "AAPL", "1Day")
    assert day.timestamp.is_unique and len(day) == len(d_all)


def test_request_end_is_now_minus_16_minutes(root):
    d_all, m_all = _recent_masters(3)
    client = MasterClient(d_all, m_all)
    t0 = pd.Timestamp.now(tz="UTC")
    alpaca.fetch_symbol(root, client, "AAPL", "AAPL", "us", ["1Day"], t0 - pd.Timedelta(days=5), log=lambda m: None)
    assert abs((t0 - pd.Timestamp(client.calls[0][2])) - pd.Timedelta(minutes=16)) < pd.Timedelta(seconds=30)


def test_update_refetches_in_full_when_overlap_close_changed(root):
    d_all, m_all = _recent_masters(6)
    client = MasterClient(d_all, m_all)
    since = d_all.timestamp.iloc[0]
    alpaca.fetch_symbol(root, client, "AAPL", "AAPL", "us", ["1Day"], since, log=lambda m: None)
    adj = d_all.copy()                                                    # a split: every adjusted price is now half
    for c in ("open", "high", "low", "close", "vwap"):
        adj[c] = adj[c] / 2
    client.m["1Day"] = adj
    msgs = []
    alpaca.fetch_symbol(root, client, "AAPL", "AAPL", "us", ["1Day"], since, update=True, log=msgs.append)
    assert any("again in full" in m for m in msgs)
    assert np.allclose(store.read_bars(root, "alpaca", "AAPL", "1Day").close.to_numpy(), adj.close.to_numpy())
    assert pd.Timestamp(client.calls[-1][1]) == pd.Timestamp(alpaca.FIRST_DAY, tz="UTC")


def test_datasets_yaml_lists_the_universe_and_1_preset():
    ds = build.datasets()
    assert set(ds["symbols"]) == {"SPY", *ds["presets"]["real-us-stocks"]["symbols"], *ds["presets"]["real-fx-majors"]["symbols"]}
    assert set(ds["presets"]) == {"real-us-stocks", "real-fx-majors"}
    for name, p in ds["presets"].items():
        assert {"class", "group", "session"} <= set(p)
        sessions.get(p["session"])
        members = [*p["symbols"], *([p["benchmark"]] if p.get("benchmark") else [])]
        assert len({ds["symbols"][s]["session"] for s in members}) == 1, name
    assert ds["presets"]["real-us-stocks"]["benchmark"] == "SPY" and len(ds["presets"]["real-us-stocks"]["symbols"]) == 20


def test_market_data_is_gitignored_and_release_script_mentions_it():
    root = Path(__file__).resolve().parents[1]
    if (root / ".gitignore").exists():
        assert "market_data/" in (root / ".gitignore").read_text(encoding="utf-8")
    assert "market_data" in (root / "scripts" / "build.ps1").read_text(encoding="utf-8")


def test_build_fetch_then_update_end_to_end_with_a_fake_client(root, monkeypatch):
    d_all, m_all = _recent_masters(8)
    cut = d_all.timestamp.iloc[5]
    client = MasterClient(d_all[d_all.timestamp < cut], m_all[m_all.timestamp < cut])
    monkeypatch.setenv("ALPACA_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET", "s")
    monkeypatch.setattr(alpaca, "Client", lambda key, secret, log=None: client)
    assert build.fetch(root, ["AAPL"], ["1Day", "1Min"], years=0.1, log=lambda m: None) == []
    n1 = len(store.read_bars(root, "alpaca", "AAPL", "1Min"))
    assert n1 > 0 and (root / "alpaca" / "AAPL" / "meta.json").is_file()
    client.m = {"1Day": d_all, "1Min": m_all}
    client.calls.clear()
    assert build.fetch(root, ["AAPL"], ["1Day", "1Min"], update=True, log=lambda m: None) == []
    after = store.read_bars(root, "alpaca", "AAPL", "1Min")
    assert len(after) > n1 and after.timestamp.is_unique
    first_stored = store.read_bars(root, "alpaca", "AAPL", "1Min").timestamp.iloc[0]
    assert all(pd.Timestamp(c[1]) >= first_stored for c in client.calls if c[0] == "1Min")
    meta = store.read_meta(root, "alpaca", "AAPL")
    assert meta["adjustment"] == "split" and meta["feed"] == "sip" and meta["session"] == "us"
    assert "SENTINEL" not in json.dumps(meta) and '"k"' not in json.dumps(meta)
