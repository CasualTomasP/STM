"""Alpaca Market Data v2 downloader (US stocks and ETFs): SIP feed, split-adjusted bars.

Keys come from the environment only and are never logged or written to disk.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Callable

import pandas as pd

from stm.generator.candles import BAR_COLUMNS
from stm.marketdata import store

BASE = "https://data.alpaca.markets"
SOURCE = "alpaca"
DELAY = timedelta(minutes=16)          # free plan: SIP data must be at least 15 minutes old
MIN_INTERVAL = 0.34                    # seconds between requests: <= 180 per minute (limit 200)
FIRST_DAY = "2016-01-01"               # SIP history used by this app (the calibration period)
RETRIES = 5
TOLERANCE = 1e-6                       # overlap close drift that triggers a full refetch (a new split)
ENV_KEYS = (("ALPACA_KEY", "ALPACA_SECRET"), ("APCA_API_KEY_ID", "APCA_API_SECRET_KEY"))


class AlpacaError(RuntimeError):
    pass


class AlpacaFatal(AlpacaError):
    """Stop the whole run (missing / rejected keys, plan limits)."""


def get_keys() -> tuple[str, str]:
    for k, s in ENV_KEYS:
        if os.environ.get(k) and os.environ.get(s):
            return os.environ[k], os.environ[s]
    raise AlpacaFatal("Alpaca keys not found. Set the environment variables ALPACA_KEY and ALPACA_SECRET "
                      "(or APCA_API_KEY_ID and APCA_API_SECRET_KEY).")


class Client:
    def __init__(self, key: str, secret: str, log: Callable[[str], None] = lambda m: None):
        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret, "Accept": "application/json"}
        self._last = 0.0
        self.log = log

    def get(self, path: str, params: dict) -> dict:
        url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
        for attempt in range(RETRIES + 1):
            wait = self._last + MIN_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=self._headers), timeout=60) as r:
                    return json.loads(r.read())
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise AlpacaFatal(f"Alpaca rejected the request (HTTP {exc.code}): check ALPACA_KEY / "
                                      "ALPACA_SECRET and that the plan allows the SIP feed") from None
                if exc.code == 429:
                    reset = exc.headers.get("X-RateLimit-Reset")
                    pause = max(1.0, float(reset) - time.time() + 1) if reset and reset.isdigit() else 60.0
                    self.log(f"rate limited, waiting {pause:.0f} s")
                    time.sleep(min(pause, 120.0))
                    continue
                if exc.code < 500 or attempt == RETRIES:
                    raise AlpacaError(f"Alpaca HTTP {exc.code} for {path}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == RETRIES:
                    raise AlpacaError(f"cannot reach Alpaca ({path})") from None
            time.sleep(2 ** attempt)
        raise AlpacaError(f"too many rate-limit waits for {path}")

    def asset_tradable(self, symbol: str) -> bool:
        """True when Alpaca lists the symbol as an active, tradable US equity (paper keys first, then live)."""
        for base in ("https://paper-api.alpaca.markets", "https://api.alpaca.markets"):
            req = urllib.request.Request(f"{base}/v2/assets/{urllib.parse.quote(symbol)}", headers=self._headers)
            try:
                with urllib.request.urlopen(req, timeout=15) as r:
                    a = json.loads(r.read())
                return a.get("class") == "us_equity" and a.get("status") == "active" and bool(a.get("tradable"))
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return False
                if exc.code not in (401, 403):
                    raise AlpacaError(f"Alpaca HTTP {exc.code} for the asset lookup") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                raise AlpacaError("cannot reach Alpaca") from None
        raise AlpacaFatal("Alpaca rejected the keys for the asset lookup")

    def bars(self, vendor_symbol: str, timeframe: str, start: str, end: str) -> pd.DataFrame:
        """All bars of one symbol between start and end (ISO strings), following next_page_token."""
        rows, token = [], None
        while True:
            q = {"symbols": vendor_symbol, "timeframe": timeframe, "start": start, "end": end, "feed": "sip",
                 "adjustment": "split", "limit": 10000, "sort": "asc"}
            if token:
                q["page_token"] = token
            data = self.get("/v2/stocks/bars", q)
            rows += (data.get("bars") or {}).get(vendor_symbol) or []
            token = data.get("next_page_token")
            if not token:
                break
        return _frame(rows)


    def trades(self, vendor_symbol: str, start: str, end: str, should_stop: Callable[[], bool] = lambda: False):
        """All trades of one symbol between start and end (ISO strings), following next_page_token.
        Returns None when should_stop() turned true (a partial day is never kept)."""
        rows, token = [], None
        while True:
            if should_stop():
                return None
            q = {"symbols": vendor_symbol, "start": start, "end": end, "feed": "sip", "limit": 10000, "sort": "asc"}
            if token:
                q["page_token"] = token
            data = self.get("/v2/stocks/trades", q)
            rows += (data.get("trades") or {}).get(vendor_symbol) or []
            token = data.get("next_page_token")
            if not token:
                break
        return rows


    def quotes(self, vendor_symbol: str, start: str, end: str, should_stop: Callable[[], bool] = lambda: False):
        """All NBBO quotes of one symbol between start and end, following next_page_token (None when stopped)."""
        rows, token = [], None
        while True:
            if should_stop():
                return None
            q = {"symbols": vendor_symbol, "start": start, "end": end, "feed": "sip", "limit": 10000, "sort": "asc"}
            if token:
                q["page_token"] = token
            data = self.get("/v2/stocks/quotes", q)
            rows += (data.get("quotes") or {}).get(vendor_symbol) or []
            token = data.get("next_page_token")
            if not token:
                break
        return rows


MAX_SPREAD = 0.05                      # a quote wider than 5 % of the mid is dropped as an error (knowledge 15)


def quotes_frame(rows: list[dict]) -> pd.DataFrame:
    """Valid quotes (bid > 0, ask > 0, ask >= bid, spread < 5 % of mid), last quote per second:
    ts (UTC, whole seconds), bid, ask, bid_size, ask_size."""
    cols = ["ts", "bid", "ask", "bid_size", "ask_size"]
    keep = [r for r in rows if r.get("bp", 0) > 0 and r.get("ap", 0) > 0 and r["ap"] >= r["bp"]
            and (r["ap"] - r["bp"]) / ((r["ap"] + r["bp"]) / 2.0) < MAX_SPREAD]
    if not keep:
        return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), **{c: pd.Series(dtype="float64") for c in cols[1:]}})
    d = pd.DataFrame({"ts": pd.to_datetime([r["t"] for r in keep], utc=True, format="ISO8601").as_unit("ns"),
                      "bid": [float(r["bp"]) for r in keep], "ask": [float(r["ap"]) for r in keep],
                      "bid_size": [float(r.get("bs", 0)) for r in keep], "ask_size": [float(r.get("as", 0)) for r in keep]})
    d = d.sort_values("ts", kind="stable")
    d["ts"] = d["ts"].dt.floor("s") + pd.Timedelta(seconds=1)   # stamped at the second's end: no look-ahead for a fill
    return d.groupby("ts", sort=True).last().reset_index()[cols]


def fetch_quotes_day(root, client: Client, symbol: str, vendor: str, day: str,
                     should_stop: Callable[[], bool] = lambda: False) -> str:
    """One symbol-day of RTH quotes as last-quote-per-second, unless the file exists. done | skipped | incomplete | stopped."""
    if day in store.quote_days(root, SOURCE, symbol):
        return "skipped"
    a = pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC")
    b = pd.Timestamp(f"{day} 16:00", tz="America/New_York").tz_convert("UTC")
    if b > pd.Timestamp.now(tz="UTC") - DELAY:
        return "incomplete"
    rows = client.quotes(vendor, _iso(a), _iso(b), should_stop)
    if rows is None:
        return "stopped"
    store.write_quotes(root, SOURCE, symbol, day, quotes_frame(rows))
    return "done"


# Same table as Perun data/alpaca.py PRICE_OK (knowledge 15), per tape
PRICE_OK = {"C": set("@ABDFKLOTXY56"), "AB": set(" EFKLOTX56")}


def price_eligible(conditions, tape) -> bool:
    """Every condition must be eligible for the tape (strictest rule), as Perun's price_eligible."""
    ok = PRICE_OK["C" if tape == "C" else "AB"]
    return all(c in ok for c in (conditions or []))


def trades_frame(rows: list[dict]) -> pd.DataFrame:
    """Eligible trades (condition filter, tape from each row's "z") as ts (UTC), price, size, in time order."""
    keep = [r for r in rows if price_eligible(r.get("c"), r.get("z")) and r.get("s", 0) > 0 and r.get("p", 0) > 0]
    if not keep:
        return pd.DataFrame({"ts": pd.Series(dtype="datetime64[ns, UTC]"), "price": pd.Series(dtype="float64"),
                             "size": pd.Series(dtype="float64")})
    d = pd.DataFrame({"ts": pd.to_datetime([r["t"] for r in keep], utc=True, format="ISO8601").as_unit("ns"),
                      "price": [float(r["p"]) for r in keep], "size": [float(r["s"]) for r in keep]})
    return d.sort_values("ts", kind="stable").reset_index(drop=True)


def fetch_trades_day(root, client: Client, symbol: str, vendor: str, day: str,
                     should_stop: Callable[[], bool] = lambda: False) -> str:
    """Download one symbol-day of RTH trades unless the file exists. Returns done | skipped | incomplete | stopped."""
    if day in store.trade_days(root, SOURCE, symbol):
        return "skipped"
    a = pd.Timestamp(f"{day} 09:30", tz="America/New_York").tz_convert("UTC")
    b = pd.Timestamp(f"{day} 16:00", tz="America/New_York").tz_convert("UTC")
    if b > pd.Timestamp.now(tz="UTC") - DELAY:
        return "incomplete"                    # the day is not finished (or not 15 minutes old) yet
    rows = client.trades(vendor, _iso(a), _iso(b), should_stop)
    if rows is None:
        return "stopped"
    store.write_trades(root, SOURCE, symbol, day, trades_frame(rows))
    return "done"


def _frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return store.empty_bars()
    d = pd.DataFrame(rows).rename(columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close",
                                           "v": "volume", "n": "trade_count", "vw": "vwap"})
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)
    return d[list(BAR_COLUMNS)].astype({c: "float64" for c in BAR_COLUMNS[1:]})


def rth_only(df: pd.DataFrame) -> pd.DataFrame:
    """1Min bars between 09:30 and 16:00 New York (the API has no parameter for it)."""
    mins = df["timestamp"].dt.tz_convert("America/New_York")
    m = mins.dt.hour * 60 + mins.dt.minute
    return df[(m >= 9 * 60 + 30) & (m < 16 * 60)].reset_index(drop=True)


def _iso(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _base_meta(symbol: str, vendor: str, session: str) -> dict:
    return {"vendor_symbol": vendor, "asset_class": "us_equity", "feed": "sip", "adjustment": "split",
            "source_tz": "UTC", "session": session, "session_filter": "rth",
            "volume_note": "1Day volume includes extended hours; OHLC is regular hours"}


def fetch_symbol(root, client: Client, symbol: str, vendor: str, session: str, timeframes: list[str],
                 since_1min: pd.Timestamp, until: pd.Timestamp | None = None, update: bool = False,
                 log: Callable[[str], None] = print) -> None:
    """Download one symbol. `since_1min` (UTC) is where 1Min history starts; 1Day goes back to FIRST_DAY.
    update=True continues from the last stored bar (and refetches in full when the overlap close changed)."""
    end = pd.Timestamp.now(tz="UTC") - DELAY
    if until is not None:
        end = min(end, until)
    base = _base_meta(symbol, vendor, session)
    for tf in timeframes:
        stored = store.read_bars(root, SOURCE, symbol, tf)
        start = pd.Timestamp(FIRST_DAY, tz="UTC") if tf == "1Day" else since_1min
        if update and len(stored):
            start = stored["timestamp"].iloc[-1]
            if _drifted(client, vendor, tf, stored, start, end):
                log(f"{symbol} {tf}: adjusted prices changed (split?), downloading again in full")
                start = pd.Timestamp(FIRST_DAY, tz="UTC") if tf == "1Day" else stored["timestamp"].iloc[0]
                store.clear_bars(root, SOURCE, symbol, tf)
                store.refresh_meta(root, SOURCE, symbol, base, tf, complete_years=[])
        if tf == "1Day":
            _save(root, symbol, base, tf, client.bars(vendor, tf, _iso(start), _iso(end)), log)
            continue
        done = set(store.read_meta(root, SOURCE, symbol).get("timeframes", {}).get(tf, {}).get("complete_years", []))
        for year in range(start.year, end.year + 1):
            if year in done:
                continue
            jan1 = pd.Timestamp(year=year, month=1, day=1, tz="UTC")
            a, b = max(start, jan1), min(end, pd.Timestamp(year=year + 1, month=1, day=1, tz="UTC"))
            if a >= b:
                continue
            df = rth_only(client.bars(vendor, tf, _iso(a), _iso(b)))
            if year < end.year and a == jan1:
                done.add(year)                     # a whole past year: never asked for again
            _save(root, symbol, base, tf, df, log, complete_years=sorted(done))


def _save(root, symbol: str, base: dict, tf: str, df: pd.DataFrame, log, **extra) -> None:
    store.write_bars(root, SOURCE, symbol, tf, df)
    meta = store.refresh_meta(root, SOURCE, symbol, base, tf, **extra)
    log(f"{symbol} {tf}: +{len(df)} bars, {meta['timeframes'].get(tf, {}).get('rows', 0)} stored")


def _drifted(client: Client, vendor: str, tf: str, stored: pd.DataFrame, start, end) -> bool:
    """True when the close of the last stored bar, fetched again, differs from the stored one."""
    first = client.bars(vendor, tf, _iso(start), _iso(min(end, start + pd.Timedelta(days=5 if tf == "1Day" else 1))))
    if first.empty or first["timestamp"].iloc[0] != stored["timestamp"].iloc[-1]:
        return False
    old, new = float(stored["close"].iloc[-1]), float(first["close"].iloc[0])
    return abs(new - old) > TOLERANCE * abs(old)

