"""Order-book (depth) collector: its own process (`stm collect depth`), never started by the web app.

Records every add / replace / delete of the cTrader depth stream per pair into
market_data/ctrader/<PAIR>/depth/<YYYY-MM-DD>.parquet (ts, op, id, side, price, size) and the disconnect gaps into
depth/gaps.json. The book is rebuilt from empty on every (re)subscribe: whether the first event is a full snapshot is
not documented. The price unit (1/100000, like spot prices) is checked once against a spot event; a mismatch stops
the collector with an error instead of guessing.
"""

from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from stm.marketdata import store
from stm.marketdata.ctrader import client as ct
from stm.marketdata.ctrader import pb
from stm.workspace.fileio import write_atomic

SOURCE = "ctrader"
SCALE = ct.PRICE_SCALE
COLUMNS = ["ts", "op", "id", "side", "price", "size"]


class CollectorError(RuntimeError):
    pass


def depth_dir(root: Path, pair: str) -> Path:
    return store.symbol_dir(root, SOURCE, pair) / "depth"


class Collector:
    def __init__(self, root: Path, pairs: list[str], creds: dict, *, demo: bool = False, host: str | None = None,
                 port: int = ct.PORT, tls: bool = True, heartbeat: float = ct.HEARTBEAT, flush_every: float = 30.0,
                 now=time.time_ns, sleep=asyncio.sleep, max_backoff: float = 60.0, log=print):
        self.root, self.pairs, self.creds, self.demo = Path(root), [p.upper() for p in pairs], creds, demo
        self.host, self.port, self.tls, self.heartbeat = host, port, tls, heartbeat
        self.flush_every, self.now, self.sleep, self.max_backoff, self.log = flush_every, now, sleep, max_backoff, log
        self.stop = asyncio.Event()
        self.books: dict[str, dict[int, tuple[str, int, int]]] = {p: {} for p in self.pairs}
        self.rows: dict[str, list[tuple]] = {p: [] for p in self.pairs}
        self.gaps: list[dict] = []
        self.verified = False
        self._spot: dict[str, tuple[int, int]] = {}
        self._last_flush = time.monotonic()
        self.events_seen = 0

    # -- book -------------------------------------------------------------------------------------------
    def apply(self, pair: str, ev) -> None:
        """One depth event: a new id adds or replaces a level, a deleted id removes it."""
        book, ts = self.books[pair], self.now()
        for q in ev.newQuotes:
            side, px = ("bid", q.bid) if q.HasField("bid") else ("ask", q.ask)
            book[q.id] = (side, px, q.size)
            self.rows[pair].append((ts, "add", q.id, side, px / SCALE, q.size / 100.0))
        for i in ev.deletedQuotes:
            side, px, size = book.pop(i, (None, None, None))
            self.rows[pair].append((ts, "del", i, side, None if px is None else px / SCALE, 0.0))
        self.events_seen += 1

    def check_unit(self, pair: str) -> None:
        """Once: the best depth price must sit next to the spot price (same 1/100000 unit)."""
        spot, book = self._spot.get(pair), self.books[pair]
        if self.verified or not spot or not book:
            return
        bids = [p for s, p, _ in book.values() if s == "bid"]
        asks = [p for s, p, _ in book.values() if s == "ask"]
        depth, ref = (max(bids), spot[0]) if bids and spot[0] else (min(asks), spot[1]) if asks and spot[1] else (0, 0)
        if not depth or not ref:
            return
        if abs(depth / ref - 1.0) > 0.01:
            raise CollectorError(f"{pair}: depth price {depth} does not match the spot price {ref}; the price unit "
                                 "is not 1/100000 (collector stopped, nothing guessed)")
        self.verified = True

    # -- files ------------------------------------------------------------------------------------------
    def flush(self) -> None:
        for pair, rows in self.rows.items():
            if not rows:
                continue
            df = pd.DataFrame(rows, columns=COLUMNS)
            df["ts"] = pd.to_datetime(df["ts"], unit="ns", utc=True)
            df["id"] = df["id"].astype("int64")
            for day, part in df.groupby(df["ts"].dt.strftime("%Y-%m-%d")):
                f = depth_dir(self.root, pair) / f"{day}.parquet"
                if f.is_file():
                    part = pd.concat([pd.read_parquet(f), part], ignore_index=True)
                store._atomic_parquet(part.reset_index(drop=True), f)
            rows.clear()
        self._last_flush = time.monotonic()
        self.write_gaps()

    def write_gaps(self) -> None:
        if not self.gaps:
            return
        for pair in self.pairs:
            f = depth_dir(self.root, pair) / "gaps.json"
            old = json.loads(f.read_text(encoding="utf-8")).get("gaps", []) if f.is_file() else []
            known = {(g["start"], g["end"]) for g in old}
            new = [g for g in self.gaps if (g["start"], g["end"]) not in known and g["end"] is not None]
            open_ = [g for g in self.gaps if g["end"] is None and (g["start"], None) not in known]
            f.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(f, json.dumps({"gaps": [g for g in old if g["end"] is not None] + new + open_}, indent=1))

    def _iso(self) -> str:
        return datetime.fromtimestamp(self.now() / 1e9, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    # -- run --------------------------------------------------------------------------------------------
    async def run(self) -> None:
        backoff, started = 1.0, False
        try:
            while not self.stop.is_set():
                try:
                    await self._session(started)
                    started = True
                    backoff = 1.0
                except (ct.Disconnected, OSError, asyncio.TimeoutError, ct.CTraderError) as exc:
                    if isinstance(exc, ct.CTraderError) and exc.code in ("CH_CLIENT_AUTH_FAILURE", "CH_CLIENT_NOT_AUTHENTICATED",
                                                                      "OA_AUTH_TOKEN_EXPIRED", "CH_ACCESS_TOKEN_INVALID"):
                        raise CollectorError(f"cTrader refused the credentials ({exc.code}); run `stm ctrader login`") from None
                    started = True
                    if not self.gaps or self.gaps[-1]["end"] is not None:
                        self.gaps.append({"start": self._iso(), "end": None})
                    self.flush()
                    self.log(f"disconnected ({type(exc).__name__}); retry in {backoff:.0f} s")
                    try:
                        await asyncio.wait_for(self.stop.wait(), backoff)
                    except asyncio.TimeoutError:
                        pass
                    backoff = min(backoff * 2, self.max_backoff)
        finally:
            self.flush()

    async def _session(self, reconnect: bool) -> None:
        c, acct = await ct.open_session(self.creds, demo=self.demo, host=self.host, port=self.port, tls=self.tls,
                                        heartbeat=self.heartbeat)
        try:
            ids = await c.symbols(acct)
            missing = [p for p in self.pairs if p not in ids]
            if missing:
                raise CollectorError(f"symbol(s) not offered by this account: {', '.join(missing)}")
            by_id = {ids[p]: p for p in self.pairs}
            for pair in self.pairs:
                self.books[pair].clear()                                   # rebuilt from empty on every subscribe
            if not self.verified:
                await c.subscribe_spots(acct, list(by_id))
            await c.subscribe_depth(acct, list(by_id))
            if self.gaps and self.gaps[-1]["end"] is None:
                self.gaps[-1]["end"] = self._iso()
            self.log(f"{'resubscribed' if reconnect else 'subscribed'} to {', '.join(self.pairs)}")
            while not self.stop.is_set():
                try:
                    ptype, msg = await asyncio.wait_for(c.events.get(), 1.0)
                except asyncio.TimeoutError:
                    ptype = msg = None
                if ptype is None and isinstance(msg, Exception):
                    raise msg
                if ptype == pb.PT["DEPTH_EVENT"] and msg.symbolId in by_id:
                    pair = by_id[msg.symbolId]
                    self.apply(pair, msg)
                    self.check_unit(pair)
                elif ptype == pb.PT["SPOT_EVENT"] and msg.symbolId in by_id:
                    self._spot[by_id[msg.symbolId]] = (msg.bid if msg.HasField("bid") else 0, msg.ask if msg.HasField("ask") else 0)
                    self.check_unit(by_id[msg.symbolId])
                if time.monotonic() - self._last_flush >= self.flush_every:
                    self.flush()
        finally:
            await c.close()
