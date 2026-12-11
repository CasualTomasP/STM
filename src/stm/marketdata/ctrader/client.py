"""Asyncio client for the cTrader Open API (TLS, protobuf frames: 4-byte big-endian length + ProtoMessage).

One reader task resolves request futures by clientMsgId and queues everything else (events) on `events`.
A heartbeat goes out every HEARTBEAT s (the server drops a connection quiet for 10 s). Historical requests are paced
to 5 per second and wait out `retryAfter` when the server blocks them.
"""

from __future__ import annotations

import asyncio
import ssl
import struct
import time

from stm.marketdata.ctrader import pb, tokens

HOSTS = {"demo": "demo.ctraderapi.com", "live": "live.ctraderapi.com"}
PORT = 5035
HEARTBEAT = 8.0
HIST_INTERVAL = 0.2          # 5 historical requests per second
PRICE_SCALE = 100_000        # spot / tick prices are integers in 1/100000


class CTraderError(RuntimeError):
    def __init__(self, code: str, description: str = "", retry_after: float = 0.0):
        super().__init__(f"{code}: {description}" if description else code)
        self.code, self.retry_after = code, retry_after


class Disconnected(ConnectionError):
    pass


def frame(ptype: int, msg=None, msg_id: str | None = None) -> bytes:
    pm = pb.M["Message"](payloadType=ptype)
    if msg is not None:
        pm.payload = msg.SerializeToString()
    if msg_id:
        pm.clientMsgId = msg_id
    body = pm.SerializeToString()
    return struct.pack(">I", len(body)) + body


async def read_frame(reader: asyncio.StreamReader):
    """(payloadType, message or None, clientMsgId) of the next frame."""
    try:
        n = struct.unpack(">I", await reader.readexactly(4))[0]
        body = await reader.readexactly(n)
    except (asyncio.IncompleteReadError, ConnectionError) as exc:
        raise Disconnected("connection closed") from exc
    pm = pb.M["Message"].FromString(body)
    cls = pb.BY_TYPE.get(pm.payloadType)
    msg = cls.FromString(pm.payload) if cls is not None else None
    return pm.payloadType, msg, pm.clientMsgId or None


def decode_ticks(ticks) -> list[tuple[int, int]]:
    """Delta-decoded (timestamp ms, price int) oldest first: the first element is absolute, the rest are differences."""
    ts = pr = 0
    out = []
    for i, t in enumerate(ticks):
        ts = t.timestamp if i == 0 else ts + t.timestamp
        pr = t.tick if i == 0 else pr + t.tick
        out.append((ts, pr))
    return sorted(out)


class Client:
    def __init__(self, host: str, port: int = PORT, *, tls: bool = True, heartbeat: float = HEARTBEAT,
                 hist_interval: float = HIST_INTERVAL):
        self.host, self.port, self.tls = host, port, tls
        self.heartbeat, self.hist_interval = heartbeat, hist_interval
        self.events: asyncio.Queue = asyncio.Queue()
        self._pending: dict[str, asyncio.Future] = {}
        self._n = 0
        self._tasks: list[asyncio.Task] = []
        self._hist_last = 0.0
        self._w: asyncio.StreamWriter | None = None
        self.closed = asyncio.Event()

    async def connect(self) -> None:
        ctx = ssl.create_default_context() if self.tls else None
        r, self._w = await asyncio.open_connection(self.host, self.port, ssl=ctx)
        self.closed.clear()
        self._tasks = [asyncio.create_task(self._read(r)), asyncio.create_task(self._beat())]

    async def close(self) -> None:
        for t in self._tasks:
            t.cancel()
        for t in self._tasks:
            try:
                await t
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        if self._w is not None:
            self._w.close()
            try:
                await self._w.wait_closed()
            except (OSError, ssl.SSLError):
                pass
            self._w = None
        self._fail(Disconnected("closed"))
        self.closed.set()

    def _fail(self, exc: Exception) -> None:
        for f in self._pending.values():
            if not f.done():
                f.set_exception(exc)
        self._pending.clear()

    async def _read(self, reader) -> None:
        try:
            while True:
                ptype, msg, mid = await read_frame(reader)
                fut = self._pending.pop(mid, None) if mid else None
                if fut is not None and not fut.done():
                    fut.set_result((ptype, msg))
                elif ptype != pb.PT["HEARTBEAT"]:
                    await self.events.put((ptype, msg))
        except Disconnected as exc:
            self._fail(exc)
            await self.events.put((None, exc))      # the consumer of the event stream learns about the drop
            self.closed.set()

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(self.heartbeat)
            try:
                self._w.write(frame(pb.PT["HEARTBEAT"], pb.M["HeartbeatEvent"](payloadType=pb.PT["HEARTBEAT"])))
                await self._w.drain()
            except (OSError, AttributeError):
                return

    async def request(self, ptype: int, msg, timeout: float = 30.0):
        """Send a request and return the response message (CTraderError for an error response)."""
        if self._w is None:
            raise Disconnected("not connected")
        self._n += 1
        mid = f"r{self._n}"
        fut = asyncio.get_running_loop().create_future()
        self._pending[mid] = fut
        try:
            self._w.write(frame(ptype, msg, mid))
            await self._w.drain()
        except OSError as exc:
            self._pending.pop(mid, None)
            raise Disconnected(str(exc)) from exc
        rtype, res = await asyncio.wait_for(fut, timeout)
        if rtype in (pb.PT["OA_ERROR"], pb.PT["ERROR"]):
            raise CTraderError(res.errorCode, res.description, float(getattr(res, "retryAfter", 0) or 0))
        return res

    # -- the requests the app needs -------------------------------------------------------------------
    async def app_auth(self, client_id: str, client_secret: str) -> None:
        await self.request(pb.PT["APP_AUTH_REQ"], pb.M["OAApplicationAuthReq"](
            payloadType=pb.PT["APP_AUTH_REQ"], clientId=client_id, clientSecret=client_secret))

    async def accounts(self, access_token: str) -> list[tuple[int, bool]]:
        res = await self.request(pb.PT["ACCOUNTS_BY_TOKEN_REQ"], pb.M["OAGetAccountListByAccessTokenReq"](
            payloadType=pb.PT["ACCOUNTS_BY_TOKEN_REQ"], accessToken=access_token))
        return [(a.ctidTraderAccountId, a.isLive) for a in res.ctidTraderAccount]

    async def account_auth(self, account_id: int, access_token: str) -> None:
        await self.request(pb.PT["ACCOUNT_AUTH_REQ"], pb.M["OAAccountAuthReq"](
            payloadType=pb.PT["ACCOUNT_AUTH_REQ"], ctidTraderAccountId=account_id, accessToken=access_token))

    async def symbols(self, account_id: int) -> dict[str, int]:
        res = await self.request(pb.PT["SYMBOLS_LIST_REQ"], pb.M["OASymbolsListReq"](
            payloadType=pb.PT["SYMBOLS_LIST_REQ"], ctidTraderAccountId=account_id))
        return {s.symbolName.replace("/", "").upper(): s.symbolId for s in res.symbol}

    async def refresh(self, refresh_token: str) -> tuple[str, str]:
        res = await self.request(pb.PT["REFRESH_TOKEN_REQ"], pb.M["OARefreshTokenReq"](
            payloadType=pb.PT["REFRESH_TOKEN_REQ"], refreshToken=refresh_token))
        return res.accessToken, res.refreshToken

    async def subscribe_depth(self, account_id: int, symbol_ids: list[int]) -> None:
        await self.request(pb.PT["SUBSCRIBE_DEPTH_REQ"], pb.M["OASubscribeDepthQuotesReq"](
            payloadType=pb.PT["SUBSCRIBE_DEPTH_REQ"], ctidTraderAccountId=account_id, symbolId=symbol_ids))

    async def subscribe_spots(self, account_id: int, symbol_ids: list[int]) -> None:
        await self.request(pb.PT["SUBSCRIBE_SPOTS_REQ"], pb.M["OASubscribeSpotsReq"](
            payloadType=pb.PT["SUBSCRIBE_SPOTS_REQ"], ctidTraderAccountId=account_id, symbolId=symbol_ids))

    async def tick_data(self, account_id: int, symbol_id: int, quote_type: int, from_ms: int, to_ms: int,
                        *, sleep=asyncio.sleep) -> list[tuple[int, int]]:
        """All ticks of one side (pb.QUOTE_BID / QUOTE_ASK) in [from_ms, to_ms], oldest first: pages with hasMore
        (newest first), paced to 5 requests per second, waiting retryAfter when blocked."""
        got: dict[int, int] = {}
        hi = to_ms
        while True:
            wait = self._hist_last + self.hist_interval - time.monotonic()
            if wait > 0:
                await sleep(wait)
            self._hist_last = time.monotonic()
            try:
                res = await self.request(pb.PT["TICKDATA_REQ"], pb.M["OAGetTickDataReq"](
                    payloadType=pb.PT["TICKDATA_REQ"], ctidTraderAccountId=account_id, symbolId=symbol_id,
                    type=quote_type, fromTimestamp=from_ms, toTimestamp=hi))
            except CTraderError as exc:
                if exc.retry_after:
                    await sleep(exc.retry_after)
                    continue
                raise
            page = decode_ticks(res.tickData)
            got.update(page)
            if not res.hasMore or not page or page[0][0] >= hi:
                break
            hi = page[0][0]
        return sorted(got.items())


async def open_session(creds: dict, *, demo: bool = False, host: str | None = None, port: int = PORT,
                       tls: bool = True, heartbeat: float = HEARTBEAT, save=tokens.save) -> tuple[Client, int]:
    """Connect, authenticate the app and the account (refreshing and saving the rotated token pair when the access
    token was refused). Returns (client, ctidTraderAccountId)."""
    c = Client(host or HOSTS["demo" if demo else "live"], port, tls=tls, heartbeat=heartbeat)
    await c.connect()
    try:
        await c.app_auth(creds["client_id"], creds["client_secret"])
        access = creds["access_token"]
        try:
            accts = await c.accounts(access)
        except CTraderError:
            access, new_refresh = await c.refresh(creds["refresh_token"])
            save(access, new_refresh)
            creds["access_token"], creds["refresh_token"] = access, new_refresh
            accts = await c.accounts(access)
        want = creds.get("account_id")
        ids = [a for a, live in accts if a == want] if want else [a for a, live in accts if live != demo] or [a for a, _ in accts]
        if not ids:
            raise CTraderError("NO_ACCOUNT", "no cTrader account on this token")
        await c.account_auth(ids[0], access)
        return c, ids[0]
    except BaseException:
        await c.close()
        raise
