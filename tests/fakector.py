"""A local plain-TCP fake of the cTrader Open API server (no network): enough for auth, ticks, depth and token rotation."""

import asyncio

from stm.marketdata.ctrader import client as ct
from stm.marketdata.ctrader import pb

PT, M = pb.PT, pb.M


class Fake:
    def __init__(self, *, valid_access=("AT1",), refresh_to=("AT2", "RT2"), symbols=None, page=3, block_first_tick=0.0):
        self.valid_access, self.refresh_to = set(valid_access), refresh_to
        self.symbols = symbols or {"EURUSD": 11, "USDJPY": 12}
        self.ticks = {}                      # (symbolId, quoteType) -> [(ts_ms, price_int)] chronological
        self.page, self.block_first_tick = page, block_first_tick
        self.seen = []                       # (payloadType, message)
        self.tick_times = []
        self.on_depth_sub = None             # async fn(send) after a depth subscribe
        self.on_spot_sub = None
        self.heartbeats = 0
        self.connections = 0
        self.writers = []
        self.server = None
        self.port = None

    async def start(self):
        self.server = await asyncio.start_server(self._conn, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def stop(self):
        for w in self.writers:
            w.close()
        self.server.close()
        await self.server.wait_closed()

    def drop_all(self):
        for w in self.writers:
            w.close()
        self.writers = []

    async def _conn(self, reader, writer):
        self.connections += 1
        self.writers.append(writer)

        async def send(ptype, msg=None, mid=None):
            writer.write(ct.frame(ptype, msg, mid))
            await writer.drain()

        try:
            while True:
                ptype, msg, mid = await ct.read_frame(reader)
                self.seen.append((ptype, msg))
                await self._handle(ptype, msg, mid, send)
        except (ct.Disconnected, ConnectionError, OSError):
            pass

    async def _err(self, send, mid, code, retry=0):
        await send(PT["OA_ERROR"], M["OAErrorRes"](payloadType=PT["OA_ERROR"], errorCode=code, retryAfter=retry), mid)

    async def _handle(self, ptype, msg, mid, send):
        if ptype == PT["HEARTBEAT"]:
            self.heartbeats += 1
        elif ptype == PT["APP_AUTH_REQ"]:
            await send(PT["APP_AUTH_RES"], M["OAApplicationAuthRes"](payloadType=PT["APP_AUTH_RES"]), mid)
        elif ptype == PT["ACCOUNTS_BY_TOKEN_REQ"]:
            if msg.accessToken not in self.valid_access:
                return await self._err(send, mid, "CH_ACCESS_TOKEN_INVALID")
            r = M["OAGetAccountListByAccessTokenRes"](payloadType=PT["ACCOUNTS_BY_TOKEN_RES"], accessToken=msg.accessToken)
            r.ctidTraderAccount.add(ctidTraderAccountId=777, isLive=False)
            await send(PT["ACCOUNTS_BY_TOKEN_RES"], r, mid)
        elif ptype == PT["REFRESH_TOKEN_REQ"]:
            at, rt = self.refresh_to
            self.valid_access = {at}
            await send(PT["REFRESH_TOKEN_RES"], M["OARefreshTokenRes"](payloadType=PT["REFRESH_TOKEN_RES"], accessToken=at,
                                                                      refreshToken=rt, expiresIn=2_000_000), mid)
        elif ptype == PT["ACCOUNT_AUTH_REQ"]:
            await send(PT["ACCOUNT_AUTH_RES"], M["OAAccountAuthRes"](payloadType=PT["ACCOUNT_AUTH_RES"],
                                                                     ctidTraderAccountId=msg.ctidTraderAccountId), mid)
        elif ptype == PT["SYMBOLS_LIST_REQ"]:
            r = M["OASymbolsListRes"](payloadType=PT["SYMBOLS_LIST_RES"], ctidTraderAccountId=msg.ctidTraderAccountId)
            for n, i in self.symbols.items():
                r.symbol.add(symbolId=i, symbolName=n[:3] + "/" + n[3:])
            await send(PT["SYMBOLS_LIST_RES"], r, mid)
        elif ptype == PT["SUBSCRIBE_SPOTS_REQ"]:
            await send(PT["SUBSCRIBE_SPOTS_RES"], M["OASubscribeSpotsRes"](payloadType=PT["SUBSCRIBE_SPOTS_RES"],
                                                                           ctidTraderAccountId=msg.ctidTraderAccountId), mid)
            if self.on_spot_sub:
                await self.on_spot_sub(send, list(msg.symbolId))
        elif ptype == PT["SUBSCRIBE_DEPTH_REQ"]:
            await send(PT["SUBSCRIBE_DEPTH_RES"], M["OASubscribeDepthQuotesRes"](
                payloadType=PT["SUBSCRIBE_DEPTH_RES"], ctidTraderAccountId=msg.ctidTraderAccountId), mid)
            if self.on_depth_sub:
                await self.on_depth_sub(send, list(msg.symbolId))
        elif ptype == PT["TICKDATA_REQ"]:
            self.tick_times.append(asyncio.get_running_loop().time())
            if self.block_first_tick and len(self.tick_times) == 1:
                return await self._err(send, mid, "BLOCKED_PAYLOAD_TYPE", self.block_first_tick)
            allt = [t for t in self.ticks.get((msg.symbolId, msg.type), []) if msg.fromTimestamp <= t[0] <= msg.toTimestamp]
            newest = sorted(allt, reverse=True)
            chunk = newest[:self.page]
            r = M["OAGetTickDataRes"](payloadType=PT["TICKDATA_RES"], ctidTraderAccountId=msg.ctidTraderAccountId,
                                      hasMore=len(newest) > len(chunk))
            prev = None
            for ts, px in chunk:                                   # newest first; first absolute, then deltas
                r.tickData.add(timestamp=ts if prev is None else ts - prev[0], tick=px if prev is None else px - prev[1])
                prev = (ts, px)
            await send(PT["TICKDATA_RES"], r, mid)
