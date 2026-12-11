"""The cTrader Open API messages this app uses, built at import from field descriptors (needs `protobuf>=5`).

Field numbers and payload types follow spotware/openapi-proto-messages (MIT, see NOTICE.md in this folder). Only the
messages the client needs are defined; a field this file does not know is skipped by the protobuf runtime.
The upstream generated `_pb2` files could not be fetched offline: replace this file with them if needed
(`M` maps the upstream message names without the `Proto` prefix).
"""

from __future__ import annotations

from google.protobuf import descriptor_pb2 as D
from google.protobuf import descriptor_pool, message_factory

PKG = "stm.ctrader"
_F = D.FieldDescriptorProto
_T = {"i32": _F.TYPE_INT32, "u32": _F.TYPE_UINT32, "i64": _F.TYPE_INT64, "u64": _F.TYPE_UINT64, "str": _F.TYPE_STRING,
      "bool": _F.TYPE_BOOL, "bytes": _F.TYPE_BYTES}

# payload types (ProtoPayloadType + ProtoOAPayloadType)
PT = {"HEARTBEAT": 51, "ERROR": 50, "APP_AUTH_REQ": 2100, "APP_AUTH_RES": 2101, "ACCOUNT_AUTH_REQ": 2102,
      "ACCOUNT_AUTH_RES": 2103, "SYMBOLS_LIST_REQ": 2114, "SYMBOLS_LIST_RES": 2115, "SUBSCRIBE_SPOTS_REQ": 2127,
      "SUBSCRIBE_SPOTS_RES": 2128, "SPOT_EVENT": 2131, "OA_ERROR": 2142, "TICKDATA_REQ": 2145,
      "TICKDATA_RES": 2146, "ACCOUNTS_BY_TOKEN_REQ": 2149, "ACCOUNTS_BY_TOKEN_RES": 2150, "DEPTH_EVENT": 2155,
      "SUBSCRIBE_DEPTH_REQ": 2156, "SUBSCRIBE_DEPTH_RES": 2157, "REFRESH_TOKEN_REQ": 2173, "REFRESH_TOKEN_RES": 2174}
QUOTE_BID, QUOTE_ASK = 1, 2

# name -> [(field, number, type or ".Message", label)], label: r required, o optional, p repeated
_SPEC: dict[str, list[tuple]] = {
    "Message": [("payloadType", 1, "u32", "r"), ("payload", 2, "bytes", "o"), ("clientMsgId", 3, "str", "o")],
    "HeartbeatEvent": [("payloadType", 1, "u32", "o")],
    "ErrorRes": [("payloadType", 1, "u32", "o"), ("errorCode", 2, "str", "r"), ("description", 3, "str", "o"),
                 ("maintenanceEndTimestamp", 4, "u64", "o")],
    "OAErrorRes": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "o"), ("errorCode", 3, "str", "r"),
                   ("description", 4, "str", "o"), ("maintenanceEndTimestamp", 5, "i64", "o"),
                   ("retryAfter", 6, "u64", "o")],
    "OAApplicationAuthReq": [("payloadType", 1, "u32", "o"), ("clientId", 2, "str", "r"), ("clientSecret", 3, "str", "r")],
    "OAApplicationAuthRes": [("payloadType", 1, "u32", "o")],
    "OAAccountAuthReq": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                         ("accessToken", 3, "str", "r")],
    "OAAccountAuthRes": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r")],
    "OACtidTraderAccount": [("ctidTraderAccountId", 1, "u64", "r"), ("isLive", 2, "bool", "o"),
                            ("traderLogin", 3, "i64", "o")],
    "OAGetAccountListByAccessTokenReq": [("payloadType", 1, "u32", "o"), ("accessToken", 2, "str", "r")],
    "OAGetAccountListByAccessTokenRes": [("payloadType", 1, "u32", "o"), ("accessToken", 2, "str", "r"),
                                         ("permissionScope", 3, "i32", "o"),
                                         ("ctidTraderAccount", 4, ".OACtidTraderAccount", "p")],
    "OALightSymbol": [("symbolId", 1, "i64", "r"), ("symbolName", 2, "str", "o"), ("enabled", 3, "bool", "o"),
                      ("baseAssetId", 4, "i64", "o"), ("quoteAssetId", 5, "i64", "o")],
    "OASymbolsListReq": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                         ("includeArchivedSymbols", 3, "bool", "o")],
    "OASymbolsListRes": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                         ("symbol", 3, ".OALightSymbol", "p")],
    "OASubscribeSpotsReq": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                            ("symbolId", 3, "i64", "p")],
    "OASubscribeSpotsRes": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r")],
    "OASpotEvent": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"), ("symbolId", 3, "i64", "r"),
                    ("bid", 4, "u64", "o"), ("ask", 5, "u64", "o")],
    "OADepthQuote": [("id", 1, "u64", "r"), ("size", 3, "u64", "r"), ("bid", 4, "u64", "o"), ("ask", 5, "u64", "o")],
    "OADepthEvent": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"), ("symbolId", 3, "u64", "r"),
                     ("newQuotes", 4, ".OADepthQuote", "p"), ("deletedQuotes", 5, "u64", "p")],
    "OASubscribeDepthQuotesReq": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                                  ("symbolId", 3, "i64", "p")],
    "OASubscribeDepthQuotesRes": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r")],
    "OATickData": [("timestamp", 1, "i64", "r"), ("tick", 2, "i64", "r")],
    "OAGetTickDataReq": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                         ("symbolId", 3, "i64", "r"), ("type", 4, "i32", "r"), ("fromTimestamp", 5, "i64", "r"),
                         ("toTimestamp", 6, "i64", "r")],
    "OAGetTickDataRes": [("payloadType", 1, "u32", "o"), ("ctidTraderAccountId", 2, "i64", "r"),
                         ("tickData", 3, ".OATickData", "p"), ("hasMore", 4, "bool", "r")],
    "OARefreshTokenReq": [("payloadType", 1, "u32", "o"), ("refreshToken", 2, "str", "r")],
    "OARefreshTokenRes": [("payloadType", 1, "u32", "o"), ("accessToken", 2, "str", "r"), ("tokenType", 3, "str", "o"),
                          ("expiresIn", 4, "i64", "r"), ("refreshToken", 5, "str", "r")],
}


def _build() -> dict:
    fd = D.FileDescriptorProto(name="stm_ctrader.proto", package=PKG, syntax="proto2")
    for name, fields in _SPEC.items():
        m = fd.message_type.add(name=name)
        for fname, num, typ, lab in fields:
            f = m.field.add(name=fname, number=num,
                            label={"r": _F.LABEL_REQUIRED, "o": _F.LABEL_OPTIONAL, "p": _F.LABEL_REPEATED}[lab])
            if typ.startswith("."):
                f.type, f.type_name = _F.TYPE_MESSAGE, f".{PKG}{typ}"
            else:
                f.type = _T[typ]
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fd)
    return {n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"{PKG}.{n}")) for n in _SPEC}


M = _build()
# payload type -> message class, for decoding what the server sends
BY_TYPE = {PT["HEARTBEAT"]: M["HeartbeatEvent"], PT["ERROR"]: M["ErrorRes"], PT["APP_AUTH_RES"]: M["OAApplicationAuthRes"],
           PT["ACCOUNT_AUTH_RES"]: M["OAAccountAuthRes"], PT["SYMBOLS_LIST_RES"]: M["OASymbolsListRes"],
           PT["SUBSCRIBE_SPOTS_RES"]: M["OASubscribeSpotsRes"], PT["SPOT_EVENT"]: M["OASpotEvent"],
           PT["OA_ERROR"]: M["OAErrorRes"], PT["TICKDATA_RES"]: M["OAGetTickDataRes"],
           PT["ACCOUNTS_BY_TOKEN_RES"]: M["OAGetAccountListByAccessTokenRes"], PT["DEPTH_EVENT"]: M["OADepthEvent"],
           PT["SUBSCRIBE_DEPTH_RES"]: M["OASubscribeDepthQuotesRes"], PT["REFRESH_TOKEN_RES"]: M["OARefreshTokenRes"],
           # requests too, so a local fake server can read what the client sends
           PT["APP_AUTH_REQ"]: M["OAApplicationAuthReq"], PT["ACCOUNT_AUTH_REQ"]: M["OAAccountAuthReq"],
           PT["ACCOUNTS_BY_TOKEN_REQ"]: M["OAGetAccountListByAccessTokenReq"], PT["SYMBOLS_LIST_REQ"]: M["OASymbolsListReq"],
           PT["SUBSCRIBE_SPOTS_REQ"]: M["OASubscribeSpotsReq"], PT["TICKDATA_REQ"]: M["OAGetTickDataReq"],
           PT["SUBSCRIBE_DEPTH_REQ"]: M["OASubscribeDepthQuotesReq"], PT["REFRESH_TOKEN_REQ"]: M["OARefreshTokenReq"]}
