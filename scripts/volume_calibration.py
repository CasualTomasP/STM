"""Volume stylized facts, real Alpaca vs generated, per timeframe (source of the VOLUME_* constants in candles.py).
Run: .venv/Scripts/python.exe -I scripts/volume_calibration.py dist/stm/market_data [real|synth|both]"""
import sys, glob
import numpy as np, pandas as pd

sys.path.insert(0, r"E:\Repo\StrategyTestMockUp\src")
TF = {"1Min": 1, "5Min": 5, "15Min": 15, "1Hour": 60}


def intraday(df: pd.DataFrame, k: int) -> dict:
    """df: RTH bars with day, slot (bar index in day), open, close, volume[, trade_count]."""
    bpd = -(-390 // k)
    df = df[df.groupby("day")["slot"].transform("size") == bpd]
    day, slot = df["day"].to_numpy(), df["slot"].to_numpy()
    v = df["volume"].to_numpy(float)
    share = v / pd.Series(v).groupby(day).transform("sum").to_numpy() * bpd
    shape = pd.Series(share).groupby(slot).median().to_numpy()
    lv = np.log(np.maximum(v, 1)) - np.log(shape[slot])
    dm = lambda a: a - pd.Series(a).groupby(day).transform("mean").to_numpy()
    lv = dm(lv)
    r = np.abs(np.log(df["close"].to_numpy() / df["open"].to_numpy()))
    x = dm(r / np.maximum(pd.Series(r).groupby(slot).transform("median").to_numpy() / 0.6745, 1e-12))
    b = float(np.polyfit(x, lv, 1)[0])
    res = pd.Series(lv - b * x)
    out = {"open": shape[0], "mid": float(np.min(shape)), "close": shape[-1], "slope": b,
           "res_sd": float(res.std()), "res_ac1": float(res.autocorr(1))}
    if "trade_count" in df:
        out["trade_size"] = float(np.median(v / np.maximum(df["trade_count"].to_numpy(float), 1)))
    return out


def daily(d: pd.DataFrame) -> dict:
    if "liquidity" in d:                      # synthetic: score the base model, not crunch / halt days
        d = d.assign(volume=d["volume"].where(d["liquidity"] >= 1))
    lv = np.log(d["volume"].astype(float)).reset_index(drop=True)
    r = np.log(d["close"].astype(float)).diff().reset_index(drop=True)
    sdv = r.abs().rolling(60, min_periods=20).median().shift(1) / 0.6745
    x, det = r.abs() / sdv, lv - lv.rolling(60, min_periods=20).mean()
    ok = x.notna() & det.notna()
    return {"ac1": lv.autocorr(1), "ac20": lv.autocorr(20), "ac60": lv.autocorr(60), "detr_ac1": det.autocorr(1),
            "detr_sd": det.std(), "slope": float(np.polyfit(x[ok], det[ok], 1)[0]),
            "corr": float(np.corrcoef(x[ok], det[ok])[0, 1]),
            "down2sd": float(det[r < -2 * sdv].mean()), "up2sd": float(det[r > 2 * sdv].mean())}


def real(root):
    res = {tf: [] for tf in TF} | {"1Day": []}
    for sd in sorted(glob.glob(f"{root}/alpaca/*/1Min")):
        d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{sd}/*.parquet"))])
        t = d["timestamp"].dt.tz_convert("America/New_York")
        m = (t.dt.hour * 60 + t.dt.minute - 570).to_numpy()
        keep = (m >= 0) & (m < 390)
        d, m, day = d[keep], m[keep], t.dt.date.to_numpy()[keep]
        for tf, k in TF.items():
            g = d.assign(day=day, slot=m // k).groupby(["day", "slot"]).agg(
                open=("open", "first"), close=("close", "last"), volume=("volume", "sum"),
                trade_count=("trade_count", "sum")).reset_index()
            res[tf].append(intraday(g, k))
        res["1Day"].append(daily(pd.read_parquet(sd[:-5] + "/1Day.parquet")))
    return {tf: pd.DataFrame(v).median() for tf, v in res.items()}


def synth(preset="realistic", symbols=10, seed=1, options=None):
    from stm.generator.universe import MarketSpec, generate
    res = {}
    for tf, k in TF.items():
        m = generate(MarketSpec(preset=preset, symbols=symbols, years=1, seed=seed, timeframe=tf, options=options or {}))
        rows = []
        for b in m.bars.values():
            ts = pd.DatetimeIndex(b["timestamp"])
            rows.append(intraday(b.assign(day=ts.date, slot=(ts.hour * 60 + ts.minute - 570) // k), k))
        res[tf] = pd.DataFrame(rows).median()
    m = generate(MarketSpec(preset=preset, symbols=symbols, years=10, seed=seed, timeframe="1Day", options=options or {}))
    res["1Day"] = pd.DataFrame([daily(b) for b in m.bars.values()]).median()
    return res


if __name__ == "__main__":
    which = sys.argv[2] if len(sys.argv) > 2 else "both"
    R = real(sys.argv[1]) if which != "synth" else None
    S = synth() if which != "real" else None
    for tf in list(TF) + ["1Day"]:
        cols = {k: v[tf] for k, v in (("real", R), ("synth", S)) if v is not None}
        print(f"--- {tf}\n" + pd.DataFrame(cols).round(3).T.to_string())
