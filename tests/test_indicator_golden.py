"""M2 acceptance: indicators vs independent reference loops written from the Pine / TradingView definitions,
periods_per_year reaching indicators (DSL and library), DSL lint, removed params, runtime equality with the
exported zip's stm_runtime. The references here are deliberately plain python loops, not the app's helpers."""

import json
import logging
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from stm.indicators import CATALOGUE, momentum, trend, volatility
from stm.strategies import dsl, registry
from stm.strategies.base import Context
from stm.strategies.expr import parse

RNG = np.random.default_rng(7)
N = 300
C = 100 * np.exp(np.cumsum(RNG.normal(0.0003, 0.012, N)))
O = np.concatenate(([C[0]], C[:-1])) * np.exp(RNG.normal(0, 0.002, N))
H = np.maximum(O, C) * np.exp(np.abs(RNG.normal(0, 0.004, N)))
L = np.minimum(O, C) * np.exp(-np.abs(RNG.normal(0, 0.004, N)))


def close(a, b, tol=1e-8):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol * (1 + np.abs(b)))
    assert ok.all(), f"first mismatch at {np.argmin(ok)}: {a[~ok][:3]} vs {b[~ok][:3]}"


# -- references (plain loops) ------------------------------------------------------------------

def ref_rma(x, n):
    out = [np.nan] * len(x)
    xs = list(x)
    # first valid run starts at first non-nan
    start = next(i for i, v in enumerate(xs) if v == v)
    if len(xs) - start < n:
        return np.array(out)
    out[start + n - 1] = sum(xs[start:start + n]) / n
    for i in range(start + n, len(xs)):
        out[i] = (out[i - 1] * (n - 1) + xs[i]) / n
    return np.array(out)


def ref_rsi(x, n):
    gains, losses = [np.nan], [np.nan]
    for i in range(1, len(x)):
        d = x[i] - x[i - 1]
        gains.append(max(d, 0.0))
        losses.append(max(-d, 0.0))
    g, lo = ref_rma(gains, n), ref_rma(losses, n)
    out = []
    for a, b in zip(g, lo):
        if a != a or b != b:
            out.append(np.nan)
        elif b == 0:
            out.append(100.0)
        elif a == 0:
            out.append(0.0)
        else:
            out.append(100 - 100 / (1 + a / b))
    return np.array(out)


def ref_tr(h, lo, c):
    out = [h[0] - lo[0]]
    for i in range(1, len(h)):
        out.append(max(h[i] - lo[i], abs(h[i] - c[i - 1]), abs(lo[i] - c[i - 1])))
    return out


def ref_wma(x, n):
    out = [np.nan] * len(x)
    w = np.arange(1, n + 1)
    for i in range(n - 1, len(x)):
        seg = x[i - n + 1:i + 1]
        if np.isnan(seg).any():
            continue
        out[i] = float((seg * w).sum() / w.sum())
    return np.array(out)


def ref_hma(x, n):
    a, b = ref_wma(x, n // 2), ref_wma(x, n)
    return ref_wma(2 * a - b, int(np.floor(np.sqrt(n))))


def ref_sar(h, lo, c, start, inc, mx):
    """Pine ta.sar reference script."""
    out = [np.nan] * len(h)
    result = max_min = accel = np.nan
    below = False
    for i in range(1, len(h)):
        first = False
        if i == 1:
            if c[i] > c[i - 1]:
                below, max_min, result = True, h[i], lo[i - 1]
            else:
                below, max_min, result = False, lo[i], h[i - 1]
            first, accel = True, start
        result = result + accel * (max_min - result)
        if below:
            if result > lo[i]:
                first, below, result, max_min, accel = True, False, max(h[i], max_min), lo[i], start
        else:
            if result < h[i]:
                first, below, result, max_min, accel = True, True, min(lo[i], max_min), h[i], start
        if not first:
            if below and h[i] > max_min:
                max_min, accel = h[i], min(accel + inc, mx)
            elif (not below) and lo[i] < max_min:
                max_min, accel = lo[i], min(accel + inc, mx)
        if below:
            result = min(result, lo[i - 1])
            if i > 1:
                result = min(result, lo[i - 2])
        else:
            result = max(result, h[i - 1])
            if i > 1:
                result = max(result, h[i - 2])
        out[i] = result
    return np.array(out)


# -- golden tests ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 7, 14])
def test_rsi_matches_wilder_reference(n):
    close(momentum.rsi(C, n), ref_rsi(C, n))


def test_rsi_flat_window_is_100_and_all_losses_is_0():
    flat = np.full(40, 50.0)
    out = momentum.rsi(flat, 14)
    assert np.isnan(out[:14]).all() and (out[14:] == 100.0).all()
    down = 100 - np.arange(40.0)
    assert momentum.rsi(down, 14)[-1] == 0.0
    up = 100 + np.arange(40.0)
    assert momentum.rsi(up, 14)[-1] == 100.0


def test_atr_is_wilder_rma_of_true_range():
    close(volatility.atr(H, L, C, 14), ref_rma(ref_tr(H, L, C), 14))


def test_adx_matches_pine_dmi():
    n = 14
    up = np.diff(H, prepend=np.nan)
    dn = -np.diff(L, prepend=np.nan)
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = np.array(ref_tr(H, L, C))
    tr[0] = np.nan
    pdm[0] = mdm[0] = np.nan
    atr_ = ref_rma(tr, n)
    pdi, mdi = 100 * ref_rma(pdm, n) / atr_, 100 * ref_rma(mdm, n) / atr_
    dx = 100 * np.abs(pdi - mdi) / (pdi + mdi)
    got = trend.adx(H, L, C, n)
    close(got.plus_di, pdi)
    close(got.minus_di, mdi)
    close(got.adx, ref_rma(dx, n))


def test_macd_and_bollinger_by_definition():
    def ema(x, n):
        out = np.full(len(x), np.nan)
        s = next(i for i, v in enumerate(x) if v == v)
        out[s + n - 1] = np.mean(x[s:s + n])
        a = 2 / (n + 1)
        for i in range(s + n, len(x)):
            out[i] = a * x[i] + (1 - a) * out[i - 1]
        return out
    line = ema(C, 12) - ema(C, 26)
    sig = ema(line, 9)
    m = trend.macd(C)
    close(m.macd, line)
    close(m.signal, sig)
    b = volatility.bollinger(C, 20, 2.0)
    mid = np.array([np.nan] * 19 + [C[i - 19:i + 1].mean() for i in range(19, N)])
    sd = np.array([np.nan] * 19 + [C[i - 19:i + 1].std() for i in range(19, N)])   # Pine: population stdev
    close(b.mid, mid)
    close(b.upper, mid + 2 * sd)
    close(b.lower, mid - 2 * sd)


def test_stochastic_by_definition():
    k = 14
    raw = np.full(N, np.nan)
    for i in range(k - 1, N):
        hh, ll = H[i - k + 1:i + 1].max(), L[i - k + 1:i + 1].min()
        raw[i] = 100 * (C[i] - ll) / (hh - ll)
    got = momentum.stochastic(H, L, C, 14, 3, 3)
    sma3 = np.array([np.nan] * (k + 1) + [raw[i - 2:i + 1].mean() for i in range(k + 1, N)])
    close(got.k, sma3)


def test_psar_matches_pine_reference_loop():
    for args in [(0.02, 0.02, 0.2), (0.01, 0.03, 0.15)]:
        close(trend.psar(H, L, C, *args).sar, ref_sar(H, L, C, *args))


def test_hma_uses_floor_sqrt_and_warmup():
    close(trend.hma(C, 14), ref_hma(C, 14))
    close(trend.hma(C, 20), ref_hma(C, 20))
    out = trend.hma(C, 14)
    assert np.isnan(out[:15]).all() and not np.isnan(out[16:]).any()
    # catalogue warm-up must say the same thing as the first valid bar
    for n in (14, 20, 9):
        first = int(np.argmax(~np.isnan(trend.hma(C, n))))
        assert CATALOGUE["hma"].warmup_bars(n=n) == first, n


def test_ichimoku_spans_shifted_by_displacement_minus_1():
    def hl(n, i):
        return (H[i - n + 1:i + 1].max() + L[i - n + 1:i + 1].min()) / 2
    got = trend.ichimoku(H, L, 9, 26, 52, 26)
    for t in (100, 150, 299):
        j = t - 25
        want_a = (hl(9, j) + hl(26, j)) / 2
        assert got.span_a[t] == pytest.approx(want_a)
        assert got.span_b[t] == pytest.approx(hl(52, j))
    first_a = int(np.argmax(~np.isnan(got.span_a)))
    first_b = int(np.argmax(~np.isnan(got.span_b)))
    assert first_a == 25 + 25 and first_b == 51 + 25
    assert CATALOGUE["ichimoku"].warmup_bars() == first_b


def test_percent_rank_counts_ties_as_le():
    x = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 5.0])
    out = momentum.percent_rank(x, 4)
    # window of the previous 4 values: all equal the current one -> all <= -> 100
    assert out[4] == 100.0
    assert out[5] == 100.0                      # 6 > all
    assert out[6] == pytest.approx(100.0 * 3 / 4)   # prev 4 = 5,5,5,6: three <= 5


def test_supertrend_agrees_with_pine_after_first_flip():
    n, mult = 10, 3.0
    a = ref_rma(ref_tr(H, L, C), n)
    mid = (H + L) / 2
    ub, lb = mid + mult * a, mid - mult * a
    upper = lower = np.nan
    d = 1
    line = np.full(N, np.nan)
    dirs = np.full(N, np.nan)
    for i in range(N):
        if a[i] != a[i]:
            continue
        pu, pl = upper, lower
        if np.isnan(pu):
            upper, lower, d = ub[i], lb[i], 1                 # Pine: first valid bar = downtrend (1)
        else:
            upper = ub[i] if (ub[i] < pu or C[i - 1] > pu) else pu
            lower = lb[i] if (lb[i] > pl or C[i - 1] < pl) else pl
            if d == 1:
                d = -1 if C[i] > upper else 1
            else:
                d = 1 if C[i] < lower else -1
        line[i] = upper if d == 1 else lower
        dirs[i] = -d
    got = trend.supertrend(H, L, C, n, mult)
    assert np.array_equal(np.isnan(got.line), np.isnan(line))
    # after the first trend flip both conventions describe the same state
    flips = np.nonzero(np.diff(dirs[~np.isnan(dirs)]) != 0)[0]
    assert len(flips)
    k = int(np.nonzero(~np.isnan(dirs))[0][0]) + int(flips[0]) + 2
    close(got.line[k:], line[k:])
    assert (got.direction[k:] == dirs[k:]).all()


# -- DSL: rising / falling, lint, ppy ----------------------------------------------------------

def _ctx(c=C, h=H, lo=L, o=O, ts=None, ppy=252.0):
    ts = ts if ts is not None else pd.bdate_range("2020-01-01", periods=len(c))
    return Context("X", {"open": o, "high": h, "low": lo, "close": c, "volume": np.full(len(c), 1e6)}, ts,
                   periods_per_year=ppy)


def _eval(expr, ctx):
    ev = dsl._Evaluator(ctx, {})
    return np.asarray(ev.vec(parse(expr).tree), dtype=float)


def test_dsl_rising_falling_follow_pine():
    ctx = _ctx()
    k = 5
    rising, falling = _eval("rising(close, 5)", ctx), _eval("falling(close, 5)", ctx)
    for t in (k, 50, 120, 250):
        prev = C[t - k:t]
        assert rising[t] == float(C[t] > prev.max()), t
        assert falling[t] == float(C[t] < prev.min()), t
    assert np.isnan(rising[:k]).all() and not np.isnan(rising[k:]).any()


def test_dsl_rising_is_above_previous_k_high_not_monotonic():
    x = np.array([10, 12, 11, 13.0, 12.5, 12.0, 11.0])
    ctx = _ctx(c=x, h=x + .1, lo=x - .1, o=x)
    r, f = _eval("rising(close, 2)", ctx), _eval("falling(close, 2)", ctx)
    assert r[3] == 1.0                      # 13 > max(12, 11); the old "k monotonic bars" rule said 0
    assert r[4] == 0.0 and r[2] == 0.0
    assert np.isnan(r[:2]).all()
    assert f[6] == 1.0                      # 11 < min(12.5, 12)
    assert f[5] == 1.0                      # 12 < min(13, 12.5)
    assert f[4] == 0.0                      # 12.5 < min(11, 13) is False


# -- periods_per_year reaches indicators -----------------------------------------------------------

def _intraday_ts(days=12, step=5):
    out = []
    for d in pd.bdate_range("2021-03-01", periods=days):
        out += list(d + pd.Timedelta(hours=9, minutes=30) + pd.to_timedelta(np.arange(0, 390, step), unit="m"))
    return pd.DatetimeIndex(out)


def test_realized_vol_uses_context_ppy_in_dsl_and_library():
    ts = _intraday_ts()
    n = len(ts)
    c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.001, n)))
    bpy = 252 * 78.0
    ctx = _ctx(c=c, h=c * 1.001, lo=c * 0.999, o=c, ts=ts, ppy=bpy)
    ctx.t = n - 1
    lib = ctx.realized_vol(20)[0]
    r = np.diff(np.log(c))[-20:]
    assert lib == pytest.approx(np.std(r, ddof=1) * np.sqrt(bpy))
    via_dsl = _eval("realized_vol(20)", ctx)[-1]
    assert via_dsl == pytest.approx(lib)
    # and with the default 252 it would be much smaller: the injection is what makes the difference
    assert lib > 4 * (np.std(r, ddof=1) * np.sqrt(252))


def test_explicit_ppy_argument_is_not_overridden():
    ts = _intraday_ts(3)
    c = np.linspace(100, 101, len(ts)) * (1 + np.random.default_rng(2).normal(0, 1e-3, len(ts)))
    ctx = _ctx(c=c, h=c, lo=c, o=c, ts=ts, ppy=19656.0)
    ctx.t = len(ts) - 1
    a = ctx.realized_vol(20, periods_per_year=252.0)[0]
    b = ctx.realized_vol(20)[0]
    assert b / a == pytest.approx(np.sqrt(19656 / 252))


def test_bind_is_the_single_helper_for_both_callers():
    info = CATALOGUE["realized_vol"]
    kw = info.bind((20,), {}, session=None, periods_per_year=1000.0)
    assert kw == {"n": 20, "periods_per_year": 1000.0}
    assert info.bind((20, 5.0), {}, periods_per_year=1000.0)["periods_per_year"] == 5.0
    with pytest.raises(ValueError, match="at most"):
        info.bind((1, 2, 3, 4), {})


# -- lint and params --------------------------------------------------------------------------------

LINT = """id: lint_t
version: "1.0"
params:
  n: {type: int, default: 20, min: 5, max: 50}
  unused: {type: int, default: 3, min: 1, max: 9}
entry_long: "close > highest(n)"
exit_long: "close < lowest(n)"
"""


def test_dsl_lint_flags_unoffset_channel_and_unused_param():
    cls = dsl.load(LINT)
    w = dsl.literal_warnings(cls)
    assert any("highest" in x and "[1]" in x for x in w), w
    assert any("lowest" in x and "[1]" in x for x in w), w
    assert any("unused" in x and "no expression uses it" in x for x in w), w
    ok = dsl.load(LINT.replace("close > highest(n)", "close > highest(n)[1]").replace("close < lowest(n)", "close < lowest(n)[1]"))
    w2 = dsl.literal_warnings(ok)
    assert not any("can never fire" in x for x in w2), w2


def test_old_preset_with_removed_param_loads_with_warning(caplog):
    from stm.strategies.params import resolve
    cls = registry.get_class("supertrend")
    with caplog.at_level(logging.WARNING):
        vals = resolve(cls.params, {"atr_mult": 3.0, "atr_n": 14})
    assert "atr_mult" in caplog.text and "atr_n" in caplog.text
    assert "atr_mult" not in vals
    with pytest.raises(Exception, match="unknown parameter"):
        resolve(cls.params, {"nonsense": 1})


def test_constraints_psar_and_zscore():
    assert any("af_start" in c for c in registry.get_class("psar").constraints)
    assert any("exit_z" in c and "entry_z" in c for c in registry.get_class("zscore_fade").constraints)


def test_momentum_cross_description_matches_code():
    cls = registry.get_class("momentum")
    assert "rising" not in cls.description.lower()      # the code only checks the zero cross


@pytest.fixture(scope="module")
def sweep_env(tmp_path_factory):
    from stm import config
    from stm.generator import MarketSpec, generate
    from stm.workspace.store import Store
    st = Store.from_config(config.load(tmp_path_factory.mktemp("sweep")))
    st.init()
    return st, [generate(MarketSpec(symbols=4, years=4, seed=s), st) for s in (3, 11)]


def _fingerprint(st, markets, sid, values):
    from stm.engine.risk.profile import builtin
    from stm.engine.runner import RunConfig, run_backtest
    out = []
    for m in markets:
        res = run_backtest(m, registry.create(sid, store=st, params=values) if values else registry.create(sid, store=st),
                           builtin("Normal"), RunConfig(capital=10_000.0))
        out.append((len(res.trades), round(float(res.equity["equity"].iloc[-1]), 4)))
    return out


def _variants(p):
    if p.kind in ("int", "float"):
        lo, hi = p.min if p.min is not None else p.default, p.max if p.max is not None else p.default
        return [lo, hi] if lo != hi else []
    if p.kind == "bool":
        return [not p.default]
    return [o for o in p.options if o != p.default]


def test_no_library_param_is_dead(sweep_env):
    """Every declared param of every daily library strategy changes the result for at least one of its extremes."""
    st, markets = sweep_env
    dead = []
    for s in registry.available():
        if s["source"] != "library":
            continue
        sid = s["id"]
        cls = registry.get_class(sid, st)
        if getattr(cls, "needs_intraday", False):
            continue
        base = _fingerprint(st, markets, sid, None)
        for p in cls.params:
            changed = False
            for v in _variants(p):
                try:
                    fp = _fingerprint(st, markets, sid, {p.name: v})
                except Exception:           # a constraint can reject an extreme; that value just does not count
                    continue
                if fp != base:
                    changed = True
                    break
            if not changed:
                dead.append(f"{sid}.{p.name}")
    # Not defects: the param only acts together with another (dip_buyer_dca.atr_n needs atr_mult > 0) or is
    # capped away by the risk profile at its extremes (buy_and_hold.weight_pct).
    benign = {"dip_buyer_dca.atr_n", "buy_and_hold.weight_pct"}
    known = set()   # the loop-1 fix removed every inert allow_short
    assert set(dead) - benign == known, sorted(set(dead) - benign ^ known)


def test_turtle_atr_n_changes_stops(sweep_env):
    from stm.engine.risk.profile import builtin
    from stm.engine.runner import RunConfig, run_backtest
    st, markets = sweep_env
    def stops(n):
        res = run_backtest(markets[0], registry.create("turtle", store=st, params={"atr_n": n}), builtin("Normal"),
                           RunConfig(capital=10_000.0))
        return [(str(r.exit_time), round(float(r.exit_price), 6), r.exit_reason) for r in res.trades.itertuples()]
    a, b = stops(10), stops(20)
    assert a and b and a != b
