"""Indicators against hand-computed references (TradingView conventions)."""

import numpy as np
import pytest

from stm import indicators as ind
from stm.indicators import _core, momentum, trend, volatility

X = np.array([10.0, 11.0, 12.0, 11.0, 13.0, 14.0, 13.0, 15.0, 16.0, 15.0])
H = X + 1.0
L = X - 1.0


def nan_eq(a, b, tol=1e-9):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    both = np.isnan(a) & np.isnan(b)
    assert np.all(both | (np.abs(a - b) <= tol)), (a, b)


def test_sma_and_window_nans():
    nan_eq(_core.sma(X, 3), [np.nan, np.nan, 11, 34 / 3, 12, 38 / 3, 40 / 3, 14, 44 / 3, 46 / 3])


def test_ema_seeded_with_sma():
    out = _core.ema(X, 3)
    alpha = 0.5
    ref = [np.nan, np.nan, 11.0]
    for v in X[3:]:
        ref.append(ref[-1] + alpha * (v - ref[-1]))
    nan_eq(out, ref)


def test_rma_is_wilder():
    out = _core.rma(X, 4)
    ref = [np.nan] * 3 + [np.mean(X[:4])]
    for v in X[4:]:
        ref.append(ref[-1] + (v - ref[-1]) / 4)
    nan_eq(out, ref)


def test_wma():
    out = _core.wma(X, 3)
    assert out[2] == pytest.approx((10 * 1 + 11 * 2 + 12 * 3) / 6)
    assert out[9] == pytest.approx((15 * 1 + 16 * 2 + 15 * 3) / 6)


def test_highest_lowest_shift_diff():
    nan_eq(_core.highest(X, 3)[2:5], [12, 12, 13])
    nan_eq(_core.lowest(X, 3)[2:5], [10, 11, 11])
    nan_eq(_core.shift(X, 2)[:3], [np.nan, np.nan, 10])
    nan_eq(_core.diff(X)[:3], [np.nan, 1, 1])


def test_rsi_wilder_reference():
    out = momentum.rsi(X, 3)
    d = np.diff(X)
    g, lo = np.maximum(d, 0), np.maximum(-d, 0)
    ag, al = g[:3].mean(), lo[:3].mean()
    ref = [100 - 100 / (1 + ag / al)]
    for gi, li in zip(g[3:], lo[3:]):
        ag += (gi - ag) / 3
        al += (li - al) / 3
        ref.append(100 - 100 / (1 + ag / al))
    assert np.isnan(out[:3]).all()
    nan_eq(out[3:], ref)


def test_rsi_edges():
    assert momentum.rsi(np.arange(1.0, 30.0), 14)[-1] == 100.0     # no losses
    assert momentum.rsi(np.full(30, 5.0), 14)[-1] == 100.0         # flat (TradingView: no losses -> 100)


def test_true_range_and_atr():
    c = np.array([10.0, 12.0, 9.0, 11.0])
    h = np.array([11.0, 13.0, 11.0, 12.0])
    lo = np.array([9.0, 10.0, 8.0, 10.0])
    tr = volatility.true_range(h, lo, c)
    # bar 0: h-l; then max(h-l, |h-prev c|, |l-prev c|)
    nan_eq(tr, [2.0, 3.0, 4.0, 3.0])   # bar 3: |high - prev close| = 3
    atr = volatility.atr(h, lo, c, 2)
    nan_eq(atr, [np.nan, 2.5, 2.5 + (4.0 - 2.5) / 2, 3.25 + (3.0 - 3.25) / 2])


def test_bollinger_population_std():
    b = volatility.bollinger(X, 4, 2.0)
    w = X[-4:]
    mid, sd = w.mean(), w.std(ddof=0)
    assert b.mid[-1] == pytest.approx(mid)
    assert b.upper[-1] == pytest.approx(mid + 2 * sd)
    assert b.lower[-1] == pytest.approx(mid - 2 * sd)


def test_donchian():
    d = volatility.donchian(H, L, 3)
    assert d.upper[4] == pytest.approx(14.0) and d.lower[4] == pytest.approx(10.0)
    assert d.mid[4] == pytest.approx(12.0)


def test_macd_is_ema_difference():
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.standard_normal(200))
    m = trend.macd(c, 12, 26, 9)
    nan_eq(m.macd, _core.ema(c, 12) - _core.ema(c, 26))
    nan_eq(m.hist, m.macd - m.signal)


def test_roc_momentum_williams_stoch():
    assert momentum.roc(X, 2)[4] == pytest.approx((13 / 12 - 1) * 100)
    assert momentum.momentum(X, 2)[4] == pytest.approx(1.0)
    hh, ll = _core.highest(H, 3)[4], _core.lowest(L, 3)[4]
    assert momentum.williams_r(H, L, X, 3)[4] == pytest.approx((hh - X[4]) / (hh - ll) * -100)
    st = momentum.stochastic(H, L, X, 3, 1, 1)
    assert st.k[4] == pytest.approx((X[4] - ll) / (hh - ll) * 100)


def test_ibs_and_streak():
    assert momentum.ibs(np.array([12.0]), np.array([10.0]), np.array([11.5]))[0] == pytest.approx(0.75)
    nan_eq(momentum.streak(np.array([1.0, 2, 3, 2, 1, 1, 2])), [np.nan, 1, 2, -1, -2, 0, 1])


def test_supertrend_and_psar_flip_with_trend():
    up = np.linspace(100, 200, 120)
    st = trend.supertrend(up + 1, up - 1, up, 10, 3.0)
    assert st.direction[-1] == 1
    down = up[::-1]
    st2 = trend.supertrend(down + 1, down - 1, down, 10, 3.0)
    assert st2.direction[-1] == -1
    ps = trend.psar(up + 1, up - 1, up)
    assert ps.sar[-1] < up[-1]


def test_adx_strong_trend():
    up = np.linspace(100, 200, 200)
    a = trend.adx(up + 1, up - 1, up, 14)
    assert a.adx[-1] > 50 and a.plus_di[-1] > a.minus_di[-1]


def test_length_validation():
    with pytest.raises(ValueError):
        _core.sma(X, 0)


def test_catalogue_entries_callable_on_market_data():
    """Every catalogue indicator runs on generated bars and returns arrays of bar length."""
    from stm.generator import MarketSpec, generate

    df = generate(MarketSpec(symbols=1, years=2, seed=1)).bars["SYM01"]
    cols = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}
    extra = {"x": cols["close"], "asset_close": cols["close"], "a_close": cols["close"],
             "market_close": cols["close"], "b_close": cols["close"]}
    n = len(df)
    for name, info in ind.CATALOGUE.items():
        args = [cols.get(i, extra.get(i)) for i in info.inputs]
        if any(a is None for a in args):
            continue
        kw = {k: (14 if k in ("n", "length", "lookback") else 10) for k, v in info.params.items() if v is None}
        if "session" in info.params:
            kw["session"] = df["timestamp"].dt.normalize().to_numpy()
        out = info.func(*args, **kw)
        parts = out.values() if isinstance(out, dict) else (out if isinstance(out, tuple) else [out])
        for p in parts:
            assert len(np.asarray(p)) == n, name
        first = np.asarray(list(parts)[0], float)
        assert np.isfinite(first).any(), name
