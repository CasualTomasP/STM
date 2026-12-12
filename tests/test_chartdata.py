"""Regime strips (Market / Backtest screens and HTML reports) and candle aggregation."""

import numpy as np
import pandas as pd

from stm.analytics import chartdata, svg


def test_short_history_gives_exact_runs():
    segs = chartdata.regime_strip(["bull", "bull", None, "crash", "bear"])
    assert segs == [{"from": 0.0, "to": 0.4, "regime": "bull"},
                    {"from": 0.6, "to": 0.8, "regime": "crash"},
                    {"from": 0.8, "to": 1.0, "regime": "bear"}]


def test_short_crash_in_long_history_is_never_hidden():
    """Regression (bug1.png): a 5-day crash in 10 years of minute bars was merged into 'bear'."""
    bpd = 390
    days = ["bull"] * 2400 + ["bear"] * 50 + ["crash"] * 5 + ["bear"] * 65
    labels = np.repeat(days, bpd)
    segs = chartdata.regime_strip(labels)
    crash = [s for s in segs if s["regime"] == "crash"]
    assert len(crash) == 1
    lo, hi = 2450 / 2520, 2455 / 2520
    assert crash[0]["from"] <= lo + 1e-9 and crash[0]["to"] >= hi - 1e-9    # covers the true crash days
    assert crash[0]["to"] - crash[0]["from"] < 0.01                         # and not much more
    one_bar = labels.copy()
    one_bar[:] = "range"
    one_bar[123_456] = "crash"
    assert any(s["regime"] == "crash" for s in chartdata.regime_strip(one_bar))


def test_other_regimes_use_bucket_majority():
    labels = np.array(["bull"] * 10_000, dtype=object)
    labels[5000:5003] = "bear"                       # far below a bucket: not drawn
    labels[7000:7600] = "range"                      # 6 % of the width: drawn
    segs = chartdata.regime_strip(labels)
    assert [s["regime"] for s in segs] == ["bull", "range", "bull"]
    assert abs(segs[1]["from"] - 0.70) < 0.005 and abs(segs[1]["to"] - 0.76) < 0.005
    assert chartdata.regime_strip(pd.Series(labels)) == segs


def test_segments_cover_the_width_without_gaps():
    rng = np.random.default_rng(0)
    labels = rng.choice(["bull", "bear", "range", "crash"], size=50_000, p=[0.5, 0.2, 0.29, 0.01])
    segs = chartdata.regime_strip(labels)
    assert segs[0]["from"] == 0.0 and segs[-1]["to"] == 1.0
    assert all(a["to"] == b["from"] for a, b in zip(segs, segs[1:]))
    assert all(a["regime"] != b["regime"] for a, b in zip(segs, segs[1:]))
    assert len(segs) <= chartdata.STRIP_BUCKETS


def test_report_svg_strip_shows_short_crash():
    labels = ["bull"] * 100_000
    labels[50_000:50_050] = ["crash"] * 50
    out = svg.regime_strip(labels)
    assert svg.REGIME_COLOURS["crash"] in out and out.count("<rect") == 3


def test_candles_aggregate_ohlc():
    df = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=10, freq="D"),
                       "open": np.arange(10.0), "high": np.arange(10.0) + 2, "low": np.arange(10.0) - 1,
                       "close": np.arange(10.0) + 0.5})
    c = chartdata.candles(df, 2)
    assert c[0] == {"t": "2020-01-01", "o": 0.0, "h": 6.0, "l": -1.0, "c": 4.5}
    assert c[1]["o"] == 5.0 and c[1]["c"] == 9.5


# --- zoomable market chart --------------------------------------------------------------------------

def _series(years=10, timeframe="1Day", seed=1):
    from stm.generator import MarketSpec, generate

    m = generate(MarketSpec(symbols=1, years=years, seed=seed, timeframe=timeframe))
    return chartdata.ChartSeries(m.bars["SYM01"], m.regimes["SYM01"], timeframe), m


def test_candle_size_follows_the_visible_range():
    """Regression: 1 and 10 years showed the same ~100 candles; now the candle size follows the zoom."""
    cs, _ = _series(10)
    assert cs.window()["size"] == "1Month"
    assert cs.window(0, 252, 260)["size"] == "1Day"            # a year fits as daily candles
    assert cs.window(0, 252 * 3, 260)["size"] == "1Week"
    one, _ = _series(1)
    assert one.window(max_candles=260)["size"] == "1Day"


def test_intraday_zoom_reaches_native_bars():
    cs, _ = _series(1, "1Hour")
    assert cs.window(0, 30)["size"] == "1Hour" and len(cs.window(0, 30)["candles"]) == 30
    assert cs.window(0, 7 * 60, 160)["size"] == "1Day"


def test_window_candles_cover_their_bars_exactly():
    cs, m = _series(3)
    b = m.bars["SYM01"]
    w = cs.window(40, 700, 50)
    cand = w["candles"]
    assert cand[0]["a"] == 40 and cand[-1]["b"] == 700
    assert all(x["b"] == y["a"] for x, y in zip(cand, cand[1:]))
    for c in cand[:5]:
        part = b.iloc[c["a"]:c["b"]]
        assert c["o"] == part["open"].iloc[0] and c["c"] == part["close"].iloc[-1]
        assert c["h"] == part["high"].max() and c["l"] == part["low"].min()
        assert c["g"] in ("bull", "bear", "range", "crash")
    assert cand[-1]["ma_fast"] is not None and cand[0]["ma_slow"] is None or cand[0]["a"] >= 199
    assert w["ma_info"] == {"fast": 50, "slow": 200, "unit": "d"}


def test_candle_regime_shows_a_crash_inside_it():
    cs, _ = _series(3)
    cs.lab = np.array(["bull"] * cs.n, dtype=object)
    cs.lab[300] = "crash"
    w = cs.window(max_candles=40)
    hit = [c for c in w["candles"] if c["a"] <= 300 < c["b"]]
    assert hit[0]["g"] == "crash"


def test_chosen_candle_size_and_step_up():
    cs, _ = _series(0.5, "5Min")
    names = [s["size"] for s in cs.sizes()]
    assert "1Min" not in names and {"5Min", "10Min", "30Min", "1Hour", "1Day", "1Week"} <= set(names)
    assert "15Min" in names                                       # whole multiples of the bars only
    assert cs.window(0, 300, 260, "10Min")["size"] == "10Min"
    assert len(cs.window(0, 300, 260, "30Min")["candles"]) == 300 * 5 // 30
    assert cs.window(None, None, 260, "5Min")["size"] == "1Day"  # half a year of 5-minute candles: steps up
    daily, _ = _series(3)
    assert [s["size"] for s in daily.sizes()][0] == "1Day"       # no intraday sizes on daily bars
