"""Market regimes (generator/labels.py, docs/knowledge.md section 7): bull / bear / crash / range by chart
structure and indicators; true labels dated with hindsight, the detector causal."""

import numpy as np
import pandas as pd
import pytest

from stm.generator import INDEX_SYMBOL, MarketSpec, generate, storage
from stm.generator import labels as L


def path(*legs, start=100.0, noise=0.006, seed=0):
    """Daily closes from legs of (days, total % move) with daily noise."""
    rng = np.random.default_rng(seed)
    out = [start]
    for days, move in legs:
        step = (1 + move / 100.0) ** (1.0 / days)
        for _ in range(days):
            out.append(out[-1] * step * (1 + noise * rng.standard_normal()))
    return np.array(out)


def ohlcv(c, spikes=(), base=1e6, seed=1):
    """OHLCV around closes: open = previous close, a small wick, volume 3x on `spikes` days."""
    rng = np.random.default_rng(seed)
    c = np.asarray(c, float)
    o = np.concatenate(([c[0]], c[:-1]))
    h = np.maximum(o, c) * 1.004
    lo = np.minimum(o, c) * 0.996
    v = base * np.exp(rng.normal(0, 0.1, len(c)))
    v[list(spikes)] *= 3.0
    return o, h, lo, c, v


def label(c, spikes=(), **kw):
    return L.label_days(*ohlcv(c, spikes), **kw)


def runs(lab):
    out, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            out.append((lab[s], s, i))
            s = i
    return out


# --- staircase -------------------------------------------------------------------------------

def test_staircase_up_and_down():
    up = path(*[(20, 10), (10, -4)] * 6, noise=0)
    down = path(*[(20, -10), (10, 4)] * 6, noise=0)
    assert L.staircase(up, 3)[-1] == 1
    assert L.staircase(down, 3)[-1] == -1
    assert (L.staircase(np.full(100, 50.0), 3) == 0).all()
    smooth = path((200, 30), noise=0)                      # no 5 % swings: monthly steps
    assert (L.staircase(smooth, 5) == 0).all() and L.monthly_steps(smooth)[-1] == 1


def test_staircase_is_causal():
    c = path((150, 30), (100, -25), (150, 20), seed=3)
    full = L.staircase(c, 5)
    for t in (60, 170, 260, 390):
        assert L.staircase(c[:t + 1], 5)[-1] == full[t]


# --- bull ------------------------------------------------------------------------------------

def test_staircase_up_above_a_rising_200_day_average_is_bull():
    c = path(*[(30, 9), (12, -4)] * 15, seed=1)
    lab = label(c)
    assert (lab[300:] == L.BULL).mean() > 0.8
    # hindsight: the bull run ends on its top
    assert lab[int(np.argmax(c))] == L.BULL


def test_bull_run_starts_at_its_low():
    c = path((260, 0, ), (400, 60), seed=2)
    lab = label(c)
    first = next(s for g, s, e in runs(lab) if g == L.BULL)
    low = int(np.argmin(c[200:300])) + 200
    assert abs(first - low) <= 30


# --- bear ------------------------------------------------------------------------------------

def test_fall_of_20_percent_with_a_death_cross_is_bear_dated_from_the_peak():
    c = path((300, 40), *[(25, -12), (10, 4)] * 8, (150, 0), seed=4)
    lab = label(c)
    peak = int(np.argmax(c))
    bears = [(s, e) for g, s, e in runs(lab) if g == L.BEAR]
    assert bears, runs(lab)
    s, e = bears[0]
    assert abs(s - peak) <= 15                            # dated back to the peak
    assert lab[int(np.argmin(c))] == L.BEAR               # ... down to the bottom
    assert (lab[peak + 1:int(np.argmin(c)) + 1] == L.BEAR).mean() > 0.8


def test_fall_under_20_percent_is_not_bear():
    c = path((300, 40), (60, -15), (300, 30), noise=0.003, seed=5)
    assert c[300:].min() / c[:301].max() > 0.82
    lab = label(c)
    assert L.BEAR not in set(lab)
    assert (lab[150:300] == L.BULL).mean() > 0.8              # a smooth rise steps up month by month


def test_fast_20_percent_dip_without_a_death_cross_is_not_bear():
    c = path((300, 40), (15, -22), (15, 25), (200, 20), seed=6)
    o, h, lo, cc, v = ohlcv(c)
    raw = L.classify(L.features(o, h, lo, cc, v, k=1.0))
    assert L.BEAR not in set(raw[300:340])


# --- crash -----------------------------------------------------------------------------------

def test_plunge_with_volume_spike_and_oversold_rsi_is_a_crash_from_peak_to_low():
    c = path((300, 30), (5, -25), (200, 20), noise=0.004, seed=7)
    lab = label(c, spikes=range(301, 306))
    crash = [(s, e) for g, s, e in runs(lab) if g == L.CRASH]
    assert len(crash) == 1
    s, e = crash[0]
    assert abs(s - 301) <= 2 and abs((e - 1) - 305) <= 2


def test_plunge_without_panic_volume_is_not_a_crash():
    c = path((300, 30), (5, -25), (200, 20), noise=0.004, seed=7)
    assert L.CRASH not in set(label(c))


def test_slow_decline_is_not_a_crash():
    c = path((300, 30), (120, -30), (100, 0), seed=8)
    assert L.CRASH not in set(label(c, spikes=range(300, 420)))


def test_small_drop_is_never_a_crash():
    c = path((300, 30), (5, -6), (200, 10), noise=0.004, seed=9)
    assert L.CRASH not in set(label(c, spikes=range(301, 306)))


def test_crash_size_scales_with_volatility():
    calm = path((300, 30), (5, -14), (100, 10), noise=0.006, seed=10)
    wild = path((300, 30), (5, -14), (100, 10), noise=0.03, seed=10)
    assert L.vol_scale(calm) == 1.0 and L.vol_scale(wild) > 1.5
    assert L.CRASH in set(label(calm, spikes=range(301, 306)))
    assert L.CRASH not in set(label(wild, spikes=range(301, 306)))


def test_crash_overrides_bear():
    c = path((300, 40), *[(25, -12), (10, 4)] * 4, (5, -25), (100, 0), seed=11)
    start = 300 + 35 * 4 + 1
    lab = label(c, spikes=range(start, start + 5))
    assert L.CRASH in set(lab) and L.BEAR in set(lab)
    assert (lab[start + 1:start + 4] == L.CRASH).all()


# --- sideways --------------------------------------------------------------------------------

def test_flat_tangled_market_is_range():
    # a horizontal channel: bounces between a floor near 95 and a ceiling near 105
    rng = np.random.default_rng(12)
    c = 100 + 5 * np.sin(np.arange(700) * 2 * np.pi / 40) + rng.normal(0, 0.4, 700)
    lab = label(c)
    assert (lab == L.RANGE).mean() > 0.8


def test_sideways_rule_needs_low_adx_and_flat_tangled_averages():
    # mean-reverting noise around 100: no trend strength
    rng = np.random.default_rng(21)
    x = np.zeros(700)
    for t in range(1, 700):
        x[t] = 0.9 * x[t - 1] + rng.normal(0, 0.8)
    c = 100 + x
    o, h, lo, cc, v = ohlcv(c)
    ft = L.features(o, h, lo, cc, v)
    assert ft.side[250:].mean() > 0.5                     # ADX < 20, flat and tangled averages
    up = path((700, 80), noise=0.003, seed=22)
    assert L.features(*ohlcv(up)).side[250:].mean() < 0.05


def test_every_day_has_one_of_the_four_labels():
    c = path((200, 25), (100, -30), (5, -20), (300, 0), (300, 50), seed=13)
    lab = label(c, spikes=range(301, 306))
    assert set(lab) <= set(L.TRUE_REGIMES) and len(lab) == len(c)


def test_short_runs_join_their_neighbours():
    c = path((200, 25), (100, -30), (300, 0), (300, 50), seed=14)
    for g, s, e in runs(label(c))[1:-1]:
        assert g == L.CRASH or e - s >= L.RULES.min_days


# --- old label names ---------------------------------------------------------------------------

def test_labels_from_1_3_0_count_as_range():
    assert L.DIRECTION["correction"] == L.RANGE and L.DIRECTION["rally"] == L.RANGE
    assert L.DIRECTION["crash"] == L.CRASH


# --- generated and saved markets -------------------------------------------------------------

def test_generated_markets_carry_labels_and_state():
    m = generate(MarketSpec(preset="vol_spike", symbols=2, years=3, seed=42))
    reg = m.regimes["SYM01"]
    assert list(reg.columns) == ["timestamp", "regime", "state"]
    assert set(reg["regime"].astype(str)) <= set(L.TRUE_REGIMES)
    assert m.meta["labels_version"] == L.VERSION
    assert m.meta["format_version"] == 4 and "episodes" in m.meta["regimes"]["bull"]
    assert "high_vol" not in m.meta["regimes"]
    assert m.meta["per_symbol"]["SYM01"]["regimes"]["days"] == 3 * 252


def test_generated_crashes_show_panic_volume():
    m = generate(MarketSpec(preset="crash_and_rebound", symbols=1, years=5, seed=1))
    b = m.bars[INDEX_SYMBOL]
    v = b["volume"].to_numpy(float)
    ratio = v / pd.Series(v).rolling(50).mean().shift(1).to_numpy()
    worst = int(np.nanargmin(np.diff(np.log(b["close"].to_numpy(float))))) + 1
    assert ratio[worst] > 2.0
    assert L.CRASH in set(m.regimes[INDEX_SYMBOL]["regime"].astype(str))


def test_intraday_labels_follow_days_and_realism_uses_daily_returns():
    m = generate(MarketSpec(symbols=1, years=1, seed=2, timeframe="1Hour"))
    reg, b = m.regimes["SYM01"], m.bars["SYM01"]
    per_day = pd.Series(reg["regime"].astype(str).to_numpy()).groupby(b["timestamp"].dt.date.to_numpy()).nunique()
    assert (per_day == 1).all()
    kurt = next(c for c in m.meta["per_symbol"]["SYM01"]["realism"]["checks"] if c["key"] == "kurtosis")
    assert kurt["value"] < 50


def test_label_bars_matches_label_days_on_daily_bars():
    m = generate(MarketSpec(symbols=1, years=3, seed=3))
    b = m.bars["SYM01"]
    days = L.label_days(*(b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")))
    assert list(L.label_bars(b)) == list(days)
    assert list(m.regimes["SYM01"]["regime"].astype(str)) == list(days)


def test_old_saved_markets_are_relabelled_on_load(ws):
    m = generate(MarketSpec(symbols=2, years=3, seed=9))
    storage.save(ws, m)
    p = ws.market_dir(m.id) / "regimes_SYM01.parquet"
    old = pd.DataFrame({"timestamp": m.regimes["SYM01"]["timestamp"], "regime": m.regimes["SYM01"]["state"].astype(str)})
    old.to_parquet(p, index=False)                            # format 3: hidden chain only
    reg = storage.load_regimes(ws, m.id, "SYM01")
    assert list(reg.columns) == ["timestamp", "regime", "state"]
    pd.testing.assert_series_equal(reg["regime"].astype(str), m.regimes["SYM01"]["regime"].astype(str),
                                   check_names=False)


def test_markets_labelled_with_older_rules_are_relabelled_once(ws):
    import json

    m = generate(MarketSpec(symbols=2, years=3, seed=9))
    storage.save(ws, m)
    d = ws.market_dir(m.id)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    meta["labels_version"] = 8                                          # 1.4.x rules
    meta["regimes"] = {"bull": {"share": 1.0, "episodes": 1, "mean_len_days": 756.0},
                       "high_vol": {"share": 0.1, "episodes": 2, "mean_len_days": 9.0}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    old = m.regimes["SYM01"].copy()
    old["regime"] = "bull"
    old["high_vol"] = False
    old.to_parquet(d / "regimes_SYM01.parquet", index=False)

    again = storage.load_meta(ws, m.id)
    assert again["labels_version"] == L.VERSION and again["regimes"] == m.meta["regimes"]
    assert json.loads((d / "meta.json").read_text(encoding="utf-8"))["labels_version"] == L.VERSION
    reg = pd.read_parquet(d / "regimes_SYM01.parquet")                  # rewritten on disk
    assert "high_vol" not in reg
    assert (reg["regime"].astype(str) == m.regimes["SYM01"]["regime"].astype(str)).all()
    pd.testing.assert_series_equal(reg["state"].astype(str), m.regimes["SYM01"]["state"].astype(str))


def test_table_reads_both_formats():
    new = {"bull": {"share": 0.5, "episodes": 2, "mean_len_days": 100.0}, "crash": {"share": 0, "episodes": 0,
                                                                                  "mean_len_days": 0}, "days": 252}
    old = {"bull": {"share": 0.5, "visits": 3, "mean_len_bars": 120.0}, "bear": {"share": 0.1, "visits": 0},
           "high_vol": {"share": 0.1, "episodes": 2, "mean_len_days": 9.0}}
    assert L.table(new) == [{"name": "bull", "share": 0.5, "episodes": 2, "length": 100.0, "unit": "days"}]
    assert L.table(old) == [{"name": "bull", "share": 0.5, "episodes": 3, "length": 120.0, "unit": "bars"}]
    assert L.table(None) == []


def test_index_labels_are_the_market_summary():
    m = generate(MarketSpec(symbols=2, years=3, seed=1))
    assert m.meta["regimes"] == m.meta["per_symbol"][INDEX_SYMBOL]["regimes"]
