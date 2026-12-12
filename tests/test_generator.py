import numpy as np
import pandas as pd
import pytest

from stm.generator import INDEX_SYMBOL, MarketSpec, generate, regimes, scenarios, stylized
from stm.generator.candles import BAR_COLUMNS, session_layout, timestamps, trading_days
from stm.generator.processes import brownian_bridge, innovations


@pytest.fixture(scope="module")
def mix():
    return generate(MarketSpec(preset="regime_mix", symbols=5, years=10, seed=42))


# --- OHLC consistency ---------------------------------------------------------

def _check_bars(df: pd.DataFrame):
    assert list(df.columns) == [*BAR_COLUMNS, "liquidity"]
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    assert (h >= np.maximum(o, c) - 1e-9).all()
    assert (l <= np.minimum(o, c) + 1e-9).all()
    assert (l > 0).all()
    assert ((df["vwap"] >= l - 1e-9) & (df["vwap"] <= h + 1e-9)).all()
    liq = df["liquidity"].to_numpy()
    assert ((liq >= 0) & (liq <= 1)).all()
    halted = liq == 0
    # halted bars: flat at the last traded close, no volume; every other bar trades
    assert (df["volume"][halted] == 0).all() and (df["trade_count"][halted] == 0).all()
    assert np.allclose(o[halted], c[halted]) and np.allclose(h[halted], l[halted])
    assert (df["volume"][~halted] > 0).all() and (df["trade_count"][~halted] > 0).all()
    assert (df["trade_count"] <= df["volume"]).all()
    for col in ("open", "high", "low", "close"):
        cents = df[col].to_numpy() * 100
        assert np.allclose(cents, np.round(cents), atol=1e-6), f"{col} not on 0.01 ticks"
    assert df["timestamp"].is_monotonic_increasing and df["timestamp"].is_unique


@pytest.mark.parametrize("preset", [p for p, sc in scenarios.PRESETS.items() if sc.process.session != "fx"])   # fx_majors is intraday only: test_asset_modes.py
def test_ohlc_consistent_every_preset(preset):
    m = generate(MarketSpec(preset=preset, symbols=3, years=4, seed=7))
    assert m.symbols == [INDEX_SYMBOL, "SYM01", "SYM02", "SYM03"]
    for sym in m.symbols:
        _check_bars(m.bars[sym])
        assert len(m.bars[sym]) == 4 * 252


@pytest.mark.parametrize("tf,bpd", [("1Hour", 7), ("15Min", 26), ("5Min", 78), ("1Min", 390)])
def test_intraday_bars(tf, bpd):
    m = generate(MarketSpec(symbols=1, years=0.1, seed=3, timeframe=tf))
    df = m.bars["SYM01"]
    _check_bars(df)
    assert len(df) == round(0.1 * 252) * bpd
    first_day = df[df["timestamp"].dt.date == df["timestamp"].dt.date.iloc[0]]
    assert len(first_day) == bpd
    assert first_day["timestamp"].iloc[0].strftime("%H:%M") == "09:30"
    assert (df["timestamp"].dt.day_of_week < 5).all()
    # no overnight gap inside a session: open of bar k == close of bar k-1
    same_day = df["timestamp"].dt.date.eq(df["timestamp"].dt.date.shift())
    assert np.allclose(df["open"][same_day], df["close"].shift()[same_day])


def test_calendar_skips_weekends():
    days = trading_days("2015-01-03", 10)  # Saturday -> rolls to Monday
    assert days[0] == pd.Timestamp("2015-01-05")
    assert (days.day_of_week < 5).all()
    ts = timestamps(days, session_layout("1Hour"))
    assert ts[6].strftime("%H:%M") == "15:30" and ts[7] == pd.Timestamp("2015-01-06 09:30")


# --- reproducibility ------------------------------------------------------------

def test_same_seed_same_market(mix):
    again = generate(MarketSpec(preset="regime_mix", symbols=5, years=10, seed=42))
    assert again.id == mix.id
    for sym in mix.symbols:
        pd.testing.assert_frame_equal(again.bars[sym], mix.bars[sym])
        pd.testing.assert_frame_equal(again.regimes[sym], mix.regimes[sym])


def test_other_seed_differs(mix):
    other = generate(MarketSpec(preset="regime_mix", symbols=5, years=10, seed=43))
    assert other.id != mix.id
    assert not other.bars["SYM01"]["close"].equals(mix.bars["SYM01"]["close"])


def test_adding_symbols_keeps_existing(mix):
    bigger = generate(MarketSpec(preset="regime_mix", symbols=8, years=10, seed=42))
    pd.testing.assert_frame_equal(bigger.bars["SYM03"], mix.bars["SYM03"])
    pd.testing.assert_frame_equal(bigger.bars[INDEX_SYMBOL], mix.bars[INDEX_SYMBOL])


def test_symbols_mostly_follow_market_regime(mix):
    """The hidden generator chain (state): symbols follow the market's but sometimes deviate."""
    ref = mix.regimes[INDEX_SYMBOL]["state"]
    shares = [float((mix.regimes[s]["state"] == ref).mean()) for s in mix.symbols[1:]]
    assert all(0.6 < s <= 1.0 for s in shares)
    assert min(shares) < 1.0           # at least one symbol has its own spell


def test_realistic_seeds_differ_in_character():
    """Default preset: every seed draws its own market personality."""
    vols = []
    for seed in (1, 2, 3, 4):
        m = generate(MarketSpec(symbols=1, years=5, seed=seed))
        r = np.diff(np.log(m.bars[INDEX_SYMBOL]["close"].to_numpy()))
        vols.append(r.std() * np.sqrt(252))
    assert MarketSpec().preset == "realistic"
    assert max(vols) / min(vols) > 1.15


# --- regime chain -----------------------------------------------------------------

def test_regime_durations_match_configured_means():
    scen = scenarios.get("regime_mix")
    chain = regimes.simulate_chain(400_000, scen.regimes, scen.transitions,
                                   np.random.default_rng(0))
    summ = regimes.summarize(chain, drop_edges=True)
    for name, spec in scen.regimes.items():
        assert summ[name]["mean_len"] == pytest.approx(spec.mean_len, rel=0.08), name
    for idx, length in regimes.run_lengths(chain)[:-1]:
        assert length >= scen.regimes[regimes.REGIMES[idx]].min_len


def test_regime_lengths_scale_with_bars_per_day():
    scen = scenarios.get("regime_mix")
    chain = regimes.simulate_chain(300_000, scen.regimes, scen.transitions,
                                   np.random.default_rng(1), bars_per_day=7)
    summ = regimes.summarize(chain, drop_edges=True)
    assert summ["bull"]["mean_len"] == pytest.approx(120 * 7, rel=0.1)


def test_transitions_follow_matrix():
    scen = scenarios.get("regime_mix")
    chain = regimes.simulate_chain(500_000, scen.regimes, scen.transitions,
                                   np.random.default_rng(2))
    runs = [r for r, _ in regimes.run_lengths(chain)]
    bull = regimes.REGIME_INDEX["bull"]
    nxt = [runs[i + 1] for i in range(len(runs) - 1) if runs[i] == bull]
    share_range = np.mean([n == regimes.REGIME_INDEX["range"] for n in nxt])
    assert share_range == pytest.approx(0.55, abs=0.05)
    assert bull not in nxt


def test_single_regime_is_absorbing():
    m = generate(MarketSpec(preset="random_walk", symbols=1, years=2, seed=1))
    assert set(m.regimes["SYM01"]["state"].astype(str)) == {"range"}
    assert "crash" not in set(m.regimes["SYM01"]["regime"].astype(str))   # a random walk has no crashes


@pytest.mark.parametrize("bad", [
    {"bull": {"bull": 1.0}},
    {"bull": {"moon": 1.0}},
    {"bull": {"bear": -1.0}},
])
def test_invalid_transitions(bad):
    specs = {"bull": regimes.RegimeSpec(0.1, 0.1, 10, 1), "bear": regimes.RegimeSpec(-0.1, 0.2, 10, 1)}
    with pytest.raises(ValueError):
        regimes.validate_transitions(specs, bad)


def test_regime_drift_shows_in_prices(mix):
    df = mix.bars[INDEX_SYMBOL]
    r = np.diff(np.log(df["close"].to_numpy()))
    lab = mix.regimes[INDEX_SYMBOL]["state"].astype(str).to_numpy()[1:]      # hidden generator chain
    assert r[lab == "bull"].mean() > 0 > r[lab == "bear"].mean()
    assert r[lab == "crash"].mean() < r[lab == "bear"].mean()
    assert r[lab == "crash"].std() > r[lab == "range"].std()
    true = mix.regimes[INDEX_SYMBOL]["regime"].astype(str).to_numpy()[1:]   # labelled from the price
    assert r[true == "bull"].mean() > 0 > r[true == "bear"].mean()
    if (true == "crash").any():
        assert r[true == "crash"].mean() < 0


# --- stylized facts -----------------------------------------------------------------

def test_null_market_has_no_drift():
    # symbols of one market share a factor, so use independent seeds for independent samples
    arith, logs = [], []
    for seed in range(120):
        c = generate(MarketSpec(preset="random_walk", symbols=1, years=5, seed=seed)).bars["SYM01"]["close"]
        arith.append(c.iloc[-1] / c.iloc[0] - 1)
        logs.append(np.log(c.iloc[-1] / c.iloc[0]))
    arith, logs = np.array(arith), np.array(logs)
    # martingale prices: mean simple return ~ 0 (within 3 standard errors)
    assert abs(arith.mean()) < 3 * arith.std(ddof=1) / np.sqrt(len(arith))
    assert logs.mean() < 0  # log drift is -sigma^2/2


def test_realism_checks_regime_mix(mix):
    for sym in mix.symbols:
        checks = {c["key"]: c for c in mix.meta["per_symbol"][sym]["realism"]["checks"]}
        assert checks["kurtosis"]["value"] > 3
        assert abs(checks["autocorr"]["value"]) < 0.08
        assert checks["abs_autocorr"]["value"] > 0
        assert 0.4 <= checks["hurst"]["value"] <= 0.6
        assert 0.08 <= checks["annual_vol"]["value"] <= 0.4


def test_hurst_estimator():
    rng = np.random.default_rng(5)
    assert stylized.hurst(rng.standard_normal(20_000)) == pytest.approx(0.5, abs=0.04)
    # persistent (positively autocorrelated) returns -> H > 0.5
    e = rng.standard_normal(20_000)
    ar = np.empty_like(e)
    ar[0] = e[0]
    for i in range(1, len(e)):
        ar[i] = 0.5 * ar[i - 1] + e[i]
    assert stylized.hurst(ar) > 0.6
    assert stylized.hurst(np.diff(e)) < 0.4  # anti-persistent


def test_stylized_basics():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(200_000)
    assert stylized.kurtosis(x) == pytest.approx(3.0, abs=0.1)
    assert stylized.skew(x) == pytest.approx(0.0, abs=0.05)
    assert stylized.max_drawdown(np.array([100, 120, 90, 130])) == pytest.approx(-0.25)
    assert stylized.realism_checks(np.array([1.0, 1.0, 1.0] * 100), 252)["checks"][0]["status"] == "Fail"


def test_innovations_unit_variance():
    rng = np.random.default_rng(7)
    assert innovations(rng, 400_000, 5).std() == pytest.approx(1.0, abs=0.02)
    assert innovations(rng, 400_000, None).std() == pytest.approx(1.0, abs=0.01)
    with pytest.raises(ValueError):
        innovations(rng, 10, 2)


def test_brownian_bridge_hits_end():
    rng = np.random.default_rng(8)
    end = np.array([0.01, -0.02, 0.0])
    b = brownian_bridge(rng, end, np.array([0.01, 0.01, 0.01]), 16)
    assert b.shape == (3, 16) and np.array_equal(b[:, -1], end)


# --- spec validation --------------------------------------------------------------

@pytest.mark.parametrize("kw", [
    {"preset": "nope"}, {"preset": "../evil"}, {"symbols": 0}, {"symbols": 500},
    {"years": 0}, {"years": 80}, {"seed": -1}, {"timeframe": "2Day"},
    {"start": "not-a-date"}, {"timeframe": "1Min", "years": 30},
])
def test_spec_validation(kw):
    with pytest.raises(ValueError):
        MarketSpec(**kw).validate()


def test_market_id_is_stable_and_safe():
    a = MarketSpec(years=2.5).market_id()
    assert a == MarketSpec(years=2.5).market_id()
    assert a.startswith("realistic-42-10s-2p5y-1Day-")
    assert MarketSpec(years=2).market_id() == MarketSpec(years=2.0).market_id()
    assert a != MarketSpec(years=2.5, start="2016-01-04").market_id()


def test_intraday_only_for_a_year_or_less():
    MarketSpec(years=1, timeframe="1Min", symbols=1).validate()
    with pytest.raises(ValueError, match="1 year or less"):
        MarketSpec(years=2, timeframe="1Hour", symbols=1).validate()


def test_volume_matches_real_market_shape():
    # calibrated to Alpaca SIP large caps: open and close spikes, quiet midday, mean volume kept at base_volume
    from stm.generator.candles import VOLUME_CURVE
    assert abs(VOLUME_CURVE.mean() - 1.0) < 1e-12 and VOLUME_CURVE[-1] > VOLUME_CURVE[0] > 5 * VOLUME_CURVE[195]
    m = generate(MarketSpec(symbols=2, years=0.5, seed=5, timeframe="5Min"))
    b = m.bars["SYM01"]
    slot = (pd.DatetimeIndex(b["timestamp"]).hour * 60 + pd.DatetimeIndex(b["timestamp"]).minute - 570) // 5
    shape = b.groupby(slot)["volume"].median()
    assert shape.iloc[-1] > 4 * shape.iloc[30] and shape.iloc[0] > 3 * shape.iloc[30]
    d = generate(MarketSpec(symbols=3, years=5, seed=5))
    for sym in ("SYM01", "SYM02", "SYM03"):
        v = d.bars[sym]["volume"].where(d.bars[sym]["liquidity"] >= 1)
        base = d.meta["per_symbol"][sym]["params"]["base_volume"]
        assert 0.7 < v.mean() / base < 1.5
        assert 0.4 < np.log(v).autocorr(1) < 0.9          # real daily log-volume ac1 ~0.67
