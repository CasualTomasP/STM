import csv

import pandas as pd
import pytest
from typer.testing import CliRunner

from stm import config as cfgmod
from stm.generator import MarketSpec, generate, storage
from stm.generator.candles import BAR_COLUMNS
from stm.workspace.cli import app
from stm.workspace.store import Store

runner = CliRunner()


@pytest.fixture
def store(tmp_path):
    s = Store.from_config(cfgmod.load(tmp_path))
    s.init()
    return s


@pytest.fixture
def market():
    return generate(MarketSpec(symbols=2, years=1, seed=9))


def test_save_load_roundtrip(store, market):
    path = storage.save(store, market)
    assert (path / "meta.json").is_file()
    assert {p.name for p in path.glob("*.parquet")} == {
        f"{k}_{s}.parquet" for k in ("bars", "regimes", "subbars") for s in market.symbols
    }
    loaded = storage.load(store, market.id)
    assert loaded.spec == market.spec
    for sym in market.symbols:
        pd.testing.assert_frame_equal(loaded.bars[sym], market.bars[sym])
        pd.testing.assert_frame_equal(loaded.regimes[sym], market.regimes[sym])
    assert loaded.meta["per_symbol"]["SYM01"]["realism"]["checks"][0]["name"] == "Return kurtosis"


def test_save_overwrites_cleanly(store, market):
    storage.save(store, market)
    storage.save(store, market)
    assert store.list_markets() == [market.id]


def test_list_and_delete(store, market):
    storage.save(store, market)
    other = generate(MarketSpec(preset="random_walk", symbols=1, years=1, seed=7))
    storage.save(store, other)
    items = storage.list_saved(store)
    assert {i["id"] for i in items} == {market.id, other.id}
    assert any(i["label"] == "random_walk · 7" for i in items)
    storage.delete(store, other.id)
    assert [i["id"] for i in storage.list_saved(store)] == [market.id]


def test_missing_market_and_symbol(store, market):
    with pytest.raises(storage.MarketNotFound):
        storage.load_meta(store, "nope")
    storage.save(store, market)
    with pytest.raises(storage.MarketNotFound):
        storage.load_bars(store, market.id, "SYM99")
    with pytest.raises(storage.MarketNotFound):
        storage.export_csv(store, market.id, ["SYM99"])


def test_export_csv(store, market):
    storage.save(store, market)
    paths = storage.export_csv(store, market.id)
    assert [p.name for p in paths] == [f"{market.id}_{s}.csv" for s in market.symbols]
    assert all(p.parent == store.export_dir("market") for p in paths)
    with paths[1].open(newline="") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == list(BAR_COLUMNS)
    assert len(rows) == 1 + 252
    assert rows[1][0] == "2015-01-02"
    src = market.bars["SYM01"].iloc[0]
    assert float(rows[1][4]) == pytest.approx(src["close"])
    one = storage.export_csv(store, market.id, ["INDEX"])
    assert [p.name for p in one] == [f"{market.id}_INDEX.csv"]


def test_export_intraday_timestamps(store):
    m = generate(MarketSpec(symbols=1, years=0.05, seed=2, timeframe="15Min"))
    storage.save(store, m)
    p = storage.export_csv(store, m.id, ["SYM01"])[0]
    second = p.read_text(encoding="utf-8").splitlines()[2]
    assert second.startswith("2015-01-02 09:45:00,")


# --- CLI --------------------------------------------------------------------------

def test_cli_market_flow(tmp_path):
    home = ["--home", str(tmp_path)]
    r = runner.invoke(app, ["market", "new", "--symbols", "3", "--years", "2", "--seed", "5", *home])
    assert r.exit_code == 0, r.output
    assert "Return kurtosis" in r.output and "saved" in r.output
    mid = MarketSpec(symbols=3, years=2, seed=5).market_id()
    assert (tmp_path / "db" / "markets" / mid / "meta.json").is_file()

    r = runner.invoke(app, ["market", "list", *home])
    assert "realistic · 5" in r.output and mid in r.output

    r = runner.invoke(app, ["market", "show", mid, "-s", "INDEX", *home])
    assert r.exit_code == 0 and "INDEX:" in r.output and "Regime" in r.output

    r = runner.invoke(app, ["market", "export", mid, "--csv", "-s", "SYM02", *home])
    assert r.exit_code == 0
    assert (tmp_path / "exports" / "market" / f"{mid}_SYM02.csv").is_file()


def test_cli_market_errors(tmp_path):
    home = ["--home", str(tmp_path)]
    assert runner.invoke(app, ["market", "new", "--preset", "nope", *home]).exit_code == 2
    assert runner.invoke(app, ["market", "show", "missing", *home]).exit_code == 2
    assert runner.invoke(app, ["market", "show", "../x", *home]).exit_code == 2
    assert runner.invoke(app, ["market", "export", "missing", *home]).exit_code == 2
    r = runner.invoke(app, ["market", "presets"])
    assert "regime_mix" in r.output and "realistic" in r.output and "melt_up" in r.output


def test_cli_survives_legacy_console_encoding(tmp_path):
    """Regression: stm.exe crashed printing '≈' when stdout was cp1252 (redirected on Windows)."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    cmd = [sys.executable, "-m", "stm", "market", "new", "--symbols", "1", "--years", "1",
           "--home", str(tmp_path)]
    res = subprocess.run(cmd, capture_output=True, env=env, timeout=120)
    assert res.returncode == 0, res.stderr.decode("cp1252", "replace")
    assert b"Return autocorr." in res.stdout and b"saved" in res.stdout
