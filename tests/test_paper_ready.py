"""QA for item C (STM side): buy_and_hold in a rolling live window, intraday-only export warning, runtime 3."""
import json
import logging
import zipfile

import pytest

from stm.engine.risk.profile import builtin
from stm.engine.runner import RunConfig, run_backtest
from stm.generator import MarketSpec, generate
from stm.strategies import examples, registry
from stm.strategies.library.baselines import BuyAndHold
from stm.strategies.signals import Long
from stm.workspace import export as ex

from test_perun_export import _daily_bars, _run_runner, unzip


@pytest.fixture
def home(ws):
    examples.install(ws)
    return ws


class OldBuyAndHold(BuyAndHold):
    """The version before the fix: buys only on bar_index 0."""
    id = "old_buy_and_hold"

    def on_bar(self, ctx):
        if ctx.bar_index == 0:
            return [Long(size_pct=self.weight_pct or 100.0 / max(1, getattr(ctx, "n_symbols", 1)), tag="buy_and_hold")]
        return []


def test_buy_and_hold_backtest_is_unchanged_by_the_fix(home):
    mkt = generate(MarketSpec(symbols=3, years=0.6, seed=4), home)
    new = run_backtest(mkt, registry.create("buy_and_hold", store=home), builtin("Normal"), RunConfig(capital=10_000.0))
    old = run_backtest(mkt, OldBuyAndHold(), builtin("Normal"), RunConfig(capital=10_000.0))
    assert len(new.trades) == len(old.trades) >= 1 or len(new.equity) == len(old.equity)
    assert [(t.symbol, t.entry_time, t.qty) for t in new.trades.itertuples()] == [(t.symbol, t.entry_time, t.qty) for t in old.trades.itertuples()]


def test_buy_and_hold_buys_on_the_first_bar_a_fresh_runner_sees_even_when_it_is_not_bar_zero(home, tmp_path):
    path = ex.export(home, "buy_and_hold", ex.ExportOptions(reference=False))
    pkg = unzip(path, tmp_path / "bh")
    df = _daily_bars(260)
    got = _run_runner(pkg, df, tmp_path, [200, 205, 210])  # windows that never contain bar_index 0 of a backtest
    kinds = {c: [s["type"] for s in v] for c, v in got["signals"].items()}
    assert kinds == {"200": ["Long"], "205": ["Long"], "210": ["Long"]}, kinds  # a fresh runner per cut: its first bar


def test_exporting_an_intraday_only_strategy_at_1day_warns_in_the_manifest_and_the_log(home, caplog):
    with caplog.at_level(logging.WARNING):
        path = ex.export(home, "opening_range_breakout", ex.ExportOptions(reference=False, timeframe="1Day"))
    with zipfile.ZipFile(path) as z:
        m = json.loads(z.read(next(n for n in z.namelist() if n.endswith("/manifest.json") and n.count("/") == 1)))
    assert m["warnings"] and "intraday" in m["warnings"][0] and "1Day" in m["warnings"][0]
    assert "opening_range_breakout" in caplog.text
    path5 = ex.export(home, "opening_range_breakout", ex.ExportOptions(reference=False, timeframe="5Min"))
    with zipfile.ZipFile(path5) as z:
        m5 = json.loads(z.read(next(n for n in z.namelist() if n.endswith("/manifest.json") and n.count("/") == 1)))
    assert not m5.get("warnings")


def test_exports_carry_runtime_version_4_with_the_universe_in_the_runtime(home, tmp_path):
    path = ex.export(home, "xs_momentum", ex.ExportOptions(reference=False))
    pkg = unzip(path, tmp_path / "xs")
    assert json.loads((pkg / "manifest.json").read_text())["runtime_version"] == 4
    assert "Universe" in (pkg / "stm_runtime" / "run.py").read_text()
    assert "ctx.time" in (pkg / "stm_runtime" / "library_common.py").read_text() or "ctx.time" in "".join(
        p.read_text() for p in pkg.rglob("*.py") if "rank_once" in p.read_text())
