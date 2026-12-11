"""Parameters, expression safety, YAML DSL, user strategies, validation and the lookahead probe."""

import json

import pytest
from typer.testing import CliRunner

from stm.strategies import dsl, registry, userstore, validate
from stm.strategies.expr import ExprError, eval_scalar, parse
from stm.strategies.params import Bool, Choice, Float, Int, ParamError, check_constraints, resolve, resolve_checked
from stm.workspace.cli import app

LIBRARY = [s["id"] for s in registry.available() if s["source"] == "library"]

CHEATER = '''from stm import Strategy, Int, Long, Close


class Cheater(Strategy):
    id = "cheater"; version = "0.1"
    params = [Int("n", 1, min=1, max=5)]

    def on_bar(self, ctx):
        a = ctx.close._a
        future = a[min(ctx.t + self.n, len(a) - 1)]
        if future > ctx.close[0] and ctx.position.is_flat:
            return [Long(stop=ctx.close[0] * 0.9)]
        if future < ctx.close[0] and ctx.position.is_long:
            return [Close()]
        return []
'''


# --- params ---------------------------------------------------------------------------

def test_param_coercion_and_ranges():
    assert Int("n", 5, min=1, max=10).coerce("7") == 7
    assert Int("n", 5).coerce(7.0) == 7
    for bad in (7.5, "x", True, 11, 0):
        with pytest.raises(ParamError):
            Int("n", 5, min=1, max=10).coerce(bad)
    assert Float("f", 1.0, min=0.5).coerce("2.5") == 2.5
    with pytest.raises(ParamError):
        Float("f", 1.0).coerce(float("nan"))
    assert Bool("b", False).coerce("yes") is True and Bool("b", True).coerce(0) is False
    with pytest.raises(ParamError):
        Bool("b", False).coerce("maybe")
    assert Choice("c", "a", options=("a", "b")).coerce("b") == "b"
    with pytest.raises(ParamError):
        Choice("c", "a", options=("a", "b")).coerce("z")


def test_resolve_and_constraints():
    specs = [Int("fast", 20, min=2, max=100), Int("slow", 50, min=2, max=300)]
    assert resolve(specs, {"fast": 10}) == {"fast": 10, "slow": 50}
    with pytest.raises(ParamError, match="unknown parameter"):
        resolve(specs, {"fsat": 10})
    assert check_constraints(["fast < slow"], {"fast": 60, "slow": 50}) == ["fast < slow"]
    with pytest.raises(ParamError, match="constraint violated"):
        resolve_checked(specs, {"fast": 60}, ["fast < slow"])


def test_library_strategy_rejects_bad_params():
    with pytest.raises(ParamError):
        registry.create("ma_cross", {"no_such_param": 1})


# --- expressions ---------------------------------------------------------------------------

@pytest.mark.parametrize("src", [
    "__import__('os')", "close.__class__", "open('x')", "'text'", "close[-1]", "close[n]",
    "lambda: 1", "[1, 2]", "a if b else c" * 200, "x.y()",
])
def test_unsafe_expressions_rejected(src):
    with pytest.raises(ExprError):
        parse(src)


def test_scalar_eval():
    assert eval_scalar("fast < slow and atr_mult >= 1", {"fast": 5, "slow": 9, "atr_mult": 1.5}) is True
    assert eval_scalar("a + b * 2", {"a": 1, "b": 3}) == 7
    with pytest.raises(ExprError):
        eval_scalar("unknown_name > 1", {})


# --- YAML DSL ----------------------------------------------------------------------------

def test_dsl_template_loads_and_backtests():
    from stm.engine.runner import run_backtest
    from stm.generator import MarketSpec, generate

    cls = dsl.load(dsl.dump_template("my_rules"))
    assert cls.id == "my_rules"
    r = run_backtest(generate(MarketSpec(symbols=2, years=3, seed=4)), cls())
    assert r.equity["equity"].iloc[-1] > 0


def test_dsl_reports_every_problem():
    bad = {"id": "x", "params": {"n": {"type": "int", "default": 5, "min": 10}},
           "entry_long": "close > __import__", "bogus_key": 1}
    with pytest.raises(dsl.DslError) as e:
        dsl.load(bad)
    msg = str(e.value)
    assert "bogus_key" in msg and "entry_long" in msg


# --- user strategies --------------------------------------------------------------------

def test_user_strategy_versions_history_restore(ws):
    userstore.create(ws, "my_bot")
    v0 = userstore.read_meta(ws, "my_bot")["version"]
    src = userstore.read_file(ws, "my_bot", "strategy.py")
    v1 = userstore.save_file(ws, "my_bot", "strategy.py", src + "\n# tweak\n", message="tweak")
    assert v1 != v0 and v1 in userstore.history(ws, "my_bot")
    userstore.restore(ws, "my_bot", v0)
    assert "# tweak" not in userstore.read_file(ws, "my_bot", "strategy.py")
    with pytest.raises(Exception):
        userstore.create(ws, "../escape")


def test_presets_save_load_delete(ws):
    userstore.create(ws, "my_bot")
    cls = userstore.load_class(ws, "my_bot")
    name = cls.params[0].name
    good = cls.params[0].default
    userstore.save_preset(ws, "my_bot", "v1", {name: good}, cls)
    assert "v1" in userstore.list_presets(ws, "my_bot")
    s = registry.create("my_bot@v1", store=ws)
    assert s.param_values[name] == good
    with pytest.raises(ParamError):
        userstore.save_preset(ws, "my_bot", "bad", {"nope": 1}, cls)
    userstore.delete_preset(ws, "my_bot", "v1")
    assert "v1" not in userstore.list_presets(ws, "my_bot")


def test_validate_user_strategy(ws):
    userstore.create(ws, "my_bot")
    rep = validate.validate("my_bot", ws)
    assert rep.ok and rep.warmup is not None


# --- lookahead probe -----------------------------------------------------------------------

@pytest.mark.parametrize("sid", LIBRARY)
def test_lookahead_probe_every_library_strategy(sid):
    rep = validate.lookahead_probe(sid)
    assert rep.ok, rep.lines


def test_probe_catches_a_cheater(ws):
    userstore.create(ws, "cheater", content=CHEATER)
    rep = validate.lookahead_probe("cheater", ws)
    assert not rep.ok and "Lookahead probe failed" in rep.lines[-1][1]


def test_library_has_41_strategies_in_families():
    assert len(LIBRARY) == 41
    fams = {s["family"] for s in registry.available() if s["source"] == "library"}
    assert {"trend", "mean_reversion"} <= fams or len(fams) >= 4


# --- CLI records exact values ------------------------------------------------------------

def test_run_records_exact_params(tmp_path):
    runner = CliRunner()
    home = ["--home", str(tmp_path)]
    r = runner.invoke(app, ["market", "new", "--symbols", "2", "--years", "2", "--seed", "3", *home])
    assert r.exit_code == 0, r.output
    mid = next((tmp_path / "db" / "markets").iterdir()).name
    r = runner.invoke(app, ["run", "ma_cross", "-m", mid, "-p", "fast=15", "--risk", "0.5", "--no-baseline", *home])
    assert r.exit_code == 0, r.output
    run_dir = next((tmp_path / "db" / "runs").iterdir())
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["params"]["fast"] == 15
    assert cfg["risk_profile"]["rules"]["risk_per_trade"]["pct"] == 0.5
    r = runner.invoke(app, ["run", "ma_cross", "-m", mid, "-p", "fast=0", *home])
    assert r.exit_code != 0
