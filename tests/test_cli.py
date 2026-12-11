import tomllib

from typer.testing import CliRunner

from stm import __version__
from stm.workspace.cli import app

runner = CliRunner()


def run(*args):
    result = runner.invoke(app, list(args))
    return result


def test_version():
    r = run("version")
    assert r.exit_code == 0 and __version__ in r.output


def test_init_and_paths(tmp_path):
    r = run("init", "--home", str(tmp_path))
    assert r.exit_code == 0, r.output
    assert (tmp_path / "stm.toml").is_file()
    assert (tmp_path / "db" / "markets").is_dir()
    assert (tmp_path / "exports" / "runs").is_dir()
    r2 = run("init", "--home", str(tmp_path))
    assert "kept" in r2.output and "created" not in r2.output
    p = run("paths", "--home", str(tmp_path))
    assert p.exit_code == 0 and "missing" not in p.output
    assert str(tmp_path / "exports" / "market") in p.output


def test_config_show_json(tmp_path):
    r = run("config", "show", "--json", "--home", str(tmp_path))
    assert r.exit_code == 0 and '"starting_capital": 10000.0' in r.output


def test_config_error_exit_code(tmp_path):
    (tmp_path / "stm.toml").write_text("[api]\nport = 0\n", encoding="utf-8")
    r = run("paths", "--home", str(tmp_path))
    assert r.exit_code == 2


def test_mcp_tools_selection(tmp_path):
    run("init", "--home", str(tmp_path))
    r = run("mcp", "tools", "--home", str(tmp_path))
    assert "9 of 9 on" in r.output

    r = run("mcp", "tools", "--read-only", "--home", str(tmp_path))
    assert r.exit_code == 0 and "6 of 9 on" in r.output and "next connection" in r.output
    enabled = tomllib.loads((tmp_path / "stm.toml").read_text(encoding="utf-8"))["mcp"]["enabled_tools"]
    assert "edit_strategy" not in enabled

    r = run("mcp", "tools", "-e", "run_backtest", "-d", "get_results", "--home", str(tmp_path))
    assert "[on ] run_backtest" in r.output and "[off] get_results" in r.output

    r = run("mcp", "tools", "-d", "get_results", "--home", str(tmp_path))
    assert "No change." in r.output

    log = (tmp_path / "db" / "mcp_activity.log").read_text(encoding="utf-8")
    assert "Tools changed: edit_strategy off, run_backtest off, set_risk_profile off" in log
    assert "Tools changed: run_backtest on, get_results off" in log

    r = run("mcp", "tools", "-e", "nope", "--home", str(tmp_path))
    assert r.exit_code == 2
    r = run("mcp", "tools", "--all", "--read-only", "--home", str(tmp_path))
    assert r.exit_code == 2


def test_no_arguments_opens_the_app(monkeypatch, tmp_path):
    """Double-clicking stm.exe (no arguments) starts the UI instead of printing help."""
    import sys

    import stm.api.server as server
    from stm.workspace import cli

    calls = []
    monkeypatch.setattr(server, "serve", lambda home, port, **kw: calls.append(kw))
    monkeypatch.setenv("STM_HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["stm"])
    cli.main()
    assert calls == [{"window": True, "browser": False, "echo": calls[0]["echo"]}]


def test_data_status_lists_tick_days(tmp_path):
    import pandas as pd
    from stm.marketdata import store as mdstore
    assert run("init", "--home", str(tmp_path)).exit_code == 0
    root = tmp_path / "market_data"
    r0 = run("data", "status", "--home", str(tmp_path))
    assert r0.exit_code == 0 and "Tick data" not in r0.output
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2026-11-18 14:30:00"]), "price": [1.0], "size": [1.0]})
    for d in ("2026-11-18", "2026-11-19"):
        mdstore.write_trades(root, "alpaca", "SPY", d, df)
    r = run("data", "status", "--home", str(tmp_path))
    assert r.exit_code == 0, r.output
    line = [x for x in r.output.splitlines() if x.startswith("SPY") and "2026-11-18 .. 2026-11-19" in x]
    assert line and line[0].split()[1] == "2", r.output
