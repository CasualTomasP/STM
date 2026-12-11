import tomllib

import pytest

from stm import config as cfgmod
from stm.mcp.tools import TOOL_NAMES


def test_defaults_without_file(tmp_path):
    cfg = cfgmod.load(tmp_path)
    assert cfg.starting_capital == 10000.0
    assert cfg.currency == "USD"
    assert cfg.api_port == 8765
    assert cfg.db_dir == tmp_path / "db"
    assert cfg.exports_dir == tmp_path / "exports"
    assert cfg.enabled_tools == list(TOOL_NAMES)


def test_user_file_overrides_and_merges(tmp_path):
    (tmp_path / "stm.toml").write_text(
        '[account]\nstarting_capital = 25000\n[paths]\ndb = "data"\n', encoding="utf-8"
    )
    cfg = cfgmod.load(tmp_path)
    assert cfg.starting_capital == 25000
    assert cfg.currency == "USD"  # merged from defaults
    assert cfg.db_dir == tmp_path / "data"


def test_absolute_path_kept(tmp_path):
    other = tmp_path / "elsewhere"
    (tmp_path / "stm.toml").write_text(f"[paths]\nexports = '{other.as_posix()}'\n", encoding="utf-8")
    assert cfgmod.load(tmp_path).exports_dir == other


@pytest.mark.parametrize(
    "text",
    [
        "[account]\nstarting_capital = -1\n",
        "[api]\nport = 70000\n",
        '[mcp]\nenabled_tools = ["read_strategy", "drop_database"]\n',
        '[paths]\ndb = ""\n',
        "not = [valid toml",
    ],
)
def test_invalid_config_rejected(tmp_path, text):
    (tmp_path / "stm.toml").write_text(text, encoding="utf-8")
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.load(tmp_path)


def test_find_app_root(tmp_path, monkeypatch):
    (tmp_path / "stm.toml").write_text("", encoding="utf-8")
    sub = tmp_path / "a" / "b"
    sub.mkdir(parents=True)
    assert cfgmod.find_app_root(sub) == tmp_path.resolve()
    monkeypatch.setenv("STM_HOME", str(sub))
    assert cfgmod.find_app_root(tmp_path) == sub.resolve()


def test_set_enabled_tools_keeps_comments(tmp_path):
    cfgmod.write_default(tmp_path)
    cfg = cfgmod.load(tmp_path)
    cfg.set_enabled_tools(["get_results", "read_strategy"])
    text = (tmp_path / "stm.toml").read_text(encoding="utf-8")
    assert "# Tools exposed to Claude" in text
    assert tomllib.loads(text)["mcp"]["enabled_tools"] == ["read_strategy", "get_results"]
    assert cfgmod.load(tmp_path).enabled_tools == ["read_strategy", "get_results"]


def test_set_enabled_tools_without_array_falls_back_to_save(tmp_path):
    (tmp_path / "stm.toml").write_text("[account]\ncurrency = 'EUR'\n", encoding="utf-8")
    cfg = cfgmod.load(tmp_path)
    cfg.set_enabled_tools([])
    reloaded = cfgmod.load(tmp_path)
    assert reloaded.enabled_tools == []
    assert reloaded.currency == "EUR"


def test_write_default_does_not_overwrite(tmp_path):
    (tmp_path / "stm.toml").write_text("[account]\ncurrency = 'EUR'\n", encoding="utf-8")
    cfgmod.write_default(tmp_path)
    assert "EUR" in (tmp_path / "stm.toml").read_text(encoding="utf-8")
