"""Configuration: locate the app folder, load stm.toml, resolve paths.

App folder resolution (first match wins):
1. environment variable STM_HOME;
2. the folder of the executable when running as a frozen (PyInstaller) build;
3. the nearest folder at or above the current directory that holds stm.toml;
4. the current directory.
"""

from __future__ import annotations

import copy
import os
import re
import sys
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import tomli_w

from stm.mcp import tools as mcp_tools
from stm.workspace.fileio import read_text, write_atomic

CONFIG_NAME = "stm.toml"


class ConfigError(ValueError):
    pass


def default_config_text() -> str:
    return resources.files("stm").joinpath("defaults", CONFIG_NAME).read_text(encoding="utf-8")


def default_config() -> dict[str, Any]:
    return tomllib.loads(default_config_text())


GUI_EXE = "StrategyTestMockUp.exe"     # windowed app (tray icon, no console)
CLI_EXE = "stm.exe"                    # console: CLI + MCP stdio server


def cli_executable() -> str:
    """The console executable for subprocesses and the MCP config. The windowed app has no
    stdin / stdout, so from StrategyTestMockUp.exe this points to the stm.exe next to it."""
    exe = Path(sys.executable)
    if getattr(sys, "frozen", False) and exe.name.lower() != CLI_EXE:
        sibling = exe.with_name(CLI_EXE)
        if sibling.is_file():
            return str(sibling)
    return str(exe)


def find_app_root(start: Path | None = None) -> Path:
    env = os.environ.get("STM_HOME")
    if env:
        return Path(env).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / CONFIG_NAME).is_file():
            return folder
    return here


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _validate(data: dict[str, Any]) -> None:
    acct = data["account"]
    try:
        capital = float(acct["starting_capital"])
    except (TypeError, ValueError) as exc:
        raise ConfigError("account.starting_capital must be a number") from exc
    if capital <= 0:
        raise ConfigError("account.starting_capital must be > 0")
    if not isinstance(acct["currency"], str) or not acct["currency"].strip():
        raise ConfigError("account.currency must be a non-empty string")

    port = data["api"]["port"]
    if not isinstance(port, int) or isinstance(port, bool) or not 1 <= port <= 65535:
        raise ConfigError("api.port must be an integer between 1 and 65535")

    for key in ("db", "exports", "market_data"):
        value = data["paths"][key]
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"paths.{key} must be a non-empty string")

    enabled = data["mcp"]["enabled_tools"]
    if not isinstance(enabled, list) or not all(isinstance(t, str) for t in enabled):
        raise ConfigError("mcp.enabled_tools must be a list of tool names")
    try:
        mcp_tools.validate(enabled)
    except mcp_tools.UnknownToolError as exc:
        raise ConfigError(f"mcp.enabled_tools: {exc}") from exc


@dataclass
class Config:
    root: Path
    data: dict[str, Any] = field(default_factory=default_config)

    @property
    def path(self) -> Path:
        return self.root / CONFIG_NAME

    def _resolve(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.root / p)

    @property
    def db_dir(self) -> Path:
        return self._resolve(self.data["paths"]["db"])

    @property
    def exports_dir(self) -> Path:
        return self._resolve(self.data["paths"]["exports"])

    @property
    def market_data_dir(self) -> Path:
        return self._resolve(self.data["paths"]["market_data"])

    @property
    def starting_capital(self) -> float:
        return float(self.data["account"]["starting_capital"])

    @property
    def currency(self) -> str:
        return self.data["account"]["currency"]

    @property
    def api_host(self) -> str:
        return self.data["api"]["host"]

    @property
    def api_port(self) -> int:
        return self.data["api"]["port"]

    @property
    def enabled_tools(self) -> list[str]:
        return mcp_tools.validate(self.data["mcp"]["enabled_tools"])

    def set_enabled_tools(self, names: list[str]) -> None:
        """Update [mcp] enabled_tools and write it to stm.toml, keeping other content."""
        names = mcp_tools.validate(names)
        self.data["mcp"]["enabled_tools"] = names
        if self.path.is_file():
            text = read_text(self.path)
            new_text = _replace_enabled_tools(text, names)
            if new_text is not None:
                write_atomic(self.path, new_text)
                return
        self.save()

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        write_atomic(self.path, "# StrategyTestMockUp configuration\n" + tomli_w.dumps(self.data))


_ENABLED_RE = re.compile(r"(?ms)^(\s*enabled_tools\s*=\s*)\[.*?\]")
_MCP_SECTION_RE = re.compile(r"(?m)^\[mcp\]\s*$")


def _format_tool_list(names: list[str]) -> str:
    if not names:
        return "[]"
    return "[\n" + "".join(f'    "{n}",\n' for n in names) + "]"


def _replace_enabled_tools(text: str, names: list[str]) -> str | None:
    """Replace the enabled_tools array inside [mcp]; None if the layout is unexpected."""
    section = _MCP_SECTION_RE.search(text)
    if not section:
        return None
    nxt = re.search(r"(?m)^\[", text[section.end():])
    end = section.end() + nxt.start() if nxt else len(text)
    body = text[section.end():end]
    if not _ENABLED_RE.search(body):
        return None
    body = _ENABLED_RE.sub(lambda m: m.group(1) + _format_tool_list(names), body, count=1)
    return text[: section.end()] + body + text[end:]


def load(root: Path | None = None) -> Config:
    root = (root or find_app_root()).resolve()
    data = default_config()
    path = root / CONFIG_NAME
    if path.is_file():
        try:
            user = tomllib.loads(read_text(path))
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"{path}: {exc}") from exc
        data = _deep_merge(data, user)
    _validate(data)
    return Config(root=root, data=data)


def write_default(root: Path, *, overwrite: bool = False) -> Path:
    path = root / CONFIG_NAME
    if path.exists() and not overwrite:
        return path
    root.mkdir(parents=True, exist_ok=True)
    write_atomic(path, default_config_text())
    return path
