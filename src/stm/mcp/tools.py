"""Catalogue of MCP tools the server can expose, and selection helpers.

The selection lives in stm.toml under [mcp] enabled_tools and is read once
when `stm mcp serve` starts, so changes apply on the next connection.
"""

from __future__ import annotations

from collections.abc import Iterable

TOOL_NAMES: tuple[str, ...] = (
    "read_strategy",
    "edit_strategy",
    "run_backtest",
    "get_results",
    "list_markets",
    "get_risk_profile",
    "set_risk_profile",
    "list_risk_profiles",
    "get_blocked_trades",
)

# Tools that change state; the "Read-only" quick option turns these off.
WRITE_TOOLS: tuple[str, ...] = ("edit_strategy", "set_risk_profile", "run_backtest")


class UnknownToolError(ValueError):
    pass


def validate(names: Iterable[str]) -> list[str]:
    """Return names in catalogue order, de-duplicated; raise on unknown names."""
    wanted = list(names)
    unknown = sorted(set(wanted) - set(TOOL_NAMES))
    if unknown:
        raise UnknownToolError(
            f"unknown MCP tool(s): {', '.join(unknown)}; known: {', '.join(TOOL_NAMES)}"
        )
    wanted_set = set(wanted)
    return [t for t in TOOL_NAMES if t in wanted_set]


def apply_changes(
    current: Iterable[str],
    enable: Iterable[str] = (),
    disable: Iterable[str] = (),
    *,
    all_on: bool = False,
    read_only: bool = False,
) -> list[str]:
    """Compute a new selection. Order of application: all/read-only, enable, disable."""
    selected = set(validate(current))
    enable = validate(enable)
    disable = validate(disable)
    if all_on:
        selected = set(TOOL_NAMES)
    if read_only:
        selected = set(TOOL_NAMES) - set(WRITE_TOOLS)
    selected |= set(enable)
    selected -= set(disable)
    return [t for t in TOOL_NAMES if t in selected]


def describe_change(before: Iterable[str], after: Iterable[str]) -> str:
    """Human-readable change summary for the activity log, e.g. 'edit_strategy off'."""
    b, a = set(before), set(after)
    parts = [f"{t} on" for t in TOOL_NAMES if t in a - b]
    parts += [f"{t} off" for t in TOOL_NAMES if t in b - a]
    return ", ".join(parts)
