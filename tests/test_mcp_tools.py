import pytest

from stm.mcp import tools as t


def test_catalogue_has_nine_tools():
    assert len(t.TOOL_NAMES) == 9
    assert set(t.WRITE_TOOLS) <= set(t.TOOL_NAMES)


def test_validate_orders_and_dedupes():
    assert t.validate(["get_results", "read_strategy", "get_results"]) == ["read_strategy", "get_results"]
    with pytest.raises(t.UnknownToolError):
        t.validate(["nope"])


def test_apply_changes():
    all_tools = list(t.TOOL_NAMES)
    ro = t.apply_changes(all_tools, read_only=True)
    assert not set(t.WRITE_TOOLS) & set(ro) and len(ro) == 6
    assert t.apply_changes(ro, enable=["run_backtest"]) == [x for x in all_tools if x not in ("edit_strategy", "set_risk_profile")]
    assert t.apply_changes([], all_on=True, disable=["edit_strategy"]) == [x for x in all_tools if x != "edit_strategy"]
    with pytest.raises(t.UnknownToolError):
        t.apply_changes(all_tools, disable=["bad"])


def test_describe_change():
    assert t.describe_change(["read_strategy"], ["get_results"]) == "get_results on, read_strategy off"
    assert t.describe_change(["read_strategy"], ["read_strategy"]) == ""
