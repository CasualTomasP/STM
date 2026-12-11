"""QA: spec-cleanup criteria 2, 5, 6 (dist yaml loads, ZscoreFade constraint, export substep label)."""

import logging
from pathlib import Path

import pytest

from stm.generator import storage
from stm.strategies import dsl, registry
from stm.strategies.params import check_constraints
from stm.workspace import export as ex, runlog, runs

DIST = Path(__file__).resolve().parents[1] / "dist" / "stm" / "db" / "strategies" / "rsi_pullback"


@pytest.mark.parametrize("rel", ["strategy.yaml", "history/0.3/strategy.yaml"])
def test_dist_rsi_pullback_yaml_has_no_regime_and_loads(rel, caplog):
    text = (DIST / rel).read_text(encoding="utf-8")
    assert "regime:" not in text and "gate:" in text
    with caplog.at_level(logging.WARNING):
        assert dsl.load(text) is not None
    assert "regime" not in caplog.text


def test_zscore_fade_constraints():
    c = registry.get_class("zscore_fade").constraints
    assert check_constraints(c, {"entry_z": 0.8, "exit_z": -1.0})
    assert not check_constraints(c, {"entry_z": 2.0, "exit_z": 0.5})


@pytest.mark.parametrize("kind,subbars,expect", [("synthetic", True, "bridge"), ("synthetic", False, "ohlc4")])
def test_export_substep_label_synthetic(monkeypatch, tmp_path, kind, subbars, expect):
    if subbars:
        (tmp_path / "subbars_X.parquet").write_bytes(b"")
    store = type("S", (), {"run_log_path": tmp_path / "log.csv"})()
    monkeypatch.setattr(runlog, "read_rows", lambda p: [{"strategy": "s", "run_id": "r"}])
    monkeypatch.setattr(runs, "load_config", lambda st, r: {"market_id": "m", "run_config": {"intrabar": True}})
    monkeypatch.setattr(storage, "load_meta", lambda st, m: {"kind": kind, "timeframe": "1Min"})
    monkeypatch.setattr(storage, "_market_dir", lambda st, m: tmp_path)
    d = ex._last_run_decision(store, "s")
    assert d["intrabar"] and d["substep"] == expect
