from datetime import datetime

import pytest

from stm import config as cfgmod
from stm.workspace import activity, runlog
from stm.workspace.store import DB_SUBDIRS, EXPORT_KINDS, Store, StoreError


@pytest.fixture
def store(tmp_path):
    s = Store.from_config(cfgmod.load(tmp_path))
    s.init()
    return s


def test_init_creates_layout(tmp_path):
    s = Store.from_config(cfgmod.load(tmp_path))
    created = s.init()
    for d in DB_SUBDIRS:
        assert (tmp_path / "db" / d).is_dir()
    for k in EXPORT_KINDS:
        assert (tmp_path / "exports" / k).is_dir()
    assert len(created) == len(DB_SUBDIRS) + len(EXPORT_KINDS)
    assert s.init() == []
    assert s.missing() == []


@pytest.mark.parametrize("bad", ["", "..", "../x", "a/b", "a\\b", "x..y", ".hidden", "a b"])
def test_ids_cannot_escape(store, bad):
    with pytest.raises(StoreError):
        store.strategy_dir(bad)
    with pytest.raises(StoreError):
        store.market_dir(bad)


def test_paths(store, tmp_path):
    assert store.strategy_dir("ema_cross_rsi") == tmp_path / "db" / "strategies" / "ema_cross_rsi"
    assert store.risk_profile_path("Normal") == tmp_path / "db" / "risk_profiles" / "Normal.yaml"
    assert store.export_dir("market") == tmp_path / "exports" / "market"
    with pytest.raises(StoreError):
        store.export_dir("reports")
    with pytest.raises(StoreError):
        store.run_dir("run-1")


def test_next_run_id_uses_log_and_folders(store):
    assert store.next_run_id() == "r-0001"
    runlog.append_row(store.run_log_path, {"run_id": "r-0007", "strategy": "x"})
    assert store.next_run_id() == "r-0008"
    store.run_dir("r-0011").mkdir()
    assert store.next_run_id() == "r-0012"
    run_id, path = store.new_run_dir()
    assert run_id == "r-0012" and path.is_dir()
    assert store.next_run_id() == "r-0013"


def test_listings(store):
    store.market_dir("mkt_42").mkdir()
    store.strategy_dir("b").mkdir()
    store.strategy_dir("a").mkdir()
    store.risk_profile_path("Normal").write_text("x", encoding="utf-8")
    store.run_dir("r-0001").mkdir()
    (store.runs_dir / "junk").mkdir()
    assert store.list_markets() == ["mkt_42"]
    assert store.list_strategies() == ["a", "b"]
    assert store.list_risk_profiles() == ["Normal"]
    assert store.list_runs() == ["r-0001"]


def test_run_log_roundtrip(store):
    p = store.run_log_path
    runlog.append_row(p, {"run_id": "r-0001", "strategy": "ema_cross_rsi@1.2", "cagr": 4.0})
    runlog.append_row(p, {"run_id": "r-0002", "notes": "comma, \"quoted\""})
    rows = runlog.read_rows(p)
    assert [r["run_id"] for r in rows] == ["r-0001", "r-0002"]
    assert rows[0]["cagr"] == "4.0"
    assert rows[1]["notes"] == 'comma, "quoted"'
    assert list(rows[0]) == list(runlog.COLUMNS)

    runlog.update_row(p, "r-0001", export_status="exported")
    assert runlog.read_rows(p)[0]["export_status"] == "exported"

    with pytest.raises(runlog.RunLogError):
        runlog.append_row(p, {"run_id": "r-0001"})
    with pytest.raises(runlog.RunLogError):
        runlog.append_row(p, {"run_id": "r-0003", "bogus": 1})
    with pytest.raises(runlog.RunLogError):
        runlog.update_row(p, "r-0099", notes="x")
    with pytest.raises(runlog.RunLogError):
        runlog.update_row(p, "r-0001", run_id="r-0005")


def test_activity_log(store):
    store.log_activity("Claude ran backtest r-0142", source="claude")
    activity.append(store.activity_log_path, "Tools changed:\tedit_strategy off", source="user",
                    when=datetime(2026, 11, 19, 23, 58, 7))
    with store.activity_log_path.open("a", encoding="utf-8") as fh:
        fh.write("garbage line\n")
    entries = store.recent_activity()
    assert [e.message for e in entries] == [
        "Tools changed: edit_strategy off",
        "Claude ran backtest r-0142",
    ]
    assert entries[0].short() == "23:58 Tools changed: edit_strategy off"
    assert store.recent_activity(1)[0].source == "user"


def test_run_log_keeps_every_row_under_concurrent_writers(store):
    import threading

    path = store.run_log_path
    runlog.append_row(path, {"run_id": "r-0001"})

    def add(i):
        runlog.append_row(path, {"run_id": runlog.format_run_id(i)})
        runlog.update_row(path, "r-0001", notes=f"touched by {i}")

    threads = [threading.Thread(target=add, args=(i,)) for i in range(2, 22)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert {r["run_id"] for r in runlog.read_rows(path)} == {runlog.format_run_id(i) for i in range(1, 22)}
