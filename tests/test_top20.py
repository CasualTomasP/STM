"""stm data top20 with EDGAR and Alpaca mocked (no network)."""
import shutil
from importlib import resources
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from stm.marketdata import top20
from stm.workspace.cli import app

N_OK = 22


def _tickers():
    d = {"0": {"cik_str": 1, "ticker": "GOOGL"}, "1": {"cik_str": 1, "ticker": "GOOG"},
         "2": {"cik_str": 2, "ticker": "BRK-B"}}
    for i in range(3, N_OK + 3):
        d[str(i)] = {"cik_str": i, "ticker": f"T{i}"}
    return d


def _frames():
    rows = [{"cik": 1, "val": 100}, {"cik": 1, "val": 50}, {"cik": 2, "val": 1000}]    # CIK 1 = 150 over two classes
    rows += [{"cik": i, "val": 10 + i} for i in range(3, N_OK + 3)]
    return {"data": rows}


class FakeClient:
    def __init__(self, late=()):
        self.late = set(late)

    def get(self, path, params):
        return {s: {"dailyBar": {"c": 1.0}} for s in params["symbols"].split(",")}

    def bars(self, t, tf, start, end):
        assert tf == "1Day" and start.startswith("2016-01-04")
        return pd.DataFrame() if t in self.late else pd.DataFrame({"c": [1.0]})


def _get(url, headers=None):
    return _tickers() if url == top20.TICKERS else _frames()


@pytest.fixture
def yaml_home(tmp_path, monkeypatch):
    src = Path(str(resources.files("stm").joinpath("defaults", "datasets.yaml")))
    (tmp_path / "defaults").mkdir()
    dst = tmp_path / "defaults" / "datasets.yaml"
    shutil.copy(src, dst)
    monkeypatch.setattr(top20.resources, "files", lambda _: tmp_path)
    return dst


def test_cik_mapping_and_class_summing():
    assert top20.ticker_by_cik(_get)[1] == "GOOGL" and top20.ticker_by_cik(_get)[2] == "BRK.B"
    assert top20.shares_by_cik(_get)[1] == 150


def test_frames_falls_back_to_previous_quarter():
    seen = []

    def get(url, headers=None):
        seen.append(url)
        return None if len(seen) < 3 else _frames()
    top20.shares_by_cik(get)
    assert len(seen) == 3


def test_dry_run_skips_late_listing_exactly_20_yaml_unchanged(yaml_home):
    before = yaml_home.read_text(encoding="utf-8")
    top = top20.ranking(top20.shares_by_cik(_get), top20.ticker_by_cik(_get), FakeClient())
    assert top[0][0] == "BRK.B"
    late = top[1][0]                      # second by cap lists late
    added, _ = top20.run(FakeClient(late={late}), True, log=lambda m: None, get=_get)
    assert yaml_home.read_text(encoding="utf-8") == before
    new = top20.pick(top, FakeClient(late={late}))
    assert len(new) == 20 and late not in new and "GOOG" not in new


def test_write_rewrites_lists_keeps_comments(yaml_home):
    top20.run(FakeClient(), False, log=lambda m: None, get=_get)
    text = yaml_home.read_text(encoding="utf-8")
    assert "benchmark only, not tradeable" in text and "# class: asset class" in text
    assert "SPY:" in text and "EURUSD:" in text and "AAPL:" not in text      # the forex pairs stay (asset-modes M3)
    assert text.count("{source: alpaca") == 21                      # SPY + 20
    assert "BRK.B:" in text and "GOOGL:" in text
    preset = text.split("real-us-stocks:")[1].split("real-fx-majors:")[0]      # the forex preset follows it
    assert preset.split("symbols:")[1].count(",") == 19 and "AAPL" not in preset


def test_fewer_than_20_with_history_raises():
    ranked = [(f"X{i}", 1.0) for i in range(25)]
    with pytest.raises(top20.Top20Error):
        top20.pick(ranked, FakeClient(late={f"X{i}" for i in range(10)}))


def test_api_error_leaves_yaml_untouched(yaml_home):
    before = yaml_home.read_text(encoding="utf-8")

    def bad(url, headers=None):
        raise top20.Top20Error("boom")
    with pytest.raises(top20.Top20Error):
        top20.run(FakeClient(), False, log=lambda m: None, get=bad)

    class Boom(FakeClient):
        def bars(self, *a):
            raise RuntimeError("alpaca down")
    with pytest.raises(RuntimeError):
        top20.run(Boom(), False, log=lambda m: None, get=_get)
    assert yaml_home.read_text(encoding="utf-8") == before


def test_cli_exits_nonzero_on_error(yaml_home, monkeypatch):
    from stm.marketdata import alpaca
    before = yaml_home.read_text(encoding="utf-8")
    monkeypatch.setattr(alpaca, "get_keys", lambda: ("k", "s"))
    monkeypatch.setattr(top20, "_get", lambda *a, **k: (_ for _ in ()).throw(top20.Top20Error("net down")))
    monkeypatch.setattr(top20.run, "__defaults__", (print, lambda *a, **k: (_ for _ in ()).throw(top20.Top20Error("net down"))))
    r = CliRunner().invoke(app, ["data", "top20"])
    assert r.exit_code != 0 and "net down" in r.output
    assert yaml_home.read_text(encoding="utf-8") == before
