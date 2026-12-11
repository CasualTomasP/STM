import pytest

from stm import config as cfgmod
from stm.workspace.store import Store


@pytest.fixture(autouse=True)
def _isolate_home(monkeypatch):
    monkeypatch.delenv("STM_HOME", raising=False)


@pytest.fixture
def ws(tmp_path):
    """Fresh workspace (db/ + exports/) in a temp folder."""
    s = Store.from_config(cfgmod.load(tmp_path))
    s.init()
    return s
