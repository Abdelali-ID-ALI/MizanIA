import pytest
from gate0 import store


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    monkeypatch.setenv("MIZAN_DATA", str(tmp_path))
    store.init()
    return tmp_path
