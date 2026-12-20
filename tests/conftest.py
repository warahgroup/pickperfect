import pytest


@pytest.fixture(autouse=True)
def _isolated_data(tmp_path_factory, monkeypatch):
    """Never touch the real style model or teaching data in tests."""
    monkeypatch.setenv("PICKPERFECT_DATA", str(tmp_path_factory.mktemp("ppdata")))
