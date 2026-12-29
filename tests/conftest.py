import pytest

from paperscan.prng.index import StreamIndex, build_index


@pytest.fixture(scope="session")
def tiny_index(tmp_path_factory) -> StreamIndex:
    """A small stream index (7 seeds, 3000 draws per stream) built once per test session."""
    root = tmp_path_factory.mktemp("paperscan-cache")
    build_index("tiny", root=root, log=lambda *_: None)
    return StreamIndex("tiny", root=root)


@pytest.fixture(autouse=True)
def no_external_tools(monkeypatch):
    """Tests never start paper-integrity (a container); its adapter is tested on recorded output."""
    monkeypatch.setenv("PAPERSCAN_INTEGRITY", "off")
