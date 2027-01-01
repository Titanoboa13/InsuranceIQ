"""Unit tests for moving the index to a server: HTTP mocked, no network."""

from __future__ import annotations

import httpx
import pytest

from pipeline import config, index_bundle
from pipeline.index_bundle import IndexBundleError, fetch_index_if_missing, pack_index


@pytest.fixture
def server(monkeypatch, tmp_path, mocker):
    """A packed index, and a server without one that is configured to fetch it."""
    built = tmp_path / "built"
    built.mkdir()
    (built / "index.faiss").write_bytes(b"vectors")
    (built / "index.pkl").write_bytes(b"texts")
    monkeypatch.setattr(config, "FAISS_INDEX_PATH", built)
    monkeypatch.setattr(config, "INDEX_BUNDLE_PATH", tmp_path / "bundle.zip")
    monkeypatch.setattr(config, "INDEX_SHA256", pack_index())
    monkeypatch.setattr(config, "INDEX_URL", "https://files.example/bundle.zip")
    monkeypatch.setattr(config, "FAISS_INDEX_PATH", tmp_path / "server" / "index")

    def respond(status: int = 200, content: bytes | None = None):
        body = (tmp_path / "bundle.zip").read_bytes() if content is None else content
        request = httpx.Request("GET", config.INDEX_URL)
        return mocker.patch.object(
            index_bundle.httpx, "get", return_value=httpx.Response(status, content=body, request=request)
        )

    return respond


def test_missing_index_is_fetched_once(server) -> None:
    get = server()

    fetch_index_if_missing()
    fetch_index_if_missing()

    assert (config.FAISS_INDEX_PATH / "index.faiss").read_bytes() == b"vectors"
    assert (config.FAISS_INDEX_PATH / "index.pkl").read_bytes() == b"texts"
    get.assert_called_once()


@pytest.mark.parametrize(("status", "content"), [(200, b"tampered"), (404, None)])
def test_wrong_or_failed_download_writes_nothing(server, status, content) -> None:
    server(status, content)

    with pytest.raises(IndexBundleError):
        fetch_index_if_missing()

    assert not config.FAISS_INDEX_PATH.exists()


def test_address_without_a_checksum_is_rejected_before_downloading(server, monkeypatch) -> None:
    get = server()
    monkeypatch.setattr(config, "INDEX_SHA256", "")

    with pytest.raises(IndexBundleError, match="INDEX_SHA256"):
        fetch_index_if_missing()
    get.assert_not_called()


def test_nothing_happens_without_an_address(server, monkeypatch) -> None:
    get = server()
    monkeypatch.setattr(config, "INDEX_URL", "")

    fetch_index_if_missing()
    get.assert_not_called()
