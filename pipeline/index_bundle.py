"""Serving — Carry a built index to a server that has neither the PDFs nor a volume.

The index is a build artifact and stays out of git (ADR-5), and rebuilding it on a server
would need the PDFs and minutes of quota. Instead it is packed once, uploaded anywhere, and
fetched by the API on its first start:

    python -m pipeline.index_bundle     # writes data/index_bundle.zip and prints its SHA-256

Then set ``INDEX_URL`` and ``INDEX_SHA256`` on the server. The checksum is mandatory: part of
the index is a Python pickle, and opening a pickle somebody else replaced would run their code.
"""

from __future__ import annotations

import hashlib
import io
import logging
import zipfile

import httpx

from pipeline import config

logger = logging.getLogger(__name__)

_FILES = ("index.faiss", "index.pkl")
_TIMEOUT_SECONDS = 60.0


class IndexBundleError(RuntimeError):
    """The index could not be fetched, or is not the expected one."""


def pack_index() -> str:
    """Write the index files to ``INDEX_BUNDLE_PATH`` and return the SHA-256 of the archive."""
    with zipfile.ZipFile(config.INDEX_BUNDLE_PATH, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in _FILES:
            bundle.write(config.FAISS_INDEX_PATH / name, name)
    return hashlib.sha256(config.INDEX_BUNDLE_PATH.read_bytes()).hexdigest()


def fetch_index_if_missing() -> None:
    """Download the index on a server that has none; do nothing otherwise.

    Raises:
        IndexBundleError: If the download fails or its checksum does not match.
    """
    if (config.FAISS_INDEX_PATH / "index.faiss").exists() or not config.INDEX_URL:
        return
    if not config.INDEX_SHA256:
        raise IndexBundleError("INDEX_URL is set but INDEX_SHA256 is not.")

    try:
        response = httpx.get(config.INDEX_URL, follow_redirects=True, timeout=_TIMEOUT_SECONDS)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise IndexBundleError(f"Could not download the index ({type(exc).__name__}).") from exc

    if hashlib.sha256(response.content).hexdigest() != config.INDEX_SHA256.lower():
        raise IndexBundleError("The downloaded index does not match INDEX_SHA256.")

    config.FAISS_INDEX_PATH.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as bundle:
        # index.faiss last: its presence is what marks the index as complete.
        for name in reversed(_FILES):
            (config.FAISS_INDEX_PATH / name).write_bytes(bundle.read(name))
    logger.info("Fetched the index (%d bytes).", len(response.content))


if __name__ == "__main__":
    print(f"{config.INDEX_BUNDLE_PATH}\nINDEX_SHA256={pack_index()}")
