"""Module 1 — A disk cache in front of the embedding provider.

Embedding the corpus takes minutes and about a third of the free tier's daily quota, yet a
new PDF or chunking rule usually changes only some of the chunks. With the cache, ingestion
pays only for texts it has never embedded, and a run stopped by the quota resumes where it
ended.

Used by ingestion and the retrieval experiments. The live `/ask` path deliberately does not
use it: users' questions should leave no trace on disk.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import time
from collections.abc import Iterable, Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
from langchain_core.embeddings import Embeddings

from pipeline import config
from pipeline.embeddings import get_embeddings

logger = logging.getLogger(__name__)

# Provider quotas are counted per minute.
_RATE_LIMIT_WINDOW_SECONDS = 60

# A deliberately low estimate for Turkish, so that batches stay under the token quota.
_CHARS_PER_TOKEN = 2


def _batches(texts: list[str]) -> Iterator[list[str]]:
    """Split texts into batches that each fit both per-minute quotas (texts and tokens)."""
    batch: list[str] = []
    tokens = 0
    for text in texts:
        size = len(text) // _CHARS_PER_TOKEN
        if batch and (
            len(batch) == config.EMBEDDING_TEXTS_PER_MINUTE
            or tokens + size > config.EMBEDDING_TOKENS_PER_MINUTE
        ):
            yield batch
            batch, tokens = [], 0
        batch.append(text)
        tokens += size
    if batch:
        yield batch


def cache_key(kind: str, text: str) -> str:
    """Identify a vector by everything that determines it.

    ``kind`` ("document" or "query") matters because Gemini embeds the two differently.
    """
    source = f"{config.GEMINI_EMBEDDING_MODEL}\n{config.EMBEDDING_DIMENSIONS}\n{kind}\n{text}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


class CachedEmbeddings(Embeddings):
    """Embeds each text once per embedding model and remembers the vector on disk.

    The provider is created on first use, so a fully cached run needs no API key.
    """

    def __init__(self, inner: Embeddings | None = None, path: Path | None = None) -> None:
        self._inner = inner
        self._path = path or config.EMBEDDING_CACHE_PATH
        self._last_batch_at: float | None = None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB)")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def _provider(self) -> Embeddings:
        self._inner = self._inner or get_embeddings()
        return self._inner

    def _read(self, key: str) -> list[float] | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT vector FROM vectors WHERE key = ?", (key,)).fetchone()
        return np.frombuffer(row[0], dtype=np.float32).tolist() if row else None

    def store(self, kind: str, texts: Iterable[str], vectors: Iterable[list[float]]) -> None:
        """Remember the vectors of ``texts``."""
        rows = [
            (cache_key(kind, text), np.asarray(vector, dtype=np.float32).tobytes())
            for text, vector in zip(texts, vectors)
        ]
        with closing(self._connect()) as db, db:
            db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)", rows)

    def _wait_for_quota(self) -> None:
        """Keep a full window between batches, also across calls (several indexes in a row)."""
        if self._last_batch_at is not None:
            remaining = self._last_batch_at + _RATE_LIMIT_WINDOW_SECONDS - time.monotonic()
            if remaining > 0:
                logger.info("Waiting %.0fs for the provider's rate limit.", remaining)
                time.sleep(remaining)
        self._last_batch_at = time.monotonic()

    def embed_query(self, text: str) -> list[float]:
        """Return the vector of a question, calling the provider only the first time."""
        vector = self._read(cache_key("query", text))
        if vector is None:
            self.store("query", [text], [self._provider().embed_query(text)])
            vector = self._read(cache_key("query", text))
        return vector  # type: ignore[return-value] - stored just above

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Return the vectors of ``texts``, sending only the new ones to the provider.

        New texts go out one batch per minute (see :func:`_batches`): the whole corpus
        exceeds the free tier's per-minute quotas and would fail with HTTP 429.
        """
        new = [t for t in dict.fromkeys(texts) if self._read(cache_key("document", t)) is None]
        logger.info("Embedding %d new texts; %d are cached.", len(new), len(texts) - len(new))
        for batch in _batches(new):
            self._wait_for_quota()
            # Saved per batch: an exhausted quota must not cost the earlier ones.
            self.store("document", batch, self._provider().embed_documents(batch))
        return [self._read(cache_key("document", text)) for text in texts]  # type: ignore[misc]
