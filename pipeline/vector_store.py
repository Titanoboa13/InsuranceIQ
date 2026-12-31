"""The one place that decides how vectors are compared (cosine similarity).

LangChain does not persist the distance strategy with a saved index: ``load_local``
silently falls back to Euclidean, and even ``DistanceStrategy.COSINE`` builds an L2 index.
Building and opening the store therefore both go through this module, so the metric used
to search can never drift from the metric the index was built with.

Cosine is implemented as an inner product over L2-normalised vectors. FAISS then returns
the cosine similarity itself (higher = more similar), and callers can use the raw score.
LangChain's own "relevance score" for inner product must NOT be used: it returns
``1 - similarity``, which reverses the meaning.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import faiss
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


class StaleIndexError(RuntimeError):
    """The index on disk uses another metric, so its scores would be meaningless."""


@contextmanager
def _ignore_normalize_warning() -> Iterator[None]:
    """Silence LangChain's claim that normalisation does not apply to inner product.

    The vectors are normalised regardless of the warning, and cosine depends on it.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Normalizing L2 is not applicable")
        yield


def build_store(documents: list[Document], embeddings: Embeddings) -> FAISS:
    """Embed ``documents`` into a new in-memory cosine index."""
    with _ignore_normalize_warning():
        return FAISS.from_documents(
            documents,
            embeddings,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            normalize_L2=True,
        )


def open_store(path: Path, embeddings: Embeddings) -> FAISS:
    """Load a persisted cosine index.

    ``allow_dangerous_deserialization=True`` is required because the sidecar
    (``index.pkl``) is a pickled docstore. That is safe here: the index is a local build
    artifact generated from the source PDFs (ADR-5), never an untrusted download.

    Args:
        path: Directory holding ``index.faiss`` and ``index.pkl``.
        embeddings: Client used to embed queries; must match the one used at ingest.

    Returns:
        The loaded store.

    Raises:
        StaleIndexError: If the index was built with another metric (older versions of
            this project produced L2 indexes).
    """
    with _ignore_normalize_warning():
        store = FAISS.load_local(
            str(path),
            embeddings,
            allow_dangerous_deserialization=True,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
            normalize_L2=True,
        )
    if store.index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise StaleIndexError(
            f"The index at {path} was not built for cosine similarity; "
            "run `python -m pipeline.ingest --rebuild`."
        )
    return store
