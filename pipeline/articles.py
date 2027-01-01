"""Serving — Read back the full text of a cited article, so a reader can check an answer.

The index already holds every article, in document order; this joins its slices again. It
needs no embeddings, and so no API key.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from pipeline import config
from pipeline.text_utils import append_slice
from pipeline.vector_store import open_store


class _NoEmbeddings(Embeddings):
    """Placeholder: opening a store requires a client, reading its texts does not use it."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def embed_query(self, text: str) -> list[float]:
        raise NotImplementedError


@lru_cache(maxsize=1)
def _documents(path: Path, modified_at: float) -> list[Document]:
    """Load every chunk in document order; ``modified_at`` drops the cache after a rebuild."""
    store = open_store(path, _NoEmbeddings())
    return [
        store.docstore.search(store.index_to_docstore_id[position])  # type: ignore[misc]
        for position in range(store.index.ntotal)
    ]


def read_article(document_type: str, article_id: str) -> list[str]:
    """Return the text of an article, one entry per clause (most articles have just one).

    Args:
        document_type: Insurance domain as cited, e.g. "Konut".
        article_id: Article as cited, e.g. "C.11".

    Returns:
        The official wording, or an empty list if there is no such article.

    Raises:
        FileNotFoundError: If the index has not been built.
    """
    modified_at = (config.FAISS_INDEX_PATH / "index.faiss").stat().st_mtime
    sections: dict[str | None, str] = {}
    for document in _documents(config.FAISS_INDEX_PATH, modified_at):
        meta = document.metadata
        if (meta["document_type"], meta["article_id"]) != (document_type, article_id):
            continue
        clause = meta.get("clause")
        if clause in sections:
            sections[clause] = append_slice(sections[clause], document.page_content)
        else:
            sections[clause] = document.page_content
    return list(sections.values())
