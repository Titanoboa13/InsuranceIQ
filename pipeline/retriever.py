"""Module 2 — Retriever (CLAUDE.md Section 5).

Responsibility: embed the user query, run a FAISS top-k semantic search against the
persisted index, and return the matched chunks together with a [0, 1] cosine
*relevance* score and the source metadata needed for mandatory citations (ADR-2).

The relevance score feeds the refusal contract (ADR-3): chunks scoring below
``SIMILARITY_THRESHOLD`` are dropped here so the downstream generator sees an empty
(or thin) context and refuses rather than fabricates an answer.

Provider boundary (CLAUDE.md Section 3): embeddings are constructed ONLY through
:func:`pipeline.embeddings.get_embeddings`. This module never builds an embedding
client itself, so the query is embedded with the exact model used at ingest time and
the query/document vector spaces stay aligned. The ``embeddings``/``index``
injection points exist so tests can swap in a deterministic fake and stay offline
(ADR-4).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from typing import Any

from langchain_community.vectorstores import FAISS

from pipeline import config
from pipeline.embeddings import get_embeddings

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A single search hit: chunk text, its relevance score, and source metadata.

    Why a dedicated type and not the raw ``(Document, score)`` tuple: the rest of
    Module 2 (context builder, guardrails, citations) only needs the text, a
    comparable score, and the provenance fields. Exposing those explicitly keeps the
    LangChain ``Document`` shape from leaking across the module boundary, while
    ``metadata`` preserves the full original dict for anything not promoted to a field.

    Attributes:
        text: The chunk content (a SEDDK article or article fragment).
        score: Cosine relevance in [0, 1], higher = more relevant. Derived from the
            COSINE-configured index via ``similarity_search_with_relevance_scores``.
        document_type: Insurance domain of the source (e.g. "Kasko", "Sağlık").
        article_id: Source article identifier (e.g. "A.1", "Madde 2") for citation.
        title: Article/section title.
        metadata: The full, unmodified metadata dict carried by the indexed chunk.
    """

    text: str
    score: float
    document_type: str
    article_id: str
    title: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_index(embeddings: Any | None = None) -> FAISS:
    """Load the persisted FAISS index (vectors + chunk metadata) from disk.

    Why inject ``embeddings``: in production we default to the single Gemini provider
    boundary so the query embedder matches the one used at ingest. Tests pass a
    deterministic fake to exercise the load/search path without a network or API key.

    ``allow_dangerous_deserialization=True`` is required because the index sidecar
    (``index.pkl``) is a pickled docstore. This is safe here: the index is a local
    build artifact we generate ourselves from the source PDFs (ADR-5), never an
    untrusted download.

    Args:
        embeddings: Embedding client to attach to the store. Defaults to
            :func:`get_embeddings` (the Gemini provider).

    Returns:
        The loaded :class:`FAISS` vector store.

    Raises:
        FileNotFoundError: If the index files are absent, with an actionable hint to
            run ingestion — fail fast instead of surfacing an opaque load error.
    """
    index_file = config.FAISS_INDEX_PATH / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {config.FAISS_INDEX_PATH}; "
            "run `python -m pipeline.ingest --rebuild`."
        )

    if embeddings is None:
        embeddings = get_embeddings()

    return FAISS.load_local(
        str(config.FAISS_INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def retrieve(
    query: str,
    k: int | None = None,
    threshold: float | None = None,
    index: FAISS | None = None,
) -> list[RetrievedChunk]:
    """Return the top-k relevant chunks for ``query``, filtered by relevance threshold.

    Pipeline: validate input → embed query (inside FAISS) → top-k semantic search →
    map to :class:`RetrievedChunk` → drop below-threshold hits (ADR-3).

    We deliberately use ``similarity_search_with_relevance_scores``, NOT
    ``similarity_search_with_score``: the index is built with COSINE
    (``DISTANCE_STRATEGY``), so the relevance API yields a normalised [0, 1] score
    where higher = more relevant, matching how ``SIMILARITY_THRESHOLD`` reads. The
    raw-distance API would invert the comparison (lower = more similar) and silently
    break the refusal contract.

    Args:
        query: Raw user question (already length/scope-validated upstream).
        k: Number of candidates to fetch. Defaults to ``RETRIEVAL_TOP_K``.
        threshold: Minimum relevance to keep a chunk. Defaults to
            ``SIMILARITY_THRESHOLD``.
        index: Pre-loaded store. Defaults to :func:`load_index` (loads from disk).

    Returns:
        Chunks with ``score >= threshold``, in descending score order. May be empty —
        an empty result is a valid, important signal that nothing relevant was found.
    """
    k = config.RETRIEVAL_TOP_K if k is None else k
    threshold = config.SIMILARITY_THRESHOLD if threshold is None else threshold

    # Short-circuit empty/whitespace input BEFORE touching embeddings: an empty query
    # has no meaningful vector and would waste an API call (and could throw).
    if not query or not query.strip():
        logger.info("Empty query received; returning no results without embedding.")
        return []

    if index is None:
        index = load_index()

    # Never log the raw query at INFO: it may carry PII (CLAUDE.md Section 8). Length
    # is enough to reason about behaviour.
    docs_and_scores = index.similarity_search_with_relevance_scores(query, k=k)

    chunks: list[RetrievedChunk] = []
    for doc, score in docs_and_scores:
        meta = doc.metadata or {}
        chunks.append(
            RetrievedChunk(
                text=doc.page_content,
                score=float(score),
                # Safe defaults: a chunk missing provenance must not crash retrieval;
                # the citation layer can flag "unknown" rather than the system failing.
                document_type=meta.get("document_type", "unknown"),
                article_id=meta.get("article_id", "unknown"),
                title=meta.get("title", ""),
                metadata=dict(meta),
            )
        )

    # FAISS returns nearest-first, so scores already descend; keep only the relevant
    # ones (ADR-3). Re-sort defensively to guarantee the documented ordering contract.
    kept = sorted(
        (c for c in chunks if c.score >= threshold),
        key=lambda c: c.score,
        reverse=True,
    )

    logger.info(
        "Retrieval: query_len=%d k=%d threshold=%.3f candidates=%d kept=%d",
        len(query),
        k,
        threshold,
        len(chunks),
        len(kept),
    )
    return kept


def _main() -> None:
    """Minimal manual smoke test against the REAL index — this WILL hit the Gemini API.

    Usage: ``python -m pipeline.retriever "kasko poliçesi neyi kapsar?"``
    """
    logging.basicConfig(level=logging.INFO)
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print('Usage: python -m pipeline.retriever "<question>"')
        return

    hits = retrieve(query)
    if not hits:
        print("No chunks passed the relevance threshold.")
        return

    for hit in hits:
        print(
            f"[{hit.score:.3f}] {hit.document_type} {hit.article_id} — "
            f"{hit.title}: {hit.text[:150]}"
        )


if __name__ == "__main__":
    _main()
