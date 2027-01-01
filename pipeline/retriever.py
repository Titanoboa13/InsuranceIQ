"""Module 2 — Retriever (CLAUDE.md Section 5).

Responsibility: embed the user query, run a FAISS top-k semantic search against the
persisted index, and return the matched chunks together with their cosine
*similarity* score and the source metadata needed for mandatory citations (ADR-2).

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
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from langchain_community.vectorstores import FAISS

from pipeline import config
from pipeline.embeddings import get_embeddings
from pipeline.keyword_search import Bm25Index
from pipeline.reranker import rerank as rerank_chunks
from pipeline.text_utils import turkish_fold
from pipeline.vector_store import open_store

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+")

# Folded word stems that name each domain; stems, because Turkish adds suffixes
# ("kaskom", "konutta"). "Yangın" maps to Konut: that document is the fire policy.
_DOMAIN_STEMS: dict[str, tuple[str, ...]] = {
    "Kasko": ("kasko",),
    "Konut": ("konut", "yangin"),
    "Sağlık": ("saglik", "saglig"),
    "Trafik": ("trafik", "trafig"),
    "Hayat": ("hayat",),
}


# Standard constant of reciprocal rank fusion: it keeps a single first place in one ranking
# from outweighing good places in both.
_RRF_K = 60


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
        score: Cosine similarity to the query, higher = more relevant (at most 1; see
            :mod:`pipeline.vector_store`).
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

    Args:
        embeddings: Embedding client to attach to the store. Defaults to
            :func:`get_embeddings` (the Gemini provider).

    Returns:
        The loaded :class:`FAISS` vector store.

    Raises:
        FileNotFoundError: If the index files are absent, with an actionable hint to
            run ingestion — fail fast instead of surfacing an opaque load error.
        StaleIndexError: If the index was built for another similarity metric.
    """
    index_file = config.FAISS_INDEX_PATH / "index.faiss"
    if not index_file.exists():
        raise FileNotFoundError(
            f"FAISS index not found at {config.FAISS_INDEX_PATH}; "
            "run `python -m pipeline.ingest --rebuild`."
        )

    if embeddings is None:
        embeddings = get_embeddings()

    return open_store(config.FAISS_INDEX_PATH, embeddings)


def _named_domains(query: str) -> list[str]:
    """Return the insurance domains the question mentions by name, in a fixed order."""
    words = _WORD_RE.findall(turkish_fold(query))
    return [
        domain
        for domain, stems in _DOMAIN_STEMS.items()
        if any(word.startswith(stems) for word in words)
    ]


def _take_diverse(chunks: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
    """Take the best ``k`` chunks, at most ``MAX_CHUNKS_PER_ARTICLE`` from any article.

    Without the cap one long article can fill all the slots and hide the article that
    answers the question. A clause counts as its own article: Konut C.11 holds a dozen
    unrelated ones.
    """
    per_article: Counter[tuple[str, str, str | None]] = Counter()
    taken: list[RetrievedChunk] = []
    for chunk in chunks:
        if len(taken) == k:
            break
        key = (chunk.document_type, chunk.article_id, chunk.metadata.get("clause"))
        if per_article[key] < config.MAX_CHUNKS_PER_ARTICLE:
            per_article[key] += 1
            taken.append(chunk)
    return taken


def _fuse_with_keywords(
    query: str, ranked: list[RetrievedChunk], threshold: float, k: int
) -> list[RetrievedChunk]:
    """Re-rank ``ranked`` (all chunks, best cosine first) by vector and keyword rank.

    Reciprocal rank fusion uses only the positions, because a cosine similarity and a BM25
    score are not on a common scale. A chunk qualifies by passing the cosine threshold or by
    being among the ``k`` best keyword matches; the second route is the point of the
    hybrid: it finds an article that shares the question's exact term but not its phrasing.
    """
    # The domain and heading are searched too: articles rarely repeat their policy's name.
    texts = [f"{c.document_type} {c.title}\n{c.text}" for c in ranked]
    scores = Bm25Index(texts).scores(query)
    matches = [i for i in range(len(ranked)) if scores[i] > 0]
    matches.sort(key=lambda i: scores[i], reverse=True)
    keyword_rank = {position: rank for rank, position in enumerate(matches, start=1)}

    def fused(position: int) -> float:
        score = 1 / (_RRF_K + position + 1)
        if position in keyword_rank:
            score += 1 / (_RRF_K + keyword_rank[position])
        return score

    qualified = [
        i for i, chunk in enumerate(ranked)
        if chunk.score >= threshold or keyword_rank.get(i, k + 1) <= k
    ]
    return [ranked[i] for i in sorted(qualified, key=fused, reverse=True)]


def retrieve(
    query: str,
    k: int | None = None,
    threshold: float | None = None,
    index: FAISS | None = None,
    hybrid: bool | None = None,
    rerank: bool | None = None,
) -> list[RetrievedChunk]:
    """Return the most relevant chunks for ``query``, best first.

    Pipeline: embed the query → score every chunk → drop hits below the threshold (ADR-3)
    → optionally fuse with keywords and rerank → pick a diverse top-k.

    A question naming two or more domains ("kasko mu, konut mu?") is a comparison, and
    plain top-k tends to return only the stronger side. Each named domain then gets its
    own top-k, so the generator sees evidence for both.

    Every chunk is scored, not just k of them, because selection needs candidates beyond
    the first k. The flat index computes all the scores anyway and holds a few hundred
    vectors, so this costs nothing noticeable.

    Args:
        query: Raw user question (already length/scope-validated upstream).
        k: Maximum chunks to return (per domain for comparisons). Defaults to
            ``RETRIEVAL_TOP_K``.
        threshold: Minimum relevance to keep a chunk. Defaults to
            ``SIMILARITY_THRESHOLD``.
        index: Pre-loaded store. Defaults to :func:`load_index` (loads from disk).
        hybrid: Also rank by keywords (see :func:`_fuse_with_keywords`). Defaults to
            ``HYBRID_SEARCH``.
        rerank: Also let the LLM order the best ``RERANK_CANDIDATES`` chunks, at the cost of
            one more call (see :mod:`pipeline.reranker`). Defaults to ``RERANK``.

    Returns:
        Chunks without duplicates, ordered by cosine similarity, or by the fused or
        reranked order in those modes. Empty if no chunk reaches ``threshold`` — a valid, important signal
        that nothing relevant was found. Hybrid mode keeps that rule: a shared word alone
        must not turn an off-topic question into an answerable one.
    """
    k = config.RETRIEVAL_TOP_K if k is None else k
    threshold = config.SIMILARITY_THRESHOLD if threshold is None else threshold
    hybrid = config.HYBRID_SEARCH if hybrid is None else hybrid
    rerank = config.RERANK if rerank is None else rerank

    # Short-circuit empty/whitespace input BEFORE touching embeddings: an empty query
    # has no meaningful vector and would waste an API call (and could throw).
    if not query or not query.strip():
        logger.info("Empty query received; returning no results without embedding.")
        return []

    if index is None:
        index = load_index()

    docs_and_scores = index.similarity_search_with_score(query, k=index.index.ntotal)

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

    chunks.sort(key=lambda c: c.score, reverse=True)
    relevant = [c for c in chunks if c.score >= threshold]
    if hybrid and relevant:
        relevant = _fuse_with_keywords(query, chunks, threshold, k)
    if rerank:
        cut = config.RERANK_CANDIDATES
        relevant = rerank_chunks(query, relevant[:cut]) + relevant[cut:]

    domains = _named_domains(query)
    if len(domains) >= 2:
        chosen = {
            id(chunk)
            for domain in domains
            for chunk in _take_diverse(
                [c for c in relevant if c.document_type == domain], k
            )
        }
        kept = [c for c in relevant if id(c) in chosen]
    else:
        kept = _take_diverse(relevant, k)

    # Never log the raw query at INFO: it may carry PII (CLAUDE.md Section 8). Length
    # is enough to reason about behaviour.
    logger.info(
        "Retrieval: query_len=%d k=%d threshold=%.3f relevant=%d kept=%d domains=%s",
        len(query),
        k,
        threshold,
        len(relevant),
        len(kept),
        domains,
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
