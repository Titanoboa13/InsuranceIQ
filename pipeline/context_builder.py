"""Module 2 — Context Builder (CLAUDE.md Section 5).

Responsibility: assemble retrieved chunks into a structured, token-budgeted prompt
context with explicit, citable source labels. This is a deliberate ordering /
formatting step — NOT a raw dump — so the generator can attribute its answer to the
exact article it relied on (ADR-2), and so cost/latency stay bounded (token budget).

This stage is PURE and OFFLINE: it only transforms :class:`RetrievedChunk` objects
into a string + a citation list. No Gemini, no embeddings, no FAISS, no network —
which keeps it trivially unit-testable (ADR-4) and side-effect-free.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from pipeline import config
from pipeline.retriever import RetrievedChunk
from pipeline.text_utils import append_slice

logger = logging.getLogger(__name__)

# Rough chars-per-token ratio for a dependency-free token *estimate*. This is NOT a
# real tokenizer: ~4 chars/token is a widely used heuristic for mixed text. We only
# need it to keep context cost bounded, not to be exact, so we avoid pulling in a
# tokenizer dependency just to count budget (CLAUDE.md Section 10: no heavy deps).
_CHARS_PER_TOKEN = 4

# Shown between slices that are not neighbours, so the model does not read across the gap.
_GAP_MARK = "[…]"


@dataclass
class ContextBundle:
    """The built prompt context plus the citation metadata the generator needs.

    Attributes:
        context_text: The formatted, source-labeled context block for the prompt.
            Empty string when there are no chunks — a valid signal that the
            generator should refuse rather than fabricate (ADR-3).
        sources: Ordered citation list, one dict per distinct admitted article:
            ``{document_type, article_id, title}``. Index-aligned with the
            ``[Kaynak N]`` labels in ``context_text`` so ``sources[N-1]`` is exactly
            the article cited as ``[Kaynak N]``.
        used_chunk_count: How many chunks actually fit within the token budget.
        truncated: True if at least one retrieved chunk was dropped to honour the
            token budget — lets callers surface "answer based on partial context".
    """

    context_text: str
    sources: list[dict] = field(default_factory=list)
    used_chunk_count: int = 0
    truncated: bool = False


def _estimate_tokens(text: str) -> int:
    """Approximate the token count of ``text`` without a real tokenizer.

    Why an estimate: we only need a cheap, deterministic budget guard, and pulling in
    a model-specific tokenizer would add a heavy dependency for marginal accuracy. The
    ~4-chars-per-token heuristic over-/under-counts a little but is stable and good
    enough to cap context size.
    """
    return len(text) // _CHARS_PER_TOKEN


def _article_header(document_type: str, article_id: str, title: str, index: int) -> str:
    """Build the per-article header line, e.g. ``[Kaynak 1 | Kasko A.1 — Title]``.

    Why ONE numbered ``Kaynak`` (Turkish for "source") label per *article* rather than
    per chunk: the downstream citation list is one entry per article, so aligning the
    label numbering to articles keeps ``[Kaynak N]`` ↔ ``sources[N-1]`` a strict 1:1
    map. Per-chunk numbering diverged from the deduplicated source list and produced
    unresolvable "(Kaynak N)" citations in live answers. Title is omitted when empty to
    avoid a dangling em-dash.
    """
    article = f"{document_type} {article_id}".strip()
    descriptor = f"{article} — {title}" if title else article
    return f"[Kaynak {index} | {descriptor}]"


def _join_slices(chunks: list[RetrievedChunk]) -> str:
    """Join one article's chunks in document order, restoring sentences cut by chunking.

    In score order, a slice that starts mid-sentence can state the opposite of the law: a
    slice of Konut A.3 opens with "... are covered even without an additional agreement"
    and lists floods, while the condition (only fire caused by the flood) ends the slice
    before it. Clauses are kept apart, in the order their best chunk ranked.
    """
    by_clause: dict[str | None, list[RetrievedChunk]] = {}
    for chunk in chunks:
        by_clause.setdefault(chunk.metadata.get("clause"), []).append(chunk)

    texts: list[str] = []
    for group in by_clause.values():
        group.sort(key=lambda c: c.metadata.get("part", 0))
        text = group[0].text
        for previous, current in zip(group, group[1:]):
            step = current.metadata.get("part", 0) - previous.metadata.get("part", 0)
            if step == 1:
                text = append_slice(text, current.text)
            elif step > 1:
                text = f"{text}\n{_GAP_MARK}\n{current.text}"
            else:  # no slice numbers to go by
                text = f"{text}\n{current.text}"
        texts.append(text)
    return "\n".join(texts)


def build_context(
    chunks: list[RetrievedChunk], max_tokens: int | None = None
) -> ContextBundle:
    """Assemble ranked chunks into a structured, token-budgeted, article-numbered bundle.

    Two-pass design. First we ADMIT chunks in descending-score order under the token
    budget (always keeping the top chunk so context is never empty). Then we GROUP the
    admitted chunks by ``(document_type, article_id)`` in first-seen order and emit one
    ``[Kaynak N]`` block per unique article, joining an article's chunks in document order
    under its single header (see :func:`_join_slices`). ``sources[N-1]`` therefore corresponds exactly to
    ``[Kaynak N]`` — the alignment the generator and guardrails rely on (ADR-2).

    Args:
        chunks: Retrieved chunks, ideally already sorted best-first. Sorted defensively
            here by descending score so ordering is guaranteed regardless of caller.
        max_tokens: Budget for the assembled context. Defaults to
            ``MAX_CONTEXT_TOKENS``.

    Returns:
        A :class:`ContextBundle`. For empty input, an empty bundle (the generator will
        refuse) — never raises on no chunks.
    """
    max_tokens = config.MAX_CONTEXT_TOKENS if max_tokens is None else max_tokens

    if not chunks:
        logger.info("Context build: 0 chunks in; empty context (generator will refuse).")
        return ContextBundle(context_text="", sources=[], used_chunk_count=0, truncated=False)

    ordered = sorted(chunks, key=lambda c: c.score, reverse=True)

    # Pass 1 — admit chunks under the budget. The per-article header is counted once
    # (when its article is first admitted); subsequent chunks of the same article cost
    # only their text. Budget logic otherwise unchanged: always keep the top chunk,
    # then stop as soon as the next chunk would overflow.
    admitted: list[RetrievedChunk] = []
    article_seen: set[tuple[str, str]] = set()
    running_tokens = 0

    for chunk in ordered:
        key = (chunk.document_type, chunk.article_id)
        header_cost = (
            _estimate_tokens(_article_header(chunk.document_type, chunk.article_id, chunk.title, 0))
            if key not in article_seen
            else 0
        )
        chunk_cost = _estimate_tokens(chunk.text) + header_cost

        if admitted and running_tokens + chunk_cost > max_tokens:
            break

        admitted.append(chunk)
        article_seen.add(key)
        running_tokens += chunk_cost

    # Pass 2 — group admitted chunks by article (first-seen order) and render one
    # [Kaynak N] block + one source entry per unique article, kept index-aligned.
    grouped: dict[tuple[str, str], list[RetrievedChunk]] = {}
    order: list[tuple[str, str]] = []
    for chunk in admitted:
        key = (chunk.document_type, chunk.article_id)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(chunk)

    blocks: list[str] = []
    sources: list[dict] = []
    for index, key in enumerate(order, start=1):
        article_chunks = grouped[key]
        first = article_chunks[0]
        header = _article_header(first.document_type, first.article_id, first.title, index)
        body = _join_slices(article_chunks)
        blocks.append(f"{header}\n{body}")
        sources.append(
            {
                "document_type": first.document_type,
                "article_id": first.article_id,
                "title": first.title,
            }
        )

    truncated = len(admitted) < len(ordered)
    context_text = "\n\n".join(blocks)

    logger.info(
        "Context build: chunks_in=%d used_chunks=%d sources=%d truncated=%s approx_tokens=%d",
        len(ordered),
        len(admitted),
        len(sources),
        truncated,
        running_tokens,
    )
    return ContextBundle(
        context_text=context_text,
        sources=sources,
        used_chunk_count=len(admitted),
        truncated=truncated,
    )
