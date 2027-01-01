"""Module 3 — Retrieval experiments: which search settings find the expected articles?

Compares settings by retrieval alone, without generating answers: that isolates the effect of
a setting, needs no LLM quota (except ``--rerank``), and gives the same result every time. Vectors come from the
cache (:mod:`pipeline.embedding_cache`), so trying another search setting costs nothing and
another chunking rule costs only the chunks it changes.

How to use it without fooling yourself: choose settings on the "tuning" questions, then run
the "test" questions once, to report how the chosen setting does on unseen questions.

    python -m pipeline.experiments                  # compare on the tuning questions
    python -m pipeline.experiments --chunking       # compare ways to split long articles
    python -m pipeline.experiments --rerank         # with and without LLM reranking
    python -m pipeline.experiments --split test     # the final check
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import product

from langchain_community.vectorstores import FAISS

from pipeline import config
from pipeline.context_builder import build_context
from pipeline.embedding_cache import CachedEmbeddings
from pipeline.evaluator import (
    SPLITS,
    EvalItem,
    RequestPacer,
    compute_retrieval_recall,
    load_ground_truth,
)
from pipeline.ingest import build_chunks_from_pdfs, build_faiss_index
from pipeline.retriever import retrieve

logger = logging.getLogger(__name__)

# The settings around the current defaults.
_TOP_K = (5, 8, 10)
_THRESHOLDS = (0.60, 0.65, 0.70)

# Reranking is compared at small k: where the right articles are already among the chunks kept,
# their order cannot matter.
_RERANK_TOP_K = (3, 5)

# Ways to split an oversized article: (chunk size, overlap, cut at sentence ends).
_CHUNKINGS = ((1000, 150, False), (1000, 150, True), (1500, 200, False), (1500, 200, True))


@dataclass(frozen=True)
class Outcome:
    """How one combination of settings did on a set of questions.

    Attributes:
        recall: Mean share of the expected articles that reached the context.
        complete: Share of questions for which every expected article did.
        evidence: Mean share of the sentences the expected answers rest on that reached the
            context whole. Stricter than recall: of a long article, the wrong slices may be
            retrieved, and then the article is "found" but the answer is not in the prompt.
        blocked: Share of off-topic questions rejected before any LLM call.
        context_tokens: Mean (estimated) size of the context, which drives the cost.
        missed: Ids of the questions with a missing article.
        missed_evidence: Ids of the questions with a missing sentence.
    """

    hybrid: bool
    k: int
    threshold: float
    recall: float
    complete: float
    evidence: float
    blocked: float
    context_tokens: float
    missed: tuple[int, ...]
    missed_evidence: tuple[int, ...]


def _squeeze(text: str) -> str:
    """Drop all whitespace, so line breaks in the PDF never decide a match."""
    return re.sub(r"\s+", "", text)


def _mean(values: Iterable[float]) -> float:
    """Mean, or 0.0 for no values."""
    numbers = list(values)
    return sum(numbers) / len(numbers) if numbers else 0.0


def measure(
    items: list[EvalItem],
    index: FAISS,
    hybrid: bool,
    k: int,
    threshold: float,
    rerank: bool = False,
    wait_for_quota: Callable[[], None] = lambda: None,
) -> Outcome:
    """Run retrieval for every question under one combination of settings."""
    recalls: dict[int, float] = {}
    evidence: dict[int, float] = {}
    blocked: list[float] = []
    context_sizes: list[int] = []
    for item in items:
        if rerank:
            wait_for_quota()
        bundle = build_context(retrieve(item.question, k, threshold, index, hybrid, rerank))
        if item.should_refuse:
            blocked.append(float(not bundle.sources))
            continue
        # Scored after the token budget: an article cut there cannot be cited either.
        found = [f"{s['document_type']} {s['article_id']}" for s in bundle.sources]
        recalls[item.id] = compute_retrieval_recall(item.expected_articles, found) or 0.0
        if item.evidence:
            context = _squeeze(bundle.context_text)
            evidence[item.id] = _mean(
                float(_squeeze(quote) in context) for quote in item.evidence.values()
            )
        context_sizes.append(len(bundle.context_text) // 4)
    return Outcome(
        hybrid=hybrid,
        k=k,
        threshold=threshold,
        recall=_mean(recalls.values()),
        complete=_mean(float(recall == 1) for recall in recalls.values()),
        evidence=_mean(evidence.values()),
        blocked=_mean(blocked),
        context_tokens=_mean(context_sizes),
        missed=tuple(id_ for id_, recall in recalls.items() if recall < 1),
        missed_evidence=tuple(id_ for id_, share in evidence.items() if share < 1),
    )


def format_table(outcomes: list[Outcome], labels: list[str] | None = None) -> str:
    """Render the outcomes as a Markdown table, ready for the README.

    Args:
        outcomes: One per row.
        labels: First column of each row; defaults to the kind of search.
    """
    labels = labels or ["hybrid" if o.hybrid else "vector" for o in outcomes]
    lines = [
        "| Setting | k | Threshold | Recall | All articles found | Evidence in context "
        "| Off-topic blocked | Context tokens | Missed articles | Missed evidence |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, o in zip(labels, outcomes):
        lines.append(
            f"| {label} | {o.k} | {o.threshold:.2f} | {o.recall:.3f} | {o.complete:.0%} "
            f"| {o.evidence:.3f} | {o.blocked:.0%} | {o.context_tokens:.0f} "
            f"| {', '.join(map(str, o.missed)) or '–'} "
            f"| {', '.join(map(str, o.missed_evidence)) or '–'} |"
        )
    return "\n".join(lines)


def _items(split: str) -> list[EvalItem]:
    return [item for item in load_ground_truth() if item.split == split]


def _current_index(embeddings: CachedEmbeddings | None = None) -> FAISS:
    """Index the PDFs with the current chunking settings, in memory."""
    return build_faiss_index(build_chunks_from_pdfs(), embeddings or CachedEmbeddings())


def run(split: str) -> list[Outcome]:
    """Measure the search settings on one split.

    The tuning split tries every combination; the test split only the configured k and
    threshold, because trying many there would turn it into a second tuning set.
    """
    items = _items(split)
    index = _current_index()
    if split == "test":
        settings = [(config.RETRIEVAL_TOP_K, config.SIMILARITY_THRESHOLD)]
    else:
        settings = list(product(_TOP_K, _THRESHOLDS))
    return [
        measure(items, index, hybrid, k, threshold)
        for hybrid in (False, True)
        for k, threshold in settings
    ]


@contextmanager
def _chunking(size: int, overlap: int, at_sentences: bool) -> Iterator[None]:
    """Temporarily change how ingestion splits oversized articles."""
    names = ("CHUNK_SIZE", "CHUNK_OVERLAP", "SPLIT_AT_SENTENCES")
    before = [getattr(config, name) for name in names]
    try:
        for name, value in zip(names, (size, overlap, at_sentences)):
            setattr(config, name, value)
        yield
    finally:
        for name, value in zip(names, before):
            setattr(config, name, value)


def run_chunking(split: str) -> tuple[list[Outcome], list[str]]:
    """Measure the ways to split long articles, with the configured search settings."""
    items = _items(split)
    outcomes: list[Outcome] = []
    labels: list[str] = []
    embeddings = CachedEmbeddings()  # shared, so the rate limit holds across the indexes
    for size, overlap, at_sentences in _CHUNKINGS:
        with _chunking(size, overlap, at_sentences):
            index = _current_index(embeddings)
        outcomes.append(
            measure(
                items,
                index,
                config.HYBRID_SEARCH,
                config.RETRIEVAL_TOP_K,
                config.SIMILARITY_THRESHOLD,
            )
        )
        labels.append(f"{size} chars, cut at {'sentences' if at_sentences else 'words'}")
    return outcomes, labels


def run_rerank(split: str) -> tuple[list[Outcome], list[str]]:
    """Measure the configured search with and without LLM reranking (one call per question)."""
    items = _items(split)
    index = _current_index()
    pacer = RequestPacer(config.GENERATION_REQUESTS_PER_MINUTE)
    outcomes = [
        measure(
            items,
            index,
            config.HYBRID_SEARCH,
            k,
            config.SIMILARITY_THRESHOLD,
            rerank,
            pacer.wait,
        )
        for k in _RERANK_TOP_K
        for rerank in (False, True)
    ]
    return outcomes, ["search only", "search + reranking"] * len(_RERANK_TOP_K)


def _main() -> None:
    """CLI entrypoint. Texts that are not in the cache yet are embedded (live API)."""
    parser = argparse.ArgumentParser(description="Compare retrieval settings.")
    parser.add_argument("--split", choices=SPLITS, default="tuning")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rerank",
        action="store_true",
        help="Compare the configured search with and without LLM reranking (live LLM calls).",
    )
    mode.add_argument(
        "--chunking",
        action="store_true",
        help="Compare ways to split long articles instead of search settings.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("pipeline.embedding_cache").setLevel(logging.INFO)
    if args.chunking:
        print(format_table(*run_chunking(args.split)))
    elif args.rerank:
        print(format_table(*run_rerank(args.split)))
    else:
        print(format_table(run(args.split)))


if __name__ == "__main__":
    _main()
