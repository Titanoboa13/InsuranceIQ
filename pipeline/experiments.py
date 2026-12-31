"""Module 3 — Retrieval experiments: which search settings find the expected articles?

Compares settings by retrieval alone, without generating answers: that isolates the effect of
a setting, needs no LLM quota, and gives the same result every time. Each question is
embedded once and the vector is kept on disk, so trying another setting costs nothing.

How to use it without fooling yourself: choose settings on the "tuning" questions, then run
the "test" questions once, to report how the chosen setting does on unseen questions.

    python -m pipeline.experiments                  # compare on the tuning questions
    python -m pipeline.experiments --split test     # the final check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from pipeline import config
from pipeline.context_builder import build_context
from pipeline.embeddings import get_embeddings
from pipeline.evaluator import (
    RESULTS_DIR,
    SPLITS,
    EvalItem,
    compute_retrieval_recall,
    load_ground_truth,
)
from pipeline.retriever import load_index, retrieve

logger = logging.getLogger(__name__)

VECTOR_CACHE_PATH: Path = RESULTS_DIR / "query_vectors.json"

# The settings around the current defaults.
_TOP_K = (5, 8, 10)
_THRESHOLDS = (0.60, 0.65, 0.70)


class CachedQueryEmbeddings(Embeddings):
    """Embeds each question once per embedding model and remembers the vector on disk."""

    def __init__(self, inner: Embeddings | None = None, path: Path = VECTOR_CACHE_PATH) -> None:
        self._inner = inner
        self._path = path
        self._vectors: dict[str, list[float]] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        )

    def embed_query(self, text: str) -> list[float]:
        """Return the vector of a question, calling the provider only the first time."""
        source = f"{config.GEMINI_EMBEDDING_MODEL}\n{config.EMBEDDING_DIMENSIONS}\n{text}"
        key = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if key not in self._vectors:
            self._inner = self._inner or get_embeddings()
            self._vectors[key] = self._inner.embed_query(text)
            # Saved after every question: an exhausted quota must not cost the earlier ones.
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._vectors), encoding="utf-8")
        return self._vectors[key]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Not supported: experiments only read an existing index."""
        raise NotImplementedError("Build the index with `python -m pipeline.ingest`.")


@dataclass(frozen=True)
class Outcome:
    """How one combination of settings did on a set of questions.

    Attributes:
        recall: Mean share of the expected articles that reached the context.
        complete: Share of questions for which every expected article did.
        blocked: Share of off-topic questions rejected before any LLM call.
        context_tokens: Mean (estimated) size of the context, which drives the cost.
        missed: Ids of the questions with a missing article.
    """

    hybrid: bool
    k: int
    threshold: float
    recall: float
    complete: float
    blocked: float
    context_tokens: float
    missed: tuple[int, ...]


def _mean(values: Iterable[float]) -> float:
    """Mean, or 0.0 for no values."""
    numbers = list(values)
    return sum(numbers) / len(numbers) if numbers else 0.0


def measure(
    items: list[EvalItem], index: FAISS, hybrid: bool, k: int, threshold: float
) -> Outcome:
    """Run retrieval for every question under one combination of settings."""
    recalls: dict[int, float] = {}
    blocked: list[float] = []
    context_sizes: list[int] = []
    for item in items:
        bundle = build_context(retrieve(item.question, k, threshold, index, hybrid))
        if item.should_refuse:
            blocked.append(float(not bundle.sources))
            continue
        # Scored after the token budget: an article cut there cannot be cited either.
        found = [f"{s['document_type']} {s['article_id']}" for s in bundle.sources]
        recalls[item.id] = compute_retrieval_recall(item.expected_articles, found) or 0.0
        context_sizes.append(len(bundle.context_text) // 4)
    return Outcome(
        hybrid=hybrid,
        k=k,
        threshold=threshold,
        recall=_mean(recalls.values()),
        complete=_mean(float(recall == 1) for recall in recalls.values()),
        blocked=_mean(blocked),
        context_tokens=_mean(context_sizes),
        missed=tuple(id_ for id_, recall in recalls.items() if recall < 1),
    )


def format_table(outcomes: list[Outcome]) -> str:
    """Render the outcomes as a Markdown table, ready for the README."""
    lines = [
        "| Search | k | Threshold | Recall | All articles found | Off-topic blocked "
        "| Context tokens | Missed questions |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for o in outcomes:
        lines.append(
            f"| {'hybrid' if o.hybrid else 'vector'} | {o.k} | {o.threshold:.2f} "
            f"| {o.recall:.3f} | {o.complete:.0%} | {o.blocked:.0%} | {o.context_tokens:.0f} "
            f"| {', '.join(map(str, o.missed)) or '–'} |"
        )
    return "\n".join(lines)


def run(split: str) -> list[Outcome]:
    """Measure the settings on one split.

    The tuning split tries every combination; the test split only the configured k and
    threshold, because trying many there would turn it into a second tuning set.
    """
    items = [item for item in load_ground_truth() if item.split == split]
    index = load_index(CachedQueryEmbeddings())
    if split == "test":
        settings = [(config.RETRIEVAL_TOP_K, config.SIMILARITY_THRESHOLD)]
    else:
        settings = list(product(_TOP_K, _THRESHOLDS))
    return [
        measure(items, index, hybrid, k, threshold)
        for hybrid in (False, True)
        for k, threshold in settings
    ]


def _main() -> None:
    """CLI entrypoint. The first run embeds each question once (live API)."""
    parser = argparse.ArgumentParser(description="Compare retrieval settings.")
    parser.add_argument("--split", choices=SPLITS, default="tuning")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    print(format_table(run(args.split)))


if __name__ == "__main__":
    _main()
