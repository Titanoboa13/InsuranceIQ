"""Module 2 — Keyword search (BM25), the lexical half of hybrid retrieval.

Vector search finds text with a similar meaning but can rank an exact term ("kemirgen",
"halefiyet") below loosely related text. BM25 does the reverse: it rewards rare words that
the question and an article share.

Implemented here rather than with a package: it is one formula, and the Turkish handling,
which decides its quality, would have to be written anyway. Pure and offline (ADR-4).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from pipeline import config
from pipeline.text_utils import turkish_fold

_WORD_RE = re.compile(r"\w+")

# The usual BM25 constants: how fast repeated words stop adding score, and how strongly long
# texts are penalised.
_K1 = 1.5
_B = 0.75


def tokenize(text: str) -> list[str]:
    """Split text into folded words, each cut to ``KEYWORD_PREFIX_CHARS`` characters."""
    return [word[: config.KEYWORD_PREFIX_CHARS] for word in _WORD_RE.findall(turkish_fold(text))]


class Bm25Index:
    """Scores a fixed list of texts against a query."""

    def __init__(self, texts: list[str]) -> None:
        self._counts = [Counter(tokenize(text)) for text in texts]
        self._lengths = [sum(counts.values()) for counts in self._counts]
        self._mean_length = sum(self._lengths) / len(texts) if texts else 0.0
        self._document_frequency = Counter(term for counts in self._counts for term in counts)

    def _idf(self, term: str) -> float:
        """Weight of a term: high if few texts contain it, never negative."""
        found_in = self._document_frequency[term]
        return math.log(1 + (len(self._counts) - found_in + 0.5) / (found_in + 0.5))

    def scores(self, query: str) -> list[float]:
        """Return one BM25 score per text, in input order (0 = no word in common)."""
        weights = {term: self._idf(term) for term in set(tokenize(query))}
        return [
            sum(
                weight * counts[term] * (_K1 + 1)
                / (counts[term] + _K1 * (1 - _B + _B * length / self._mean_length))
                for term, weight in weights.items()
                if term in counts
            )
            for counts, length in zip(self._counts, self._lengths)
        ]
