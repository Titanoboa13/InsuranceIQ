"""Unit tests for keyword (BM25) search and its fusion with vector search: offline."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from pipeline.keyword_search import Bm25Index
from pipeline.retriever import retrieve
from pipeline.vector_store import build_store


def test_suffixes_case_and_diacritics_do_not_prevent_a_match() -> None:
    scores = Bm25Index(["SİGORTACININ yükümlülüğü", "başka bir konu"]).scores("sigortacıya")

    assert scores[0] > 0
    assert scores[1] == 0


def test_rare_word_counts_more_than_a_common_one() -> None:
    texts = ["araç zararı kemirgen", "araç zararı deprem", "araç zararı sel"]

    scores = Bm25Index(texts).scores("araç kemirgen")

    assert scores[0] > scores[1] == scores[2] > 0


def test_shorter_text_wins_at_equal_word_count() -> None:
    scores = Bm25Index(["deprem", "deprem " + "uzun metin " * 20]).scores("deprem")

    assert scores[0] > scores[1]


@pytest.mark.parametrize("texts", [[], [""]])
def test_empty_corpus_and_empty_query(texts) -> None:
    assert Bm25Index(texts).scores("deprem") == [0] * len(texts)
    assert Bm25Index(["deprem"]).scores("") == [0]


class _Angles(Embeddings):
    """Vectors chosen so that cosine to the query is the number in front of each text."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        cosines = [float(text.split()[0]) for text in texts]
        return [[c, (1 - c * c) ** 0.5] for c in cosines]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


def _index(*texts: str):
    documents = [
        Document(text, metadata={"document_type": "Kasko", "article_id": f"A.{n}", "title": ""})
        for n, text in enumerate(texts, start=1)
    ]
    return build_store(documents, _Angles())


def _ids(chunks) -> list[str]:
    return [chunk.article_id for chunk in chunks]


def test_keyword_match_below_the_threshold_is_found_only_in_hybrid_mode() -> None:
    index = _index("0.90 genel hüküm", "0.80 genel hüküm", "0.50 kemirgen zararı")

    vector_only = retrieve("kemirgen", threshold=0.65, index=index, hybrid=False)
    hybrid = retrieve("kemirgen", threshold=0.65, index=index, hybrid=True)

    assert _ids(vector_only) == ["A.1", "A.2"]
    # Third by vector and first by keyword beats first by vector alone.
    assert _ids(hybrid) == ["A.3", "A.1", "A.2"]


def test_hybrid_still_returns_nothing_when_no_chunk_is_similar_enough() -> None:
    index = _index("0.60 kemirgen zararı", "0.50 genel hüküm")

    assert retrieve("kemirgen fiyatları", threshold=0.65, index=index, hybrid=True) == []


def test_hybrid_is_off_by_default() -> None:
    index = _index("0.90 genel hüküm", "0.50 kemirgen zararı")

    assert _ids(retrieve("kemirgen", threshold=0.65, index=index)) == ["A.1"]
