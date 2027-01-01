"""Unit tests for LLM reranking: offline, with a mocked model."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from pipeline import config, generator
from pipeline.reranker import parse_order
from pipeline.retriever import retrieve
from pipeline.vector_store import build_store


class _Angles(Embeddings):
    """Vectors chosen so that cosine to the query is the number in front of each text."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        cosines = [float(text.split()[0]) for text in texts]
        return [[c, (1 - c * c) ** 0.5] for c in cosines]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


@pytest.fixture
def index():
    return build_store(
        [
            Document(text, metadata={"document_type": "Kasko", "article_id": name, "title": ""})
            for name, text in (("A.1", "0.9 a"), ("A.2", "0.8 b"), ("A.3", "0.7 c"))
        ],
        _Angles(),
    )


@pytest.fixture
def model(mocker):
    return mocker.patch.object(generator, "get_generation_model").return_value


def _ids(chunks) -> list[str]:
    return [chunk.article_id for chunk in chunks]


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("3, 1", [2, 0, 1]),
        ("[2], [2], [9], [0]", [1, 0, 2]),
        ("", [0, 1, 2]),
        ("Hiçbiri uygun değil.", [0, 1, 2]),
    ],
)
def test_reply_always_becomes_a_complete_order(reply, expected) -> None:
    assert parse_order(reply, 3) == expected


def test_model_decides_which_chunks_make_the_cut(index, model) -> None:
    model.invoke.return_value = AIMessage("3, 2, 1")

    chunks = retrieve("soru", k=2, threshold=0.5, index=index, hybrid=False, rerank=True)

    assert _ids(chunks) == ["A.3", "A.2"]


def test_only_the_best_candidates_are_sent(index, model, monkeypatch) -> None:
    monkeypatch.setattr(config, "RERANK_CANDIDATES", 2)
    model.invoke.return_value = AIMessage("2, 1")

    chunks = retrieve("soru", k=3, threshold=0.5, index=index, hybrid=False, rerank=True)

    assert _ids(chunks) == ["A.2", "A.1", "A.3"]
    assert "0.7 c" not in model.invoke.call_args.args[0][1].content


def test_failed_reranking_keeps_the_search_order(index, model) -> None:
    model.invoke.side_effect = RuntimeError("429")

    chunks = retrieve("soru", k=2, threshold=0.5, index=index, hybrid=False, rerank=True)

    assert _ids(chunks) == ["A.1", "A.2"]


def test_no_model_call_by_default_or_without_candidates(index, model) -> None:
    retrieve("soru", threshold=0.5, index=index, hybrid=False)
    retrieve("soru", threshold=0.95, index=index, hybrid=False, rerank=True)

    model.invoke.assert_not_called()
