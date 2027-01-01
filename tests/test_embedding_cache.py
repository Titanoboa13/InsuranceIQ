"""Unit tests for the embedding cache: offline, with a counting fake provider."""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings

from pipeline import config, embedding_cache
from pipeline.embedding_cache import CachedEmbeddings


class _Provider(Embeddings):
    """Embeds a text as its length and records every text it was asked for."""

    def __init__(self, fail_after: int | None = None) -> None:
        self.asked: list[str] = []
        self._fail_after = fail_after

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._fail_after is not None and len(self.asked) >= self._fail_after:
            raise RuntimeError("429")
        self.asked += texts
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.asked.append(text)
        return [float(len(text)), 2.0]


@pytest.fixture
def path(tmp_path):
    return tmp_path / "new folder" / "cache.sqlite3"


def test_texts_are_embedded_once_even_across_processes(path) -> None:
    provider = _Provider()
    assert CachedEmbeddings(provider, path).embed_query("soru") == [4.0, 2.0]
    assert CachedEmbeddings(provider, path).embed_query("soru") == [4.0, 2.0]
    assert CachedEmbeddings(provider, path).embed_documents(["a", "bb", "a"]) == [
        [1.0, 1.0],
        [2.0, 1.0],
        [1.0, 1.0],
    ]
    CachedEmbeddings(provider, path).embed_documents(["bb", "ccc"])

    assert provider.asked == ["soru", "a", "bb", "ccc"]


def test_question_and_document_vectors_are_kept_apart(path) -> None:
    cache = CachedEmbeddings(_Provider(), path)

    assert cache.embed_query("aynı") != cache.embed_documents(["aynı"])[0]


def test_another_embedding_model_does_not_reuse_the_vector(path, monkeypatch) -> None:
    provider = _Provider()
    cache = CachedEmbeddings(provider, path)
    cache.embed_query("soru")

    monkeypatch.setattr(config, "GEMINI_EMBEDDING_MODEL", "other")
    cache.embed_query("soru")

    assert len(provider.asked) == 2


def test_batches_before_an_exhausted_quota_are_kept(path, mocker, monkeypatch) -> None:
    monkeypatch.setattr(config, "EMBEDDING_TEXTS_PER_MINUTE", 2)
    mocker.patch.object(embedding_cache.time, "sleep")
    with pytest.raises(RuntimeError):
        CachedEmbeddings(_Provider(fail_after=2), path).embed_documents(["a", "b", "c"])

    provider = _Provider()
    CachedEmbeddings(provider, path).embed_documents(["a", "b", "c"])

    assert provider.asked == ["c"]


def test_cached_run_needs_no_provider(path, mocker) -> None:
    CachedEmbeddings(_Provider(), path).embed_documents(["a"])
    build = mocker.patch.object(embedding_cache, "get_embeddings")

    CachedEmbeddings(path=path).embed_documents(["a"])

    build.assert_not_called()


def test_rate_limit_also_holds_between_calls(path, mocker) -> None:
    sleep = mocker.patch.object(embedding_cache.time, "sleep")
    cache = CachedEmbeddings(_Provider(), path)

    cache.embed_documents(["a"])
    cache.embed_documents(["a"])  # cached: nothing to wait for
    sleep.assert_not_called()
    cache.embed_documents(["b"])

    sleep.assert_called_once()


def test_long_texts_are_batched_by_tokens(path, mocker, monkeypatch) -> None:
    monkeypatch.setattr(config, "EMBEDDING_TOKENS_PER_MINUTE", 10)
    mocker.patch.object(embedding_cache.time, "sleep")
    provider = _Provider()
    embed = mocker.spy(provider, "embed_documents")

    # About 5 tokens each, except the last, which exceeds the quota alone but must still go.
    CachedEmbeddings(provider, path).embed_documents(["a" * 10, "b" * 10, "c" * 10, "d" * 40])

    assert [len(call.args[0]) for call in embed.call_args_list] == [2, 1, 1]
