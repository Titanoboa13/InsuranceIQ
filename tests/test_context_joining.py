"""Tests for joining the slices of one article into readable context (offline)."""

from __future__ import annotations

import re

from langchain_core.documents import Document

from pipeline import config
from pipeline.context_builder import build_context
from pipeline.ingest import chunk_by_articles
from pipeline.retriever import RetrievedChunk

_CONDITION = (
    "Aşağıdaki hallerin neden olduğu zararlar teminat dışındadır. Bununla birlikte bu "
    "hallerin yol açtığı yangının sigortalı mallarda doğrudan neden olacağı maddi zararlar "
    "ek sözleşme olmasa da teminat kapsamı içindedir."
)


def _hit(document: Document, score: float) -> RetrievedChunk:
    meta = document.metadata
    return RetrievedChunk(
        document.page_content, score, meta["document_type"], meta["article_id"], meta["title"], meta
    )


def _slices(text: str) -> list[Document]:
    chunks = chunk_by_articles(text, "konut", "Konut")
    assert len(chunks) >= 3
    return chunks


def _article() -> list[Document]:
    filler = " ".join(f"Dolgu cümlesi numara {i}." for i in range(28))
    items = " ".join(f"2.{i}- Hal numara {i}" for i in range(1, 90))
    return _slices(f"A.3- Ek Sözleşme\n{filler} {_CONDITION} {items}\n")


def test_sentence_cut_by_chunking_is_whole_again_even_if_the_second_half_ranks_first() -> None:
    first, second, *_ = _article()
    assert _CONDITION not in first.page_content or _CONDITION not in second.page_content

    text = build_context([_hit(second, 0.9), _hit(first, 0.8)]).context_text

    assert text.count(_CONDITION) == 1
    assert text.index("Dolgu cümlesi numara 0.") < text.index(_CONDITION) < text.index("2.1-")


def test_gap_between_slices_is_marked() -> None:
    first, _, third, *_ = _article()

    text = build_context([_hit(first, 0.9), _hit(third, 0.8)]).context_text

    assert f"{first.page_content}\n[…]\n{third.page_content}" in text


def test_repeated_heading_is_dropped_between_neighbours() -> None:
    items = "\n".join(f"{i}- Su borularının patlaması sonucu oluşan zararlar," for i in range(60))
    chunks = _slices(f"C.11- Özel Şartlar\nDahili Su Klozu\n{items}\n")
    water = [c for c in chunks if c.metadata.get("clause")]

    text = build_context([_hit(c, 0.9 - i / 10) for i, c in enumerate(water)]).context_text

    assert "(devamı)" not in text
    assert re.findall(r"(\d+)- Su", text) == [str(i) for i in range(60)]
    assert len(water[0].page_content) <= config.CHUNK_SIZE
