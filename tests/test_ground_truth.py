"""Checks on the evaluation dataset itself: its errors would otherwise become "results"."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import pytest

from pipeline import config
from pipeline.evaluator import CATEGORIES, SPLITS, EvalItem, load_ground_truth
from pipeline.ingest import build_chunks_from_pdfs
from pipeline.text_utils import CONTINUATION_SUFFIX

ITEMS = load_ground_truth()


def _squeeze(text: str) -> str:
    """Drop all whitespace, so line breaks in the PDF never decide a match."""
    return re.sub(r"\s+", "", text)


@pytest.fixture(scope="module")
def articles() -> dict[str, str]:
    """The text of every article, by citation label (needs the PDFs)."""
    if not any(config.RAW_PDFS_PATH.glob("*.pdf")):
        pytest.skip("the source PDFs are not part of the repository")
    texts: dict[str, str] = defaultdict(str)
    for chunk in build_chunks_from_pdfs():
        label = f"{chunk.metadata['document_type']} {chunk.metadata['article_id']}"
        heading, _, body = chunk.page_content.partition("\n")
        continued = heading.endswith(CONTINUATION_SUFFIX)
        texts[label] += _squeeze(body if continued else chunk.page_content) + "\n"
    return texts


def test_ids_and_questions_are_unique() -> None:
    assert max(Counter(item.id for item in ITEMS).values()) == 1
    assert max(Counter(item.question for item in ITEMS).values()) == 1


@pytest.mark.parametrize("item", ITEMS, ids=lambda item: str(item.id))
def test_item_is_consistent(item: EvalItem) -> None:
    assert item.category in CATEGORIES and item.split in SPLITS
    assert item.should_refuse == (item.category == "out_of_scope")
    assert item.should_refuse == (not item.expected_articles)
    assert set(item.evidence) <= set(item.expected_articles)


def test_both_splits_cover_every_category() -> None:
    for split in SPLITS:
        assert {item.category for item in ITEMS if item.split == split} == set(CATEGORIES)


@pytest.mark.parametrize("item", ITEMS, ids=lambda item: str(item.id))
def test_evidence_is_quoted_from_the_expected_article(item: EvalItem, articles) -> None:
    for label in item.expected_articles:
        assert label in articles
    for label, quote in item.evidence.items():
        assert _squeeze(quote) in articles[label]
