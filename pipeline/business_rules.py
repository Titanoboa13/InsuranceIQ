"""Module 1 — machine-readable insurance rules (CLAUDE.md Section 5).

Responsibility: turn the article chunks into ``business_rules.json``, a list of the key
rules (coverage, exclusions, limitation periods, ...) that other programs can filter
without a vector search or an LLM.

The extraction is deterministic: an article is classified by its official heading, or by
its opening words if it has none. The rule text is copied verbatim
and never summarised, because a paraphrase of a legal rule is a different rule. Articles
that match no category are left out rather than guessed.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from pathlib import Path

from langchain_core.documents import Document

from pipeline.text_utils import append_slice, turkish_fold

logger = logging.getLogger(__name__)

# How much of an article is searched when it has no heading.
_OPENING_CHARS = 260

# Rule category → pattern on folded text (see ``turkish_fold``). The first match wins, so
# the narrower categories come first: "aksine sözleşme yoksa ... teminat dışında" is an
# exclusion that can be bought back, not an absolute one.
_CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (category, re.compile(pattern))
    for category, pattern in (
        ("optional_coverage", r"ek sozlesme ile teminat kapsamina dahil"),
        (
            "exclusion_unless_agreed",
            r"(aksine sozlesme yoksa|aksi kararlastirilmadigi takdirde).{0,200}teminati? disin",
        ),
        ("exclusion", r"teminat(i)? disi(nda)? kal"),
        ("limitation_period", r"zaman ?asimi"),
        ("deductible", r"^muafiyetler"),
        ("territory", r"cografi sinir"),
        ("policy_period", r"baslangici ve son"),
        ("claim_duties", r"rizikonun gerceklesmesi halinde (sigortali|sigorta ettiren|yapilacak)"),
        ("claim_payment", r"rizikonun gerceklesmesi halinde sigortacinin"
                          r"|(tazminatin|giderlerin|sigorta bedelinin) odenmesi$"),
        ("disclosure_duties", r"beyan yukumlulugu|ihbar yukumlulugu"
                              # A traffic heading that wraps before "ihbar yükümlülüğü".
                              r"|sigorta suresi icinde$"),
        ("premium", r"(prim|sigorta ucreti)[a-z]* (odenmesi\b|odeme borcu)"),
        ("coverage", r"^sigortanin (kapsami|konusu)|teminat turleri|^teminatlar"
                     r"|isbu sigorta, sigortalilarin"),
    )
)

# Turkish number words used for periods in the source documents.
_NUMBER_WORDS = {
    "bir": 1, "iki": 2, "uc": 3, "dort": 4, "bes": 5, "alti": 6, "yedi": 7, "sekiz": 8,
    "dokuz": 9, "on": 10, "onbes": 15, "on bes": 15, "yirmi": 20, "otuz": 30,
}
_UNITS = {"saat": "hour", "gun": "day", "is gunu": "business_day", "hafta": "week", "ay": "month",
          "yil": "year"}
_PERIOD_RE = re.compile(
    r"\b(\d{1,3}|on bes|" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\s+"
    r"(is gunu|saat|gun|hafta|ay|yil)(?=\b|l[iu]k|da|de|dan|den|lik|luk)"
)
# "saat 12.00'de" is a time of day and "1993 yılı" a date; neither is a period. Requiring
# the number BEFORE the unit, with at most three digits, already excludes both.


def _article_texts(chunks: Iterable[Document]) -> list[tuple[dict, str]]:
    """Reassemble the full text of every article and clause from its slices."""
    texts: list[tuple[dict, str]] = []
    previous_key: tuple | None = None
    for chunk in chunks:  # ingestion emits the slices of a unit one after another
        meta = chunk.metadata
        key = (meta["document"], meta["article_id"], meta.get("clause"))
        if key == previous_key and "part" in meta:
            first_meta, text = texts[-1]
            texts[-1] = (first_meta, append_slice(text, chunk.page_content))
        else:
            texts.append((meta, chunk.page_content))
        previous_key = key
    return texts


def classify(title: str, text: str) -> str | None:
    """Return the rule category of an article, or ``None`` if it is not a key rule.

    Only the heading is used where there is one, because the text of an article often
    mentions subjects it does not regulate. Without a heading the opening is searched.
    """
    subject = turkish_fold(title or " ".join(text.split())[:_OPENING_CHARS])
    for category, pattern in _CATEGORY_PATTERNS:
        if pattern.search(subject):
            return category
    return None


def extract_periods(text: str) -> list[dict]:
    """List the distinct periods ("iki yıl", "5 iş günü") a rule mentions, in order."""
    periods: list[dict] = []
    for match in _PERIOD_RE.finditer(turkish_fold(text)):
        number = match.group(1)
        value = int(number) if number.isdigit() else _NUMBER_WORDS[number]
        period = {"value": value, "unit": _UNITS[match.group(2)]}
        if period not in periods:
            periods.append(period)
    return periods


def build_rules(chunks: Iterable[Document]) -> list[dict]:
    """Build one rule record per key article or clause.

    Args:
        chunks: All chunks, in the order ingestion produced them.

    Returns:
        Records with ``citation`` (as used in answers), ``category``, ``title``,
        ``periods`` and the verbatim ``text``.
    """
    rules: list[dict] = []
    for meta, text in _article_texts(chunks):
        clause = meta.get("clause")
        category = "clause" if clause else classify(meta["title"], text)
        if category is None:
            continue
        rules.append(
            {
                "citation": f"{meta['document_type']} {meta['article_id']}",
                "document_type": meta["document_type"],
                "article_id": meta["article_id"],
                "category": category,
                "title": clause or meta["title"],
                "periods": extract_periods(text),
                "text": text,
            }
        )
    return rules


def write_rules(chunks: Iterable[Document], path: Path) -> int:
    """Write the rules to ``path`` as JSON and return how many there are.

    The file holds no timestamp, so re-running ingestion on the same PDFs reproduces it
    byte for byte.
    """
    rules = build_rules(chunks)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rules, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %d business rules to %s", len(rules), path)
    return len(rules)
