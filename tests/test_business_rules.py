"""Tests for the machine-readable business rules (offline, no PDFs needed)."""

from __future__ import annotations

import json

import pytest

from pipeline import config, ingest
from pipeline.business_rules import build_rules, classify, extract_periods, write_rules
from pipeline.ingest import chunk_by_articles

_KASKO = (
    "A.5. Teminat Dışında Kalan Zararlar\nSavaş zararları.\n"
    "B.4. Hasar ve Tazminatın Sonuçları\nPrimin ödenmesi ile ilgili bir cümle.\n"
    "C.10. Zamanaşımı\nTalepler iki yılda zamanaşımına uğrar.\n"
)


@pytest.mark.parametrize(
    ("title", "category"),
    [
        ("Teminat Dışında Kalan Haller", "exclusion"),
        ("Sözleşmede aksi kararlaştırılmadığı takdirde teminat dışında kalan hâller",
         "exclusion_unless_agreed"),
        ("Ek Sözleşme ile Teminat Kapsamına Dahil Edilebilecek Zararlar", "optional_coverage"),
        ("ZAMANAŞIMI", "limitation_period"),
        ("Rizikonun gerçekleşmesi hâlinde yapılacaklar", "claim_duties"),
        ("Rizikonun Gerçekleşmesi Halinde Sigortacının Yükümlülükleri", "claim_payment"),
        ("Prim ödeme borcu", "premium"),
        ("Prim ödenmesinden muaf sigorta", None),
        ("Yürürlük", None),
    ],
)
def test_heading_decides_the_category(title, category) -> None:
    assert classify(title, "zamanaşımı ve muafiyetler hakkında metin") == category


def test_periods_are_extracted_as_numbers() -> None:
    text = "En geç 5 iş günü, on beş gün veya iki yıllık süre; tekrar iki yıl. Saat 12.00, 1993 yılı."

    assert extract_periods(text) == [
        {"value": 5, "unit": "business_day"},
        {"value": 15, "unit": "day"},
        {"value": 2, "unit": "year"},
    ]


def test_only_key_articles_become_rules() -> None:
    rules = build_rules(chunk_by_articles(_KASKO, "kasko", "Kasko"))

    assert [(r["citation"], r["category"]) for r in rules] == [
        ("Kasko A.5", "exclusion"),
        ("Kasko C.10", "limitation_period"),
    ]
    assert rules[1]["periods"] == [{"value": 2, "unit": "year"}]


def test_text_of_a_split_article_is_verbatim_and_complete() -> None:
    body = " ".join(f"Bent {i} kapsamındaki zararlar." for i in range(120))
    chunks = chunk_by_articles(f"A.5. Teminat Dışında Kalan Zararlar\n{body}\n", "kasko", "Kasko")
    assert len(chunks) > 1

    (rule,) = build_rules(chunks)

    assert rule["text"].endswith(body)


def test_article_without_a_heading_is_classified_by_its_opening() -> None:
    assert classify("", "Bütün istemler iki yıllık zaman aşımına tabidir.") == "limitation_period"


def test_output_is_valid_json_and_reproducible(tmp_path) -> None:
    chunks = chunk_by_articles(_KASKO, "kasko", "Kasko")
    path = tmp_path / "out" / "rules.json"

    assert write_rules(chunks, path) == 2
    first = path.read_bytes()
    write_rules(chunks, path)

    assert path.read_bytes() == first
    assert "Teminat Dışında" in json.loads(first)[0]["title"]


def test_ingestion_writes_rules_without_rebuilding_an_existing_index(
    tmp_path, monkeypatch, mocker
) -> None:
    (tmp_path / "index.faiss").touch()
    monkeypatch.setattr(ingest, "FAISS_INDEX_PATH", tmp_path)
    monkeypatch.setattr(config, "BUSINESS_RULES_PATH", tmp_path / "rules.json")
    mocker.patch.object(
        ingest, "build_chunks_from_pdfs", return_value=chunk_by_articles(_KASKO, "kasko", "Kasko")
    )
    embed = mocker.patch.object(ingest, "build_faiss_index")

    ingest.ingest()

    assert (tmp_path / "rules.json").exists()
    embed.assert_not_called()
