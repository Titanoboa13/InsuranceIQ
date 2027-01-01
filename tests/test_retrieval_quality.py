"""Regression tests for article detection, cosine scoring, diversity and citations.

Each test pins a defect found by auditing real answers. Offline (CLAUDE.md Section 9).
"""

from __future__ import annotations

import math

import faiss
import pytest
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage

from pipeline import config, embedding_cache
from pipeline.context_builder import ContextBundle
from pipeline.generator import GeneratedAnswer, message_text
from pipeline.guardrails import (
    apply_output_guardrails,
    extract_cited_sources,
    map_label_citations,
    strip_fabricated_citations,
)
from pipeline.ingest import build_faiss_index, chunk_by_articles, clean_text, persist_index
from pipeline.retriever import retrieve
from pipeline.vector_store import StaleIndexError, build_store, open_store


class _AngleEmbeddings(Embeddings):
    """Embeds "<degrees> ..." as a 2-D vector at that angle; anything else is at 0°.

    Cosine similarities are then known exactly: a query at 0° scores cos(degrees). The
    length of 3 proves that vectors are normalised.
    """

    def embed_query(self, text: str) -> list[float]:
        first = text.split()[0]
        angle = math.radians(float(first)) if first.isdigit() else 0.0
        return [3 * math.cos(angle), 3 * math.sin(angle)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def _doc(degrees: int, document_type: str, article_id: str) -> Document:
    return Document(
        page_content=f"{degrees} {document_type} {article_id}",
        metadata={"document_type": document_type, "article_id": article_id, "title": ""},
    )


def _labels(chunks) -> list[str]:
    return [f"{c.document_type} {c.article_id}" for c in chunks]


def _bundle(*labels: tuple[str, str]) -> ContextBundle:
    sources = [{"document_type": d, "article_id": a, "title": ""} for d, a in labels]
    return ContextBundle("yangın hasarı teminat altındadır", sources, len(sources))


# --- Article detection ---------------------------------------------------------------


def test_header_typos_in_official_pdfs_still_open_an_article() -> None:
    text = (
        "A.l- Sigortanın Kapsamı\nYangın teminat altındadır.\n"
        "A.2- Sigorta Bedeli\nBedel metni.\n"
        "B.l. Yükümlülükler\nYükümlülük metni.\n"
        "C. 7- Tebliğ ve İhbarlar\nTebliğ metni.\n"
    )

    chunks = chunk_by_articles(text, "konut", "Konut")

    assert [c.metadata["article_id"] for c in chunks] == ["A.1", "A.2", "B.1", "C.7"]
    assert chunks[0].metadata["title"] == "Sigortanın Kapsamı"
    assert "A.l- Sigortanın Kapsamı" in chunks[0].page_content  # official text untouched


@pytest.mark.parametrize("prose", ["A. 2918 sayılı Kanun uyarınca", "A.lı bir ifade"])
def test_typo_tolerance_does_not_turn_prose_into_articles(prose) -> None:
    chunks = chunk_by_articles(f"B.1. Başlık\n{prose}\n", "kasko", "Kasko")

    assert [c.metadata["article_id"] for c in chunks] == ["B.1"]


def test_each_clause_is_chunked_on_its_own_and_every_slice_names_it() -> None:
    items = "\n".join(f"{i}- Su borularının patlaması sonucu oluşan zararlar," for i in range(40))
    text = (
        "C.11- Özel Şartlar\nÖzel şartlar konulabilir.\n"
        "Terör Klozu\nTerör teminata ilave edilmiştir.\n"
        f"Dahili Su Klozu\n{items}\n"
        "Bu metin Dahili Su Klozu ile ilgilidir.\n"
    )

    chunks = chunk_by_articles(text, "konut", "Konut")

    assert {c.metadata["article_id"] for c in chunks} == {"C.11"}  # still cited as C.11
    assert [c.metadata.get("clause") for c in chunks[:2]] == [None, "Terör Klozu"]
    water = chunks[2:]
    assert len(water) > 1
    assert all(c.metadata["clause"] == "Dahili Su Klozu" for c in water)
    assert all(c.page_content.startswith("Dahili Su Klozu") for c in water)
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in water)


def test_annex_part_codes_are_not_indexed_as_articles() -> None:
    parts = "\n".join(f"A.{i}\nSağ ön podya sacı 2,00 0,50" for i in range(1, 60))
    text = (
        "A.5. Kapsama Giren Teminat Türleri\nTeminat metni.\n"
        "Ek 1: DEĞER KAYBI HESAPLAMASI\nMadde 1 - (1) Rapor ile hesaplanır.\n"
        f"{parts}\n"
        "Ek-2 ve Ek-3 uyarınca hesaplanır.\n"
        "Ek:6 Tazminat Ödemelerinde İstenilecek Belgeler\nA) Araç Hasarları\n"
    )

    chunks = chunk_by_articles(text, "trafik", "Trafik")

    assert [c.metadata["article_id"] for c in chunks if "Teminat metni" in c.page_content] == ["A.5"]
    assert {c.metadata["article_id"] for c in chunks} == {"A.5", "Ek 1", "Ek 6"}
    annex = [c for c in chunks if c.metadata["article_id"] == "Ek 1"]
    assert len(annex) > 1
    assert all(c.page_content.startswith("Ek 1: DEĞER KAYBI") for c in annex)
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in annex)


def test_heading_above_an_article_titles_that_article_not_the_previous_one() -> None:
    raw = (
        "Sağlık Sigortası Genel Şartları\n"
        "Madde 1- İşbu sigorta tedavi masraflarını temin\neder.\n"
        "Yetkili Mahkeme\n"
        "Madde 2- Davalar ticaret mahkemesinde\ngörülür. Bu Mahkeme Kesin Yetkilidir\n"
        "Zaman Aşımı\n\n"
        "Madde 3- İstemler iki yılda zaman aşımına uğrar.\n"
    )

    chunks = chunk_by_articles(clean_text(raw), "saglik", "Sağlık")

    assert [c.metadata["title"] for c in chunks] == ["", "Yetkili Mahkeme", "Zaman Aşımı"]
    assert "Zaman Aşımı" not in chunks[1].page_content
    assert chunks[2].page_content.startswith("Zaman Aşımı\nMadde 3-")


def test_chapter_names_do_not_replace_titles_printed_on_the_article_line() -> None:
    raw = (
        "MADDE 1 – Amaç\n(1) Amaç metni.\nMADDE 2 – Dayanak\n(1) Dayanak metni.\n"
        "MADDE 3 – Tanımlar\n(1) Tanım metni.\n"
        "İKİNCİ BÖLÜM\nSigorta Ettirenin Hakları\nMADDE 4 - Cayma hakkı\n(1) Cayma metni.\n"
        "MADDE 5 - Prim\n(1) Prim metni.\n"
    )

    chunks = chunk_by_articles(clean_text(raw), "hayat", "Hayat")

    assert [c.metadata["title"] for c in chunks] == [
        "Amaç", "Dayanak", "Tanımlar", "Cayma hakkı", "Prim"
    ]
    assert "İKİNCİ BÖLÜM" in chunks[3].page_content
    assert "İKİNCİ BÖLÜM" not in chunks[2].page_content


# --- Cosine index --------------------------------------------------------------------


def test_scores_are_cosine_similarity_after_reload(tmp_path) -> None:
    documents = [_doc(0, "Kasko", "A.1"), _doc(60, "Kasko", "A.2")]
    persist_index(build_store(documents, _AngleEmbeddings()), tmp_path)

    chunks = retrieve("soru", threshold=0.0, index=open_store(tmp_path, _AngleEmbeddings()))

    assert _labels(chunks) == ["Kasko A.1", "Kasko A.2"]
    assert [c.score for c in chunks] == pytest.approx([1.0, 0.5], abs=1e-5)


def test_index_with_another_metric_is_rejected(tmp_path) -> None:
    legacy = FAISS.from_documents([_doc(0, "Kasko", "A.1")], _AngleEmbeddings())
    assert legacy.index.metric_type == faiss.METRIC_L2
    legacy.save_local(str(tmp_path))

    with pytest.raises(StaleIndexError, match="--rebuild"):
        open_store(tmp_path, _AngleEmbeddings())


def test_ingestion_is_paced_to_the_provider_quota(mocker, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(config, "EMBEDDING_TEXTS_PER_MINUTE", 2)
    sleep = mocker.patch.object(embedding_cache.time, "sleep")
    embeddings = _AngleEmbeddings()
    embed = mocker.spy(embeddings, "embed_documents")

    cached = embedding_cache.CachedEmbeddings(embeddings, tmp_path / "cache.sqlite3")
    index = build_faiss_index([_doc(i, "Kasko", f"A.{i}") for i in range(5)], cached)

    assert index.index.ntotal == 5
    assert [len(call.args[0]) for call in embed.call_args_list] == [2, 2, 1]
    assert sleep.call_count == 2


# --- Diverse retrieval ---------------------------------------------------------------


def test_one_article_cannot_fill_every_slot() -> None:
    documents = [_doc(i, "Konut", "C.11") for i in range(6)] + [_doc(20, "Konut", "A.3")]
    index = build_store(documents, _AngleEmbeddings())

    labels = _labels(retrieve("soru", k=5, index=index))

    assert labels == ["Konut C.11"] * config.MAX_CHUNKS_PER_ARTICLE + ["Konut A.3"]


def test_clauses_of_one_article_do_not_compete_for_the_same_cap() -> None:
    documents = [_doc(i, "Konut", "C.11") for i in range(4)] + [_doc(20, "Konut", "C.11")]
    documents[-1].metadata["clause"] = "Dahili Su Klozu"
    index = build_store(documents, _AngleEmbeddings())

    chunks = retrieve("soru", k=5, index=index)

    assert [c.metadata.get("clause") for c in chunks] == [None, None, None, "Dahili Su Klozu"]


def test_comparison_question_returns_both_sides() -> None:
    documents = [_doc(i, "Konut", f"A.{i}") for i in range(5)] + [_doc(30, "Kasko", "A.4")]
    index = build_store(documents, _AngleEmbeddings())

    single = _labels(retrieve("Konut depremi öder mi?", k=2, index=index))
    both = _labels(retrieve("KASKO mu yangın sigortası mı?", k=2, index=index))

    assert single == ["Konut A.0", "Konut A.1"]
    assert both == ["Konut A.0", "Konut A.1", "Kasko A.4"]


# --- Model replies ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (" Evet. ", "Evet."),
        (["Bu bilgi ", "yok."], "Bu bilgi yok."),
        ([{"type": "text", "text": "Evet"}, "."], "Evet."),
        ([], ""),
    ],
)
def test_message_text_accepts_every_reply_shape(content, expected) -> None:
    assert message_text(AIMessage(content=content)) == expected


# --- Fabricated citations ------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Karşılanır (Konut A.1).", "Karşılanır."),
        ("Karşılanır (Konut A.1, Konut C.11).", "Karşılanır (Konut C.11)."),
        ("Karşılanır (Konut C.11 ve Sağlık Madde 9).", "Karşılanır (Konut C.11)."),
        ("Karşılanır (Konut C.11).", "Karşılanır (Konut C.11)."),
        ("Karşılanır (KONUT C.11.2).", "Karşılanır (KONUT C.11.2)."),
        ("Karşılanır (Konut A.1 — Kapsam).", "Karşılanır."),
        ("Karşılanır (Konut C.11 — Özel Şartlar).", "Karşılanır (Konut C.11 — Özel Şartlar)."),
        ("Bildirin (en geç 5 gün, yazılı).", "Bildirin (en geç 5 gün, yazılı)."),
        ("Konut A.1 maddesine bakınız.", "Konut A.1 maddesine bakınız."),
    ],
)
def test_strip_fabricated_citations(answer, expected) -> None:
    assert strip_fabricated_citations(answer, _bundle(("Konut", "C.11"))) == expected


def test_annex_citations_are_checked_like_article_citations() -> None:
    bundle = _bundle(("Trafik", "Ek 2"))

    answer = strip_fabricated_citations("Evet (Trafik Ek 2 Madde 5, Trafik Ek 3).", bundle)

    assert answer == "Evet (Trafik Ek 2 Madde 5)."
    assert extract_cited_sources(answer, bundle) == bundle.sources


def test_answer_with_only_a_fabricated_citation_has_no_sources() -> None:
    result = GeneratedAnswer("Yangın hasarı teminat altındadır (Konut A.1).", [], False, 1)

    checked = apply_output_guardrails(result, _bundle(("Konut", "A.2")))

    assert not checked.refused  # the content itself is supported by the context
    assert checked.sources == []
    assert "Konut A.1" not in checked.answer


def test_unsupported_answer_with_a_fabricated_citation_is_refused() -> None:
    result = GeneratedAnswer("Uçak bileti iadesi yapılır (Konut A.1).", [], False, 1)

    assert apply_output_guardrails(result, _bundle(("Konut", "A.2"))).refused


@pytest.mark.parametrize("reply", ["(Trafik A.1) ve (Trafik A.2)", "(Trafik A.1/A)", ""])
def test_reply_without_content_is_refused(reply) -> None:
    bundle = _bundle(("Trafik", "A.1"), ("Trafik", "A.2"))

    assert apply_output_guardrails(GeneratedAnswer(reply, [], False, 2), bundle).refused


def test_longer_article_number_does_not_credit_its_prefix() -> None:
    bundle = _bundle(("Kasko", "A.1"), ("Kasko", "A.10"))

    assert extract_cited_sources("Evet (Kasko A.10).", bundle) == [bundle.sources[1]]


def test_shared_parentheses_are_not_nested() -> None:
    bundle = _bundle(("Kasko", "A.4"), ("Kasko", "A.5"))

    answer = map_label_citations("Hayır (Kasko A.4, Kasko A.5). Kasko A.4 geçerli.", bundle)

    assert answer == "Hayır (Kasko A.4, Kasko A.5). (Kasko A.4) geçerli."
