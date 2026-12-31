"""Module 1 — Domain Knowledge Store (ingestion orchestrator).

Responsibility (CLAUDE.md Section 5, Module 1): load SEDDK PDFs → clean text →
structure-aware chunk (ADR-1, preserving article boundaries) → embed with Gemini
→ write a persisted FAISS index with metadata, and emit a machine-readable
`business_rules.json`.

The file has two stages. Text → chunks (load, clean, structure-aware chunk) and the
business rules derived from the chunks run fully offline, so they are unit-testable
without network or API keys (ADR-4) and can be inspected with ``--preview``. Chunks →
index makes real Gemini embedding calls, through :mod:`pipeline.embeddings` only.

Why structure-aware chunking matters (ADR-1): SEDDK Genel Şartlar are organised by
articles. Naive fixed-size splitting cuts an article mid-sentence and destroys its
legal meaning, which is the single biggest driver of answer quality. We therefore
detect article boundaries and keep each article together, falling back to size-based
splitting only when an individual article is larger than ``CHUNK_SIZE``.

Domain fact handled here: SEDDK documents use TWO article-numbering schemes —

* ``lettered`` (kasko, konut/yangın, trafik): hierarchical markers at line start such
  as ``A.``, ``A.1.``, ``B.3.``, ``B.3.3.2.1``, under top sections like
  ``A - Sigortanın Kapsamı`` / ``B. Hasar ve Tazminat``.
* ``madde`` (sağlık, hayat): ``MADDE 1 –`` / ``Madde 2-`` markers; hayat additionally
  carries ``BİRİNCİ BÖLÜM`` / ``İKİNCİ BÖLÜM`` chapter headers.

A combined boundary detector handles both; the scheme is auto-detected per document.
"""

from __future__ import annotations

import argparse
import logging
import re
import time
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF — fast, layout-aware text extraction for multi-column legal PDFs.
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

try:  # langchain 0.3 ships the splitter as its own package; keep a fallback for safety.
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - import-path compatibility shim
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from pipeline import config
from pipeline.business_rules import write_rules
from pipeline.config import FAISS_INDEX_PATH
from pipeline.embeddings import get_embeddings
from pipeline.text_utils import CONTINUATION_SUFFIX
from pipeline.vector_store import build_store

logger = logging.getLogger(__name__)


# --- Structural patterns (shared by cleaning and chunking) -------------------
# Turkish uppercase set includes Ç Ğ İ Ö Ş Ü; we never lowercase/transliterate
# (CLAUDE.md Section 6), so the character classes list them explicitly.
_UPPER = "A-ZÇĞİÖŞÜ"

# Lettered article marker at line start: letter + dotted number group, optional
# trailing dot — e.g. "A.1.", "A.6", "B.3.", "B.3.3.2.1". The first capture is the
# section letter, the second the (possibly nested) number path.
#
# Two typos in the official PDFs are tolerated, because missing a header silently merges
# the article into its neighbour and makes it uncitable:
#   * "A.l-", "B.l."  — a lowercase L typed for the digit 1. Only accepted when a
#     separator follows, so ordinary words are never mistaken for a header.
#   * "C. 7-"         — a space before the number. Only accepted when a dash follows, so
#     prose such as "A. 2918 sayılı Kanun" is not.
_LETTERED_ARTICLE_RE = re.compile(
    rf"^([{_UPPER}])\.(?:(\d+(?:\.\d+)*|l(?=\s*[-–—.]))|\s(\d{{1,2}})(?=\s*[-–—]))\.?"
)

# Lettered TOP section header: a lone capital letter, a separator, then an
# UPPERCASE-started title — e.g. "A - Sigortanın Kapsamı", "B. Hasar ve Tazminat".
# Requiring an uppercase letter (not a digit) after the separator keeps this
# disjoint from an article marker like "A.1".
_SECTION_RE = re.compile(rf"^([{_UPPER}])\s*[-–—.]\s+([{_UPPER}].*)$")

# MADDE article marker: "MADDE 1 – ..." / "Madde 2- ...". The negative lookahead
# avoids matching in-text references such as "Madde 5'e göre".
_MADDE_RE = re.compile(rf"^(MADDE|Madde)\s+(\d+)(?![\d’'])\s*[-–—.]?\s*(.*)$")

# The health policy prints each article's heading on the line ABOVE "Madde n". Such a line
# is short, has no digits or closing punctuation, and capitalises every longer word.
_MAX_HEADING_CHARS = 90
_HEADING_RE = re.compile(rf"^[{_UPPER}][^\d.;:!?]*[^\d.,;:!?\s]$")

# Clause heading on a line of its own, e.g. "Dahili Su Klozu". The fire policy prints all
# its optional clauses, unnumbered, under article C.11. The last one is a clause as well
# but its heading lacks the word, so it is listed by name.
_CLAUSE_RE = re.compile(
    rf"^(?:[{_UPPER}][\w ,]{{2,60}} Klozu|Yangın Ve İnfilak Mali Sorumluluğu)$"
)

# Annex heading, e.g. "Ek 1: DEĞER KAYBI ..." or "Ek:6 Tazminat Ödemelerinde ...". The colon
# is required, so in-text references ("Ek-2 ve Ek-3 uyarınca") are not headings.
_ANNEX_RE = re.compile(rf"^Ek(?:\s*:\s*(\d+)|\s+(\d+)\s*:)\s*([{_UPPER}].*)$")

# Page furniture: standalone page numbers ("12", "- 12 -", "3/15", "Sayfa 4").
_PAGE_NUM_RE = re.compile(
    r"^(?:[-–—]?\s*\d{1,4}\s*[-–—]?|\d{1,3}\s*/\s*\d{1,3}|Sayfa\s+\d+)$",
    re.IGNORECASE,
)

# Filename-stem keyword → domain label. Substring match so "kasko_2024" still maps.
_TYPE_KEYWORDS: list[tuple[str, str]] = [
    ("kasko", "Kasko"),
    ("konut", "Konut"),
    ("yangin", "Konut"),
    ("yangın", "Konut"),
    ("saglik", "Sağlık"),
    ("sağlık", "Sağlık"),
    ("saglık", "Sağlık"),
    ("trafik", "Trafik"),
    ("zmms", "Trafik"),
    ("zorunlu", "Trafik"),
    ("hayat", "Hayat"),
]


def _top_article_id(match: re.Match[str]) -> str:
    """Return the top-level article id ("A.1") for a lettered header match.

    The "l" typo is normalised to "1" in the id only; the chunk text keeps the official
    wording exactly as printed.
    """
    number = match.group(2) or match.group(3)
    top = "1" if number == "l" else number.split(".")[0]
    return f"{match.group(1)}.{top}"


def _is_boundary_line(line: str) -> bool:
    """Return True when a line starts a structural unit (section / article / clause / annex).

    Used by the paragraph reflow so structural headers are never glued onto the
    body text around them, and by nothing that mutates the line — it is a pure
    predicate.
    """
    return bool(
        _LETTERED_ARTICLE_RE.match(line)
        or _SECTION_RE.match(line)
        or _MADDE_RE.match(line)
        or _CLAUSE_RE.match(line)
        or _ANNEX_RE.match(line)
    )


def _is_heading_line(line: str) -> bool:
    """Return True if a line looks like a printed heading rather than wrapped prose."""
    return (
        len(line) <= _MAX_HEADING_CHARS
        and bool(_HEADING_RE.match(line))
        and not _is_boundary_line(line)
        and all(word[0].isupper() for word in re.findall(r"\w{4,}", line))
    )


def _headings_above_articles(lines: list[str]) -> set[int]:
    """Find the lines that are headings printed directly above a "Madde n" line.

    Without this they are merged into the end of the previous article, which then carries
    the next article's subject while the article itself has no title to cite.
    """
    found: set[int] = set()
    for index, line in enumerate(lines):
        if not _MADDE_RE.match(line):
            continue
        above = index - 1
        while above >= 0 and (not lines[above] or _is_heading_line(lines[above])):
            if lines[above]:
                found.add(above)
            above -= 1
    return found


def load_pdf_text(pdf_path: Path) -> str:
    """Extract raw text from a single SEDDK PDF, page by page, in reading order.

    Pages are joined with the form-feed character ("\\f") so that downstream
    cleaning can still see page boundaries (needed to detect repeated running
    headers/footers) while the return value remains plain concatenated text.

    Some annex pages are scanned images and yield little or no text — that is
    expected and acceptable; we deliberately do NOT run OCR (out of scope).

    Args:
        pdf_path: Path to the source PDF.

    Returns:
        Raw, not-yet-cleaned document text with "\\f" between pages.
    """
    pages: list[str] = []
    # Context manager guarantees the file handle is released even on error.
    with fitz.open(str(pdf_path)) as doc:
        for page in doc:
            # "text" mode preserves natural reading order for legal prose.
            pages.append(page.get_text("text"))
    return "\f".join(pages)


def _normalize_ws(line: str) -> str:
    """Collapse internal whitespace so repeated-line detection is robust to spacing."""
    return re.sub(r"\s+", " ", line).strip()


def _reflow(lines: list[str]) -> str:
    """Join wrapped lines into paragraphs while keeping structural headers intact.

    PDF extraction hard-wraps prose at arbitrary points. We merge consecutive
    non-structural lines into a single paragraph so an article reads as continuous
    text, but we never merge across a blank line or a structural header (article /
    section / MADDE), which keeps every boundary marker at the start of its own
    line for the chunker. Hyphenated line breaks ("kelime-\\ndevam") and the
    mid-dot "·" continuation artifact are stitched back together.
    """
    out: list[str] = []
    buffer = ""

    def flush() -> None:
        nonlocal buffer
        if buffer.strip():
            out.append(buffer.strip())
        buffer = ""

    headings = _headings_above_articles(lines)
    for index, s in enumerate(lines):
        if s == "":
            flush()  # blank line == paragraph break
            continue
        if index in headings or _is_boundary_line(s):
            flush()
            out.append(s)  # header stays on its own line
            continue
        if not buffer:
            buffer = s
        elif buffer.endswith("·"):
            # Mid-dot continuation artifact: drop it and join without a space.
            buffer = buffer[:-1].rstrip() + s
        elif buffer.endswith("-") and re.search(rf"[{_UPPER}a-zçğıöşü]-$", buffer) and s[:1].islower():
            # True hyphenation: letter + "-" at line end joined to a lowercase start.
            buffer = buffer[:-1] + s
        else:
            buffer = f"{buffer} {s}"
    flush()
    return "\n".join(out)


def clean_text(raw: str) -> str:
    """Normalise extracted text without distorting the official legal wording.

    Steps:
        * Drop standalone page numbers and running headers/footers — lines that
          recur on most pages (detected via the per-page "\\f" boundaries).
        * Reflow mid-sentence line breaks into paragraphs, fix hyphenation, and
          normalise the "·" continuation artifact and repeated whitespace.

    Deliberately PRESERVED (they are part of the official text): inline
    annotations like ``(Değişik:RG-...)``, ``(Mülga:RG-...)``, ``(Ek:RG-...)``,
    footnote markers, and Turkish characters exactly as written. We are also
    CONSERVATIVE about OCR-like artifacts in older documents (e.g. "A.l-",
    "infılak"): they are left untouched rather than auto-"corrected", because a
    wrong correction would silently change legal meaning.

    Args:
        raw: Output of :func:`load_pdf_text` (pages separated by "\\f").

    Returns:
        Cleaned text ready for structure-aware chunking.
    """
    if not raw:
        return ""

    pages = raw.split("\f")
    num_pages = len(pages)

    # Identify running headers/footers: short lines appearing on most pages.
    line_freq: Counter[str] = Counter()
    for page in pages:
        seen = {_normalize_ws(ln) for ln in page.splitlines() if ln.strip()}
        line_freq.update(seen)

    repeated: set[str] = set()
    if num_pages >= 3:
        threshold = max(2, int(num_pages * 0.5))
        for line, count in line_freq.items():
            # Be conservative: only short, non-structural lines qualify as furniture.
            if count >= threshold and len(line) <= 80 and not _is_boundary_line(line):
                repeated.add(line)

    kept: list[str] = []
    for page in pages:
        for raw_line in page.splitlines():
            line = re.sub(r"[ \t]+", " ", raw_line).strip()
            if not line:
                kept.append("")  # preserve paragraph breaks for reflow
                continue
            if _PAGE_NUM_RE.match(line):
                continue
            if _normalize_ws(line) in repeated:
                continue
            kept.append(line)

    return _reflow(kept)


def detect_document_type(pdf_path: Path) -> str:
    """Map a PDF filename stem to its insurance-domain label.

    kasko→"Kasko", konut/yangın→"Konut", saglik→"Sağlık", trafik→"Trafik",
    hayat→"Hayat". Unknown stems are returned verbatim and logged, so an
    unrecognised document is surfaced rather than silently mislabelled
    (CLAUDE.md Section 10: no silent assumptions).

    Args:
        pdf_path: Path whose stem encodes the domain.

    Returns:
        A human-readable domain label, or the raw stem if unrecognised.
    """
    stem = pdf_path.stem
    lowered = stem.lower()
    for keyword, label in _TYPE_KEYWORDS:
        if keyword in lowered:
            return label
    logger.warning("Unknown document type for %s; using stem '%s' as type", pdf_path.name, stem)
    return stem


def detect_scheme(text: str) -> str:
    """Decide whether a document uses the ``madde`` or ``lettered`` numbering scheme.

    We count line-start markers of each kind; ``madde`` wins only when MADDE
    markers are present and outnumber lettered-article markers. This prevents a
    stray reference in a lettered document from flipping the scheme, and vice
    versa. Annexes are ignored because they number their content independently: the
    traffic annexes contain both "Madde n" items and part codes that look like articles.

    Args:
        text: Cleaned document text.

    Returns:
        Either ``"madde"`` or ``"lettered"``.
    """
    madde = 0
    lettered = 0
    for raw_line in text.split("\n"):
        s = raw_line.strip()
        if not s:
            continue
        if _ANNEX_RE.match(s):
            break
        if _MADDE_RE.match(s):
            madde += 1
        elif _LETTERED_ARTICLE_RE.match(s):
            lettered += 1
    return "madde" if madde > lettered and madde > 0 else "lettered"


def _emit_documents(
    article_id: str,
    title: str,
    scheme: str,
    lead: list[str],
    header: str,
    body: list[str],
    document_name: str,
    document_type: str,
    clause: str | None = None,
    repeat_heading: str | None = None,
) -> list[Document]:
    """Turn one assembled article (lead-in + header + body) into one or more Documents.

    The article header and its body always stay in the SAME chunk. An article is
    kept whole when it fits within ``CHUNK_SIZE``. Only when it is larger do we fall
    back to ``RecursiveCharacterTextSplitter`` with a 1-based ``part`` index, keeping
    the SAME ``article_id``/``title`` on every sub-chunk so citations stay accurate
    (ADR-1 fallback).

    ``lead`` holds any folded-in lead-in text (document title / top-section label)
    that precedes this article. In the oversized path we glue ``lead + header +
    first body paragraph`` into a single segment before splitting: otherwise the
    short header line becomes its own ``\\n`` segment that the splitter cannot merge
    forward into a large first paragraph, leaving the header stranded in a chunk of
    its own.

    Args:
        article_id: Stable id (e.g. "A.6", "Madde 9") — never empty.
        title: Article heading text (may be empty).
        scheme: "lettered" | "madde".
        lead: Lead-in lines folded into this article (may be empty).
        header: The article header line itself.
        body: Body/sub-article lines following the header.
        document_name: Source name for metadata.
        document_type: Domain label for metadata.
        clause: Clause name when this unit is a clause of the article (metadata only).
        repeat_heading: Heading repeated at the top of every later slice, used for clauses
            and annexes; otherwise a slice listing what is covered (or a table row) does
            not say what it belongs to, and the generator cannot use it.

    Returns:
        One Document if the article fits ``CHUNK_SIZE``, else N part-indexed Documents.
    """
    base_meta = {
        "document": document_name,
        "document_type": document_type,
        "scheme": scheme,
        "article_id": article_id,
        "title": title,
    }
    if clause:
        base_meta["clause"] = clause

    full_text = "\n".join([*lead, header, *body]).strip()
    if len(full_text) <= config.CHUNK_SIZE:
        return [Document(page_content=full_text, metadata=dict(base_meta))]

    # Oversized: keep the header attached to the body by gluing the lead-in, header
    # and first body paragraph into one segment, then size-split the remainder.
    front = " ".join([*lead, header, *body[:1]]).strip()
    rest = body[1:]
    split_input = front if not rest else front + "\n" + "\n".join(rest)

    slice_heading = f"{repeat_heading}{CONTINUATION_SUFFIX}\n" if repeat_heading else ""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE - len(slice_heading),
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    docs: list[Document] = []
    for part_index, part in enumerate(splitter.split_text(split_input), start=1):
        meta = dict(base_meta)
        meta["part"] = part_index  # marks this as one slice of a split article
        content = part if part_index == 1 else slice_heading + part
        docs.append(Document(page_content=content, metadata=meta))
    return docs


def _split_clauses(body: list[str]) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Separate an article's own text from the clauses printed inside it.

    Args:
        body: The article's lines.

    Returns:
        ``(own_lines, [(clause_name, clause_lines), ...])``; no clauses for most articles.
    """
    own: list[str] = []
    clauses: list[tuple[str, list[str]]] = []
    for line in body:
        if _CLAUSE_RE.match(line):
            clauses.append((line, []))
        elif clauses:
            clauses[-1][1].append(line)
        else:
            own.append(line)
    return own, clauses


def chunk_by_articles(text: str, document_name: str, document_type: str) -> list[Document]:
    """Split cleaned text into article-aware ``Document`` chunks (ADR-1).

    A new chunk starts ONLY at a real top-level article boundary:

    * lettered scheme — section letter + first number group (e.g. ``A.1``, ``B.3``).
      Deeper sub-numbering (``A.5.2``, ``B.3.3.2.1``) and digit-led sub-items
      (``2.1-``, ``1.1-``) NEVER start a new chunk; they stay inside the parent.
    * madde scheme — every ``MADDE``/``Madde n`` marker.
    * annexes (either scheme) — each "Ek n" heading opens one unit with the id ``Ek n``
      that runs to the next annex. Nothing inside an annex opens an article: the traffic
      annexes list car parts under codes such as "A.5", which would otherwise be indexed,
      and cited, as article A.5.

    The header line and every following line up to the NEXT top-level boundary live
    in the SAME chunk. Text that is not itself an article — the document title and
    bare top-section labels (``A - Sigortanın Kapsamı``, ``B. Hasar ve Tazminat``) —
    is NOT emitted as its own chunk; it is carried forward and folded into the next
    real article as a lead-in. Consequently no chunk ever has an empty ``article_id``.

    Args:
        text: Cleaned document text.
        document_name: Source name stored in metadata (provenance).
        document_type: Domain label stored in metadata.

    Returns:
        Ordered list of ``Document`` with metadata
        ``{document, document_type, scheme, article_id, title[, clause][, part]}``.
        A clause is chunked on its own but keeps the article's id, because the official
        text gives clauses no number to cite.
    """
    scheme = detect_scheme(text)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    # Headings above most articles mean the document titles its articles that way. Hayat
    # prints only chapter names there, and its article titles follow "MADDE n".
    article_count = sum(1 for line in lines if _MADDE_RE.match(line))
    titles_above = len(_headings_above_articles(lines)) * 2 > article_count
    articles: list[dict[str, object]] = []
    carry: list[str] = []  # lead-in text awaiting the next real article boundary
    current: dict[str, object] | None = None
    current_top: str | None = None
    in_annex = False

    def open_article(article_id: str, title: str, header: str) -> None:
        """Start a new article, folding any pending lead-in (carry) into it."""
        nonlocal current, carry
        current = {
            "id": article_id,
            "title": title,
            "lead": list(carry),
            "header": header,
            "body": [],
            "annex": in_annex,
        }
        carry = []
        articles.append(current)

    for s in lines:
        annex = _ANNEX_RE.match(s)
        if annex:
            in_annex = True
            open_article(f"Ek {annex.group(1) or annex.group(2)}", annex.group(3).strip(), s)
            continue
        if in_annex:
            current["body"].append(s)  # type: ignore[index] - set by the annex heading
            continue

        if scheme == "madde":
            madde = _MADDE_RE.match(s)
            if madde:
                # Headings above belong to this article, not to the end of the last one.
                body: list[str] = current["body"] if current else []  # type: ignore[assignment]
                while body and _is_heading_line(body[-1]):
                    carry.insert(0, body.pop())
                title = madde.group(3).strip().lstrip("-–—.: )").strip()
                if titles_above:
                    # The rest of the line is the first sentence, not a title. The document
                    # name above article 1 is not one either.
                    heading = carry[-1] if carry else ""
                    title = "" if heading.endswith("Genel Şartları") else heading
                open_article(f"Madde {madde.group(2)}", title, s)
                current_top = None
                continue
        else:
            article = _LETTERED_ARTICLE_RE.match(s)
            if article:
                top_id = _top_article_id(article)
                if top_id != current_top:
                    title = s[article.end():].lstrip(" .-–—:)\t").strip()
                    open_article(top_id, title, s)
                    current_top = top_id
                else:
                    current["body"].append(s)  # type: ignore[index] - deeper sub-number
                continue
            if _SECTION_RE.match(s):
                # A bare section label opens no chunk: close the current article and
                # carry the label forward as lead-in for the next real article.
                carry.append(s)
                current = None
                current_top = None
                continue

        # Plain body line: attach to the open article, else hold it as lead-in.
        if current is None:
            carry.append(s)
        else:
            current["body"].append(s)  # type: ignore[index]

    # Trailing lead-in with no following article: fold into the last article rather
    # than drop content (and never emit an empty-article_id chunk).
    if carry and articles:
        articles[-1]["body"].extend(carry)  # type: ignore[index]

    results: list[Document] = []
    for art in articles:
        own_body, clauses = _split_clauses(art["body"])  # type: ignore[arg-type]
        units = [(art["lead"], art["header"], own_body, None)]
        annex_heading = art["header"] if art["annex"] else None
        units += [([], name, lines, name) for name, lines in clauses]
        for lead, header, body, clause in units:
            results.extend(
                _emit_documents(
                    art["id"],  # type: ignore[arg-type]
                    art["title"],  # type: ignore[arg-type]
                    scheme,
                    lead,  # type: ignore[arg-type]
                    header,  # type: ignore[arg-type]
                    body,
                    document_name,
                    document_type,
                    clause,
                    clause or annex_heading,  # type: ignore[arg-type]
                )
            )
    return results


def build_chunks_from_pdfs(raw_pdfs_path: Path = config.RAW_PDFS_PATH) -> list[Document]:
    """Load → clean → chunk every PDF in ``raw_pdfs_path`` into ``Document`` chunks.

    No embeddings, no FAISS, no network — this is the offline text→chunks stage.

    Args:
        raw_pdfs_path: Directory of source SEDDK PDFs.

    Returns:
        All article chunks across all documents (empty if the directory is missing
        or holds no PDFs — both are logged rather than raised).
    """
    raw_pdfs_path = Path(raw_pdfs_path)
    if not raw_pdfs_path.exists():
        logger.warning("Raw PDF directory not found: %s", raw_pdfs_path)
        return []

    pdf_paths = sorted(raw_pdfs_path.glob("*.pdf"))
    if not pdf_paths:
        logger.warning("No PDF files found in %s", raw_pdfs_path)
        return []

    all_chunks: list[Document] = []
    for pdf_path in pdf_paths:
        raw = load_pdf_text(pdf_path)
        page_count = raw.count("\f") + 1 if raw else 0
        cleaned = clean_text(raw)
        document_type = detect_document_type(pdf_path)
        scheme = detect_scheme(cleaned)
        chunks = chunk_by_articles(cleaned, pdf_path.stem, document_type)
        article_count = len({c.metadata["article_id"] for c in chunks if c.metadata["article_id"]})
        logger.info(
            "%s: pages=%d, cleaned_chars=%d, scheme=%s, articles=%d, chunks=%d",
            pdf_path.name,
            page_count,
            len(cleaned),
            scheme,
            article_count,
            len(chunks),
        )
        all_chunks.extend(chunks)
    return all_chunks


# --- Embedding + FAISS index stage (Module 1) --------------------------------
# Unlike the offline text→chunks stage above, this stage DOES make real Gemini
# embedding calls (through the single provider boundary in pipeline.embeddings).


# Provider quotas are counted per minute.
_RATE_LIMIT_WINDOW_SECONDS = 60


def build_faiss_index(
    documents: list[Document], embeddings: Embeddings | None = None
) -> FAISS:
    """Embed ``documents`` and build an in-memory FAISS vector store (ADR-1 metadata kept).

    The metric (cosine) is defined in :mod:`pipeline.vector_store`, which the retriever
    also uses, so the index is always searched the way it was built.

    Embedding is paced to ``EMBEDDING_TEXTS_PER_MINUTE``: the whole corpus exceeds the
    free tier's per-minute quota, so sending it at once fails with HTTP 429.

    Each ``Document``'s metadata
    (``{document, document_type, scheme, article_id, title[, part]}``) is carried
    into the store by ``FAISS.from_documents``, so retrieved hits keep the provenance
    needed for mandatory citations (ADR-2).

    Args:
        documents: Article chunks from :func:`build_chunks_from_pdfs`.
        embeddings: Embedding client to use. Defaults to the Gemini provider via
            :func:`get_embeddings`; tests inject a deterministic fake to stay offline.

    Returns:
        A populated :class:`FAISS` vector store (not yet persisted).
    """
    if embeddings is None:
        embeddings = get_embeddings()

    batch_size = config.EMBEDDING_TEXTS_PER_MINUTE
    index = build_store(documents[:batch_size], embeddings)
    for start in range(batch_size, len(documents), batch_size):
        logger.info(
            "Embedded %d/%d chunks; pausing %ds for the provider's rate limit.",
            start,
            len(documents),
            _RATE_LIMIT_WINDOW_SECONDS,
        )
        time.sleep(_RATE_LIMIT_WINDOW_SECONDS)
        index.add_documents(documents[start : start + batch_size])
    logger.info("Built FAISS index with %d vectors.", index.index.ntotal)
    return index


def persist_index(index: FAISS, path: Path = FAISS_INDEX_PATH) -> None:
    """Save a FAISS store (``index.faiss`` + ``index.pkl``) to ``path`` on disk.

    The index is a build artifact, not source (ADR-5): it is regenerated from the
    PDFs and is gitignored. ``save_local`` creates the directory if needed.

    Args:
        index: The vector store returned by :func:`build_faiss_index`.
        path: Destination directory (defaults to ``FAISS_INDEX_PATH``).
    """
    index.save_local(str(path))
    logger.info("Persisted FAISS index to %s", path)


def ingest(rebuild: bool = False) -> None:
    """Write the business rules, then build and persist the index, idempotently.

    The rules are rewritten on every run: they cost nothing and must match the PDFs.
    Embedding calls cost money and quota, so we refuse to silently rebuild: if an
    index already exists (an ``index.faiss`` file is present) and ``rebuild`` is
    False, we log and return WITHOUT making any API call. ``--rebuild`` forces a
    fresh build (e.g. after the PDFs or chunking change).

    Args:
        rebuild: When True, rebuild even if an index already exists on disk.
    """
    documents = build_chunks_from_pdfs()
    if documents:
        write_rules(documents, config.BUSINESS_RULES_PATH)

    index_file = FAISS_INDEX_PATH / "index.faiss"
    if index_file.exists() and not rebuild:
        logger.info("Index already exists; use --rebuild to force.")
        return
    if not documents:
        logger.warning("No chunks produced (no PDFs found); nothing to index.")
        return

    index = build_faiss_index(documents)
    persist_index(index)

    doc_count = len({str(d.metadata["document"]) for d in documents})
    logger.info(
        "Ingestion complete: docs=%d, chunks=%d, vectors=%d, path=%s",
        doc_count,
        len(documents),
        index.index.ntotal,
        FAISS_INDEX_PATH,
    )


def _preview() -> None:
    """Print a per-document chunking preview (no API calls) for manual inspection."""
    chunks = build_chunks_from_pdfs()
    if not chunks:
        print("No chunks produced (no PDFs found in data/raw_pdfs/).")
        return

    by_document: dict[str, list[Document]] = {}
    for chunk in chunks:
        by_document.setdefault(str(chunk.metadata["document"]), []).append(chunk)

    for name, doc_chunks in by_document.items():
        first = doc_chunks[0].metadata
        article_count = len({c.metadata["article_id"] for c in doc_chunks if c.metadata["article_id"]})
        print(
            f"\n=== {name} | type={first['document_type']} | scheme={first['scheme']} "
            f"| articles={article_count} | chunks={len(doc_chunks)} ==="
        )
        for chunk in doc_chunks[:3]:
            snippet = chunk.page_content[:200].replace("\n", " ")
            print(f"  [{chunk.metadata['article_id']}] {chunk.metadata['title']}")
            print(f"    {snippet}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(
        description=(
            "InsuranceIQ ingestion. Default builds the FAISS index (real Gemini "
            "embedding calls); --preview stays fully offline."
        )
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Build chunks from PDFs and print a per-document preview (no API calls).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force a fresh index even if one already exists (makes API calls).",
    )
    args = parser.parse_args()

    if args.preview:
        _preview()  # offline path: never touches the network
    else:
        ingest(rebuild=args.rebuild)
