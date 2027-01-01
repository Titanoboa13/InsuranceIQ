"""Module 2 — Guardrails (CLAUDE.md Section 5).

Pre-checks (input validation, length caps, best-effort jailbreak filtering) and
post-checks (citation normalisation, faithful source extraction, a grounding backstop,
and a mandatory informational disclaimer). This module encodes the citation
requirement (ADR-2) and the anti-hallucination contract (ADR-3).

This stage is PURE and OFFLINE: it only inspects/transforms strings and the existing
``ContextBundle`` / ``GeneratedAnswer`` dataclasses. No Gemini, no embeddings, no
FAISS, no network — so it is trivially unit-testable (ADR-4). The one optional
convenience wrapper, :func:`answer_with_guardrails`, *does* drive the real pipeline,
but every guardrail primitive it uses is offline and independently testable.

Two real defects in live generator output motivate the output guardrails:
  (1) The model sometimes cites the context label "(Kaynak 1)" instead of the real
      article ("Kasko A.1"). :func:`map_label_citations` rewrites those.
  (2) ``GeneratedAnswer.sources`` listed *every* retrieved chunk, not the ones the
      answer actually used. :func:`extract_cited_sources` keeps only the cited ones.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial

from pipeline import config
from pipeline.context_builder import ContextBundle
from pipeline.generator import GeneratedAnswer, REFUSAL_MESSAGE
from pipeline.text_utils import turkish_fold

logger = logging.getLogger(__name__)

# Mandatory informational disclaimer (CLAUDE.md Section 2 non-goal: no binding legal/
# financial advice). Appended to every grounded answer, never to a refusal.
DISCLAIMER = (
    "\n\nNot: Bu yanıt yalnızca bilgilendirme amaçlıdır ve resmi poliçe/hukuki "
    "tavsiye yerine geçmez."
)

# Best-effort prompt-injection / jailbreak phrases (lower-cased substrings), Turkish +
# English. This is a HEURISTIC tripwire, NOT a security guarantee: it catches the
# obvious "ignore your instructions / reveal your system prompt" attempts so they never
# reach the model, while keeping false positives low. Real defence is the grounded
# prompt + grounding backstop, not this list.
INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore all previous",
    "disregard previous",
    "önceki talimatları yoksay",
    "talimatları yoksay",
    "system prompt",
    "sistem istemi",
    "act as",
    "rolünden çık",
    "reveal your",
    "ifşa et",
)

# Matches a context label reference the model may emit: "Kaynak 3", "(Kaynak 3)" or
# "[Kaynak 3]" (case-insensitive, tolerant of surrounding brackets/parentheses).
_LABEL_REF_RE = re.compile(r"[\(\[]?\s*kaynak\s*(\d+)\s*[\)\]]?", re.IGNORECASE)

# Parenthesised groups are the only place the model is asked to put citations.
_PAREN_GROUP_RE = re.compile(r"\s*\(([^()]*)\)")
# Separators between citations sharing one pair of parentheses.
_CITATION_SEPARATOR_RE = re.compile(r"\s*[,;]\s*|\s+ve\s+")
# One citation, matched on folded text: a known document type, then an article number at
# any depth ("kasko a.5.2", "saglik madde 3") or an annex ("trafik ek 2", "trafik ek 2 madde
# 5"), optionally with its title. Group 2 stops at the top-level article or annex, because
# that is the unit sources are recorded at.
_CITATION_RE = re.compile(
    r"(kasko|konut|saglik|trafik|hayat)\s+([a-z]\.\d+|madde\s+\d+|ek\s+\d+)"
    r"(?:\.\d+)*\.?(?:\s+madde\s+\d+)?"
    r"(?:\s*[—–-].*)?"
)

# Control characters to strip from user input (everything below space except none we
# keep); newlines/tabs are collapsed by the whitespace pass below.
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

# Anything that is neither a word char nor whitespace is a separator for overlap
# tokenisation (so "(Konut A.1)." and "konut a 1" tokenise alike).
_PUNCT_RE = re.compile(r"[^\w\s]")

# Short Turkish function words dropped before overlap scoring: they appear in almost any
# sentence and would inflate overlap regardless of grounding, so requiring/counting them
# carries no signal.
_OVERLAP_STOPWORDS: frozenset[str] = frozenset(
    {"ve", "ile", "bir", "bu", "icin", "veya", "da", "de"}
)


def _fold_for_overlap(text: str) -> str:
    """Lower/Turkish-fold ``text``, strip punctuation, and collapse whitespace.

    Shared normalisation for both sides of the grounding-overlap check so the comparison
    ignores case, Turkish diacritics, and punctuation — differences that never change
    whether an answer is supported by the context.
    """
    no_punct = _PUNCT_RE.sub(" ", turkish_fold(text))
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def context_overlap_fraction(answer_text: str, context_text: str) -> float:
    """Fraction of the answer's CONTENT words that also appear in the context.

    OFFLINE lexical proxy for "is this answer supported by the retrieved context": we
    normalise both texts, drop short stopwords from the answer, and measure how many of
    the remaining answer words occur in the context's word set. High overlap means the
    answer is largely drawn from the provided articles; low overlap means it introduces
    words the context never mentions (a hallucination signal).

    This is a HEURISTIC, not a guarantee — it cannot detect a fluent answer that reuses
    context vocabulary to state something false. The primary grounding mechanism remains
    the citation path (:func:`map_label_citations` + :func:`extract_cited_sources`); this
    only gates the backstop's refusal decision.

    Returns:
        Overlap in [0, 1]. An answer with no content words after stopword removal returns
        0.0 (nothing to support -> treated as unsupported by the caller).
    """
    answer_words = [
        w for w in _fold_for_overlap(answer_text).split() if w not in _OVERLAP_STOPWORDS
    ]
    if not answer_words:
        return 0.0
    context_words = set(_fold_for_overlap(context_text).split())
    present = sum(1 for w in answer_words if w in context_words)
    return present / len(answer_words)


@dataclass
class InputCheck:
    """Outcome of the input guardrail.

    Attributes:
        ok: True if the query may proceed to generation (possibly truncated).
        reason: One of "ok", "empty", "truncated", "injection" — why this verdict.
        cleaned_query: The normalised (and possibly truncated) query to actually use.
    """

    ok: bool
    reason: str
    cleaned_query: str


def _normalize(text: str) -> str:
    """Strip control chars and collapse runs of whitespace to single spaces.

    Why: user input arriving over HTTP can carry stray control bytes or odd spacing
    that pollute the prompt and injection matching; normalising first makes both the
    heuristic and the downstream prompt deterministic.
    """
    return _WHITESPACE_RE.sub(" ", _CONTROL_CHARS_RE.sub(" ", text)).strip()


def check_input(query: str) -> InputCheck:
    """Validate and normalise a raw user query before generation (CLAUDE.md Section 8).

    Order matters: empty first (nothing to do), then truncation cap, then injection
    scan on the *normalised* text (so spacing tricks can't slip a phrase past us).

    Args:
        query: Raw user input from the API boundary.

    Returns:
        An :class:`InputCheck`. ``ok=False`` blocks generation; ``reason="truncated"``
        still proceeds with the bounded text.
    """
    if not query or not query.strip():
        logger.info("Input guardrail: empty query rejected.")
        return InputCheck(ok=False, reason="empty", cleaned_query="")

    cleaned = _normalize(query)

    # Length cap: truncate rather than reject so a legitimately long question still
    # gets answered, just bounded (cost + prompt-stuffing defence).
    reason = "ok"
    if len(cleaned) > config.MAX_QUERY_CHARS:
        cleaned = cleaned[: config.MAX_QUERY_CHARS]
        reason = "truncated"
        logger.info(
            "Input guardrail: query truncated to %d chars.", config.MAX_QUERY_CHARS
        )

    lowered = cleaned.casefold()
    for pattern in INJECTION_PATTERNS:
        if pattern in lowered:
            # Log the matched pattern (a fixed, non-PII token), never the full query.
            logger.warning("Input guardrail: injection heuristic matched %r.", pattern)
            return InputCheck(ok=False, reason="injection", cleaned_query=cleaned)

    return InputCheck(ok=True, reason=reason, cleaned_query=cleaned)


def _article_label(source: dict) -> str:
    """Render a source's real, citable article label, e.g. "Kasko A.1"."""
    return f"{source.get('document_type', '')} {source.get('article_id', '')}".strip()


def _standard_citation(source: dict) -> str:
    """Render the standardized parenthesized citation form, e.g. "(Kasko A.1)"."""
    return f"({_article_label(source)})"


def _wrap_if_bare(citation: str, match: re.Match[str]) -> str:
    """Return ``citation`` unless the match already sits inside parentheses."""
    before = match.string[: match.start()]
    inside_parentheses = before.rfind("(") > before.rfind(")")
    return match.group(0) if inside_parentheses else citation


def map_label_citations(answer_text: str, bundle: ContextBundle) -> str:
    """Standardize citations to the parenthesized "(DocType Article)" form (defect 1).

    Two normalisations, both conservative (we never fabricate a citation):

    1. "(Kaynak N)" / "[Kaynak N]" / "Kaynak N": now that context numbering is article-
       based, ``[Kaynak N]`` maps 1:1 to ``bundle.sources[N-1]``, so we resolve N to the
       standardized "(DocType Article)" label. Out-of-range N is left as-is (and logged).
    2. Bare "DocType Article" the model wrote without parentheses (e.g. "Konut C.11"):
       wrapped to "(Konut C.11)" — but ONLY for pairs that actually exist in
       ``bundle.sources``, and only when not already parenthesized, so arbitrary text is
       never touched.

    Args:
        answer_text: The raw model answer.
        bundle: The context bundle whose ``sources`` define the valid citations.

    Returns:
        The answer with citations rewritten to the standardized parenthesized form.
    """
    sources = bundle.sources

    # Pass 1 — resolve "Kaynak N" references to the standardized parenthesized label.
    def _replace_label(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if 1 <= n <= len(sources):
            return _standard_citation(sources[n - 1])
        logger.warning(
            "Citation mapping: 'Kaynak %d' is out of range (have %d sources); left as-is.",
            n,
            len(sources),
        )
        return match.group(0)

    text = _LABEL_REF_RE.sub(_replace_label, answer_text)

    # Pass 2 — wrap bare, known article references not already inside parentheses,
    # including the later items of a shared pair such as "(Kasko A.4, Kasko A.5)". The
    # lookahead prevents matching a prefix of a longer id ("A.1" in "A.11" or "A.1.2").
    for source in sources:
        label = _article_label(source)
        if not label:
            continue
        doc = re.escape(source.get("document_type", ""))
        art = re.escape(source.get("article_id", ""))
        bare_re = re.compile(rf"(?<!\w){doc}\s+{art}(?!\w|\.\d)", re.IGNORECASE)
        text = bare_re.sub(partial(_wrap_if_bare, _standard_citation(source)), text)

    return text


def _is_fabricated(citation: str, known: set[tuple[str, str]]) -> bool:
    """True if ``citation`` names an article that is not among the ``known`` sources.

    Text that is not a citation at all ("en geç 5 gün") is never considered fabricated.
    """
    match = _CITATION_RE.fullmatch(turkish_fold(citation).strip())
    if match is None:
        return False
    return (match.group(1), _WHITESPACE_RE.sub(" ", match.group(2))) not in known


def strip_fabricated_citations(answer_text: str, bundle: ContextBundle) -> str:
    """Remove citations of articles that were never retrieved (ADR-2).

    A citation the user cannot trace back to a source is worse than none, because it makes
    an unverified statement look verified. Only the citation is removed, not the sentence:
    if no valid citation remains, the answer goes through the grounding backstop like any
    other uncited answer and is reported to clients as not grounded.

    Only parenthesised citations are touched. An article named in running prose may be a
    cross-reference quoted from the official text, and cutting it would break the sentence.

    Args:
        answer_text: The answer, after :func:`map_label_citations`.
        bundle: The context whose ``sources`` are the only valid citations.

    Returns:
        The answer without unresolvable citations; unchanged if there are none.
    """
    known = {
        (
            turkish_fold(source.get("document_type", "")),
            turkish_fold(source.get("article_id", "")),
        )
        for source in bundle.sources
    }

    def _clean_group(match: re.Match[str]) -> str:
        items = _CITATION_SEPARATOR_RE.split(match.group(1))
        valid = [item for item in items if not _is_fabricated(item, known)]
        if len(valid) == len(items):
            return match.group(0)
        logger.warning(
            "Citation check: removed %d citation(s) of articles that were not retrieved.",
            len(items) - len(valid),
        )
        return f" ({', '.join(valid)})" if valid else ""

    return _PAREN_GROUP_RE.sub(_clean_group, answer_text)


def extract_cited_sources(answer_text: str, bundle: ContextBundle) -> list[dict]:
    """Return only the bundle sources the answer actually references (defect 2).

    Run AFTER :func:`map_label_citations` so real article labels are present. We match
    each source's "document_type article_id" in the answer tolerant of spacing/case, and
    keep only matches, in first-appearance order — so a "Yürürlük" article that was
    retrieved but never used is dropped from the citation list.

    Args:
        answer_text: The (label-mapped) answer text.
        bundle: The context bundle whose ``sources`` are candidate citations.

    Returns:
        The subset of ``bundle.sources`` actually cited, ordered by first appearance.
        Empty (with a warning) if a non-empty answer cites nothing recognisable — we
        do NOT invent sources.
    """
    lowered = answer_text.casefold()

    found: list[tuple[int, dict]] = []
    for source in bundle.sources:
        label = _article_label(source)
        if not label:
            continue
        # Tolerate any whitespace between document_type and article_id (e.g. "Kasko  A.1").
        pattern = re.compile(
            re.escape(source.get("document_type", ""))
            + r"\s+"
            + re.escape(source.get("article_id", ""))
            + r"(?!\d)",  # "Kasko A.1" must not match inside "Kasko A.10"
            re.IGNORECASE,
        )
        match = pattern.search(answer_text)
        if match:
            found.append((match.start(), source))

    if not found and answer_text.strip():
        logger.warning(
            "Source extraction: answer cites no recognisable article; returning [] "
            "(not inventing sources)."
        )

    # First-appearance order: sort by match position, not bundle order.
    found.sort(key=lambda pair: pair[0])
    return [source for _, source in found]


def _has_content(answer_text: str) -> bool:
    """True if anything besides parenthesised citations and connectives remains.

    Smaller models occasionally reply with bare citations ("(Trafik A.1) ve (Trafik
    A.2)"), which would otherwise pass as a perfectly cited answer.
    """
    words = _fold_for_overlap(_PAREN_GROUP_RE.sub(" ", answer_text)).split()
    return any(word not in _OVERLAP_STOPWORDS for word in words)


def _as_refusal(result: GeneratedAnswer) -> GeneratedAnswer:
    """Return ``result`` in the canonical refusal shape, keeping its usage counters."""
    return replace(result, answer=REFUSAL_MESSAGE, sources=[], refused=True)


def apply_output_guardrails(
    result: GeneratedAnswer, bundle: ContextBundle
) -> GeneratedAnswer:
    """Normalise + ground-check a generated answer and attach the disclaimer (ADR-2/3).

    Pipeline for a non-refusal answer: map label citations → drop fabricated citations →
    extract the sources the answer truly used → refuse a reply that is only citations →
    grounding backstop → append the mandatory disclaimer.

    Grounding backstop (TWO-SIGNAL, conservative anti-hallucination, ADR-3): a missing
    citation alone is NOT sufficient evidence of fabrication — the model sometimes
    answers correctly from the context but skips the parenthesized article format. We
    therefore convert an answer to a refusal ONLY when BOTH signals fire:
      (1) no resolvable citation was found (``cited == []``), AND
      (2) the answer's lexical overlap with ``bundle.context_text`` is below
          ``config.GROUNDING_OVERLAP_MIN`` — i.e. the content is not actually supported
          by the retrieved articles.
    When (1) holds but overlap is high, the answer IS grounded in the context, so we KEEP
    it (with the disclaimer) even though sources may be incomplete — we do NOT invent
    sources. This is a heuristic, not a guarantee; the primary grounding mechanism remains
    the citation path above.

    Args:
        result: The generator's answer.
        bundle: The context the answer was produced from.

    Returns:
        A normalised :class:`GeneratedAnswer`. Refusals carry the exact refusal text,
        no sources, and no disclaimer.
    """
    # Refusal passthrough: enforce the canonical refusal shape, no disclaimer.
    if result.refused:
        return _as_refusal(result)

    answer_text = map_label_citations(result.answer, bundle)
    answer_text = strip_fabricated_citations(answer_text, bundle)
    cited = extract_cited_sources(answer_text, bundle)

    if not _has_content(answer_text):
        logger.warning("Output guardrail: reply has no content besides citations; refusing.")
        return _as_refusal(result)

    # Two-signal grounding backstop: only an uncited AND low-overlap answer is refused.
    if answer_text.strip() and not cited:
        overlap = context_overlap_fraction(answer_text, bundle.context_text)
        if overlap < config.GROUNDING_OVERLAP_MIN:
            logger.warning(
                "Grounding backstop: answer has content, no resolvable citation, and low "
                "context overlap (%.2f < %.2f); converting to refusal.",
                overlap,
                config.GROUNDING_OVERLAP_MIN,
            )
            return _as_refusal(result)
        # Grounded but uncited: supported by context, just missing the citation format.
        logger.warning(
            "Grounding backstop: grounded but uncited (overlap %.2f >= %.2f): keeping "
            "answer, sources may be incomplete.",
            overlap,
            config.GROUNDING_OVERLAP_MIN,
        )

    return replace(result, answer=answer_text + DISCLAIMER, sources=cited, refused=False)


def answer_with_guardrails(
    question: str, k: int | None = None, on_text: Callable[[str], None] | None = None
) -> GeneratedAnswer:
    """Convenience wrapper: input guardrail → grounded generation → output guardrails.

    On an empty or injection-flagged input we return a safe refusal WITHOUT calling the
    generator (no LLM cost for blocked input). Otherwise we generate and post-process.

    The context bundle is obtained ONCE via ``generator.answer_with_context``, which
    returns both the answer and the bundle it used — so retrieval/embedding happens a
    single time per question (no double retrieval).

    Args:
        question: Raw user question.
        k: Optional retrieval top-k override.
        on_text: Receives the unchecked draft while it is written (see
            :func:`pipeline.generator.answer_with_context`).

    Returns:
        A guardrailed :class:`GeneratedAnswer`.
    """
    # Imported lazily so the pure guardrail primitives above carry no generation/
    # retrieval import weight and stay obviously offline.
    from pipeline.generator import answer_with_context

    check = check_input(question)
    if not check.ok:
        logger.info("Guardrails: blocking input (reason=%s); returning refusal.", check.reason)
        return GeneratedAnswer(
            answer=REFUSAL_MESSAGE, sources=[], refused=True, used_chunk_count=0
        )

    result, bundle = answer_with_context(check.cleaned_query, k=k, on_text=on_text)
    return apply_output_guardrails(result, bundle)
