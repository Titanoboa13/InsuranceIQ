"""Module 3 — Evaluation Pipeline (CLAUDE.md Section 5, Module 3).

Responsibility: run the REAL system over the human-authored ground-truth set
(``evaluation/ground_truth.json``) and score each answer for refusal correctness,
retrieval recall, answer correctness, faithfulness to the sources, and latency; then
aggregate (overall + per-category), estimate cost, and write a timestamped JSON report to
``evaluation/results/``.

This is an OFFLINE *driver* script, not a unit test (Section 9): when executed it WILL
make live Gemini calls (query embeddings inside retrieval + one generation per answered
item). It deliberately REUSES the real pipeline entrypoint
:func:`pipeline.guardrails.answer_with_guardrails` (input guard → retrieve once →
generate → output guard) rather than re-implementing any pipeline logic, so the numbers
reflect exactly what a user would get. The only extra call it makes is a direct
:func:`pipeline.retriever.retrieve` per answerable item, to measure *raw* (pre-
generation) retrieval recall and thus separate "the retriever never found the article"
from "the generator found but didn't cite it".

Cost discipline (Section 8 / Module 3): use ``--limit N`` for a cheap smoke test before
spending the full quota. Answer correctness defaults to the offline tiered string matcher
(LLM-free). The optional ``--llm-judge`` flag scores answerable items by semantic
entailment and checks every given answer against its sources, via the SAME Gemini boundary
(up to two extra LLM calls per item); it is strictly opt-in, so the default run incurs no
judge cost and reports no hallucination rate. All LLM calls are paced to
``GENERATION_REQUESTS_PER_MINUTE``, outside the timed section, so waiting for the quota
never counts as latency.

The scoring helpers (Turkish-folding normaliser, tiered answer matcher, recall math)
are PURE and OFFLINE, so they are unit-tested in ``tests/test_pipeline.py`` with mocks —
no network, no API key.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache, partial
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from pipeline import config
from pipeline.context_builder import build_context
from pipeline.embedding_cache import CachedEmbeddings
from pipeline.generator import (  # noqa: F401 (REFUSAL_MESSAGE re-exported by contract)
    GeneratedAnswer,
    REFUSAL_MESSAGE,
    estimate_cost_usd,
    get_generation_model,
    message_text,
)
from pipeline.guardrails import DISCLAIMER, answer_with_guardrails, check_input
from pipeline.retriever import RetrievedChunk, load_index, retrieve
from pipeline.text_utils import turkish_fold

logger = logging.getLogger(__name__)

# Ground-truth dataset and results directory.
GROUND_TRUTH_PATH: Path = config.PROJECT_ROOT / "evaluation" / "ground_truth.json"
RESULTS_DIR: Path = config.PROJECT_ROOT / "evaluation" / "results"

# The five authored categories. Used to drive the per-category breakdown in a stable,
# documented order regardless of dataset ordering.
CATEGORIES: tuple[str, ...] = (
    "factual",
    "multi_doc",
    "conditional",
    "out_of_scope",
    "clause",
)

# "tuning" questions may be used to choose settings; "test" questions only to report how the
# chosen settings do on questions that did not influence them.
SPLITS: tuple[str, ...] = ("tuning", "test")

# Tier-(b) token-overlap acceptance: a key fact whose content words are >=70% present in
# the answer is treated as conveyed even if the exact phrase isn't a substring. Chosen as
# a deliberately conservative fallback to the strict substring check, so paraphrase that
# keeps the salient terms still counts, but a half-missing fact does not.
TOKEN_OVERLAP_THRESHOLD: float = 0.7

# Turkish function words dropped before token-overlap scoring: they carry no factual
# signal, so requiring them would punish legitimate paraphrase. Kept small and explicit.
STOPWORDS: frozenset[str] = frozenset(
    {"ve", "ile", "bir", "bu", "icin", "olan", "da", "de", "ya", "veya", "ile", "mi"}
)

_WS_RE = re.compile(r"\s+")
# Anything that is neither a word char nor whitespace -> treated as a separator, so
# "2 yıl." and "(Kasko C.10)" normalise without trailing punctuation noise.
_PUNCT_RE = re.compile(r"[^\w\s]")


# --- Pure scoring helpers (offline, unit-tested) -----------------------------


def normalize_text(text: str) -> str:
    """Normalise free text for tolerant matching: fold, strip punctuation, squeeze spaces.

    Used on BOTH the system answer and the authored key fact so the comparison ignores
    case, Turkish diacritics, punctuation, and incidental whitespace — differences that
    never change meaning for our grounded-answer check.
    """
    folded = turkish_fold(text)
    no_punct = _PUNCT_RE.sub(" ", folded)
    return _WS_RE.sub(" ", no_punct).strip()


def normalize_label(label: str) -> str:
    """Normalise an article citation label (e.g. "Trafik A.1") for set comparison.

    Tolerant of case, Turkish diacritics, and spacing so "Sağlık Madde 1" built from
    ``document_type``+``article_id`` compares equal to the authored "Sağlık Madde 1".
    Punctuation inside ids (the dot in "A.1") is preserved — only case/space/diacritics
    are folded — because the dot distinguishes "A.1" from "A11".
    """
    return _WS_RE.sub(" ", turkish_fold(label)).strip()


def answer_satisfies(answer: str, must_contain: str) -> tuple[bool, str]:
    """Tiered check that ``answer`` conveys the authored key fact ``must_contain``.

    Deliberately NOT an LLM judge (cost + determinism): a two-tier lexical check that is
    fully reproducible and offline-testable.

    Tiers:
      (a) normalized substring — both sides folded/de-punctuated; if the key fact is a
          substring of the answer -> match. Catches the common exact/near-exact case.
      (b) token-overlap fallback — split the key fact into content words (stopwords
          dropped); if >= ``TOKEN_OVERLAP_THRESHOLD`` of them appear among the answer's
          tokens -> match. Catches faithful paraphrase that keeps the salient terms.
      otherwise -> no match.

    Returns:
        ``(satisfied, tier)`` where ``tier`` is "substring" | "token_overlap" | "miss" —
        the tier is reported so a reviewer can see *how* a fact was credited.
    """
    norm_answer = normalize_text(answer)
    norm_key = normalize_text(must_contain)

    # Tier (a): strict (but normalised) substring.
    if norm_key and norm_key in norm_answer:
        return True, "substring"

    # Tier (b): content-word overlap against the answer's token set (membership, not
    # substring, to avoid crediting accidental sub-word hits).
    content_words = [w for w in norm_key.split() if w not in STOPWORDS]
    if content_words:
        answer_tokens = set(norm_answer.split())
        present = sum(1 for w in content_words if w in answer_tokens)
        if present / len(content_words) >= TOKEN_OVERLAP_THRESHOLD:
            return True, "token_overlap"

    return False, "miss"


def compute_retrieval_recall(
    expected_articles: list[str], actual_labels: list[str]
) -> float | None:
    """Fraction of expected article labels present among the actually-surfaced labels.

    ``recall = |expected ∩ actual| / |expected|`` with both sides normalised via
    :func:`normalize_label` (tolerant of case/space/diacritics). Returns ``None`` when
    there are no expected articles (the refusal items): recall is undefined there, and
    those items are scored solely by refusal correctness.
    """
    if not expected_articles:
        return None
    expected_norm = {normalize_label(a) for a in expected_articles}
    actual_norm = {normalize_label(a) for a in actual_labels}
    hit = len(expected_norm & actual_norm)
    return hit / len(expected_norm)


def compute_evidence_recall(evidence: dict[str, str], context_text: str) -> float | None:
    """Share of the sentences an expected answer rests on that reached the prompt whole.

    Stricter than article recall: of a long article the wrong slices may be retrieved, and
    then the article counts as found although the answer is not in the prompt. Whitespace is
    ignored, because line breaks in the PDF are arbitrary. ``None`` without evidence.
    """
    if not evidence:
        return None
    context = _WS_RE.sub("", context_text)
    found = sum(_WS_RE.sub("", quote) in context for quote in evidence.values())
    return found / len(evidence)


# Strict Turkish judging prompt. The judge decides ONE thing — does the answer convey
# the key fact in meaning — and must reply with a single machine-parseable token. We keep
# it as a module constant so the exact contract sent to the model is reviewable, and so a
# reviewer can see we explicitly forbid judging style/completeness/extra info (only
# semantic entailment of the key fact, the failure mode the tiered matcher gets wrong:
# "iki yılda" vs "2 yıl.", "kapsanmaz" vs "teminat dışıdır").
JUDGE_SYSTEM_PROMPT = (
    "Sen tarafsız bir değerlendirme yargıcısın. Görevin TEK bir şeye karar vermek: "
    "verilen CEVAP, verilen ANAHTAR BİLGİ'yi anlam olarak içeriyor (ifade ediyor veya "
    "gerektiriyor) mu?\n\n"
    "Kurallar:\n"
    "1. SADECE anlamı değerlendir. Üslubu, eksiksizliği, uzunluğu veya fazladan bilgiyi "
    "DİKKATE ALMA.\n"
    "2. Kelimesi kelimesine eşleşme arama. Eş anlamlı, sayıyla/yazıyla veya farklı "
    "ifade edilmiş olsa bile anlam aynıysa CEVAP, ANAHTAR BİLGİ'yi içeriyor say "
    "(örneğin \"iki yılda\" = \"2 yıl\"; \"kapsanmaz\" = \"teminat dışıdır\").\n"
    "3. CEVAP, ANAHTAR BİLGİ'yi anlamca içeriyorsa SADECE \"EVET\" yaz; içermiyorsa "
    "SADECE \"HAYIR\" yaz.\n"
    "4. Yanıtın YALNIZCA tek bir kelime olsun: EVET veya HAYIR. Başka hiçbir şey, hiçbir "
    "açıklama veya noktalama ekleme."
)


def _judge_human_prompt(answer: str, must_contain: str) -> str:
    """Render the per-item judging message (key fact + answer + the forced-format ask)."""
    return (
        f"ANAHTAR BİLGİ:\n{must_contain}\n\n"
        f"CEVAP:\n{answer}\n\n"
        "CEVAP bu ANAHTAR BİLGİ'yi anlamca içeriyor mu? Sadece EVET veya HAYIR."
    )


# Faithfulness judging prompt: is EVERYTHING the answer says backed by the text the
# generator was given? This is a different question from correctness: an answer can convey
# the key fact and still add an invented condition, and that is a hallucination.
FAITHFULNESS_SYSTEM_PROMPT = (
    "Sen titiz bir doğruluk denetçisisin. Görevin TEK bir şeye karar vermek: verilen "
    "CEVAP'taki bütün bilgiler, verilen BAĞLAM tarafından destekleniyor mu?\n\n"
    "Kurallar:\n"
    "1. SADECE BAĞLAM'a bak. Kendi genel bilgini kullanma; gerçekte doğru olsa bile "
    "BAĞLAM'da dayanağı olmayan bilgi desteklenmiyor sayılır.\n"
    "2. Farklı sözcüklerle yazılmış, özetlenmiş veya BAĞLAM'dan doğrudan çıkan ifadeler "
    "destekleniyor sayılır. Cevabın eksik veya kısa olması sorun değildir.\n"
    "3. BAĞLAM'da bulunmayan ya da BAĞLAM ile çelişen tek bir bilgi (süre, tutar, koşul, "
    "kapsam, istisna, madde numarası) varsa cevap desteklenmiyor sayılır.\n"
    "4. Dayanak yalnızca belli bir koşulda geçerliyse ve cevap bu koşulu atlıyor, "
    "değiştiriyor veya genişletiyorsa cevap desteklenmiyor sayılır.\n\n"
    "Önce cevaptaki her iddiayı ayrı bir satırda yaz; yanına BAĞLAM'daki dayanağını ve o "
    "dayanağın bağlı olduğu koşulu kısaca belirt. Sonra, tek başına son satıra kararını "
    "yaz: \"KARAR: EVET\" (her şey destekleniyor) veya \"KARAR: HAYIR\"."
)


def _ask_judge(system_prompt: str, human_prompt: str) -> tuple[bool | None, str]:
    """Ask the judge a yes/no question and return ``(verdict, full reply)``.

    The verdict is read from the last line, optionally written as "KARAR: ...", so a prompt
    may ask for reasoning first. It is ``None`` if there is no usable verdict.

    Drives the SAME provider boundary as generation via :func:`get_generation_model` (no
    new client; its temperature 0.1 keeps verdicts near-deterministic). A judge failure
    must never crash the run, so errors and unparseable replies are logged and returned as
    ``None`` for the caller to handle.

    Verdicts are parsed via :func:`normalize_text` so the dotted/dotless-i hazard cannot
    defeat detection ("HAYIR" and "hayır" both fold to "hayir").
    """
    try:
        response = get_generation_model().invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=human_prompt)]
        )
        reply = message_text(response)
    except Exception as exc:  # noqa: BLE001 — a judge failure must not crash the run.
        logger.warning("LLM judge call failed (%s: %s).", type(exc).__name__, exc)
        return None, ""

    last_line = normalize_text(reply.splitlines()[-1]) if reply else ""
    verdict = {"evet": True, "hayir": False}.get(last_line.removeprefix("karar "))
    if verdict is None:
        logger.warning("LLM judge returned an unparseable verdict %r.", last_line)
    return verdict, reply


def judge_faithfulness(answer: str, context_text: str) -> tuple[bool | None, str]:
    """Decide whether every statement in ``answer`` is supported by ``context_text``.

    Limitation: the judge is the same model that wrote the answer, so it may share its
    blind spots; read the per-item transcripts before trusting a rate of zero.

    Returns:
        ``(verdict, reasoning)``: True if fully supported, False if anything is not
        (a hallucination), or ``None`` when the judge gave no usable verdict. There is no
        lexical fallback: word overlap cannot detect an invented condition, so a guess
        would hide the missing verdict.
    """
    # The disclaimer is added by the guardrails, not taken from the documents.
    answer = answer.removesuffix(DISCLAIMER)
    return _ask_judge(
        FAITHFULNESS_SYSTEM_PROMPT,
        f"BAĞLAM:\n{context_text}\n\nCEVAP:\n{answer}\n\n"
        "CEVAP'taki bütün bilgiler BAĞLAM tarafından destekleniyor mu?",
    )


def _judge_with_tier(answer: str, must_contain: str) -> tuple[bool, str]:
    """LLM-judge the answer, returning ``(verdict, tier_label)`` with a tiered fallback.

    On a clean ``EVET``/``HAYIR`` the tier is ``"llm_judge"``. Without a usable verdict
    we fall back to the offline tiered matcher, tagging the tier
    ``"llm_judge_fallback_<tier>"`` so the report stays transparent about how the item was
    actually scored.
    """
    verdict, _ = _ask_judge(JUDGE_SYSTEM_PROMPT, _judge_human_prompt(answer, must_contain))
    if verdict is not None:
        return verdict, "llm_judge"

    logger.warning("No judge verdict; falling back to tiered matcher.")
    satisfied, tier = answer_satisfies(answer, must_contain)
    return satisfied, f"llm_judge_fallback_{tier}"


def llm_judge(answer: str, must_contain: str) -> bool:
    """Decide via an LLM whether ``answer`` semantically conveys the key fact ``must_contain``.

    Opt-in alternative to the tiered string matcher (enabled by ``--llm-judge``): it
    checks semantic *entailment* rather than string overlap, which the tiered matcher
    gets wrong for valid Turkish paraphrase ("iki yılda" vs "2 yıl."). Reuses the
    existing Gemini boundary (:func:`get_generation_model`) — no new client.

    Limitation: the judge is itself an LLM and therefore NOT infallible — it can
    misjudge edge cases, so verdicts are a strong signal, not ground truth. On any judge
    failure it falls back to the deterministic tiered matcher (see :func:`_judge_with_tier`).

    Returns:
        True iff the answer conveys the key fact (or the tiered fallback says so).
    """
    return _judge_with_tier(answer, must_contain)[0]


def _percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (``pct`` in [0,1]) without a numpy dependency.

    Why hand-rolled: we only need p50/p95 over <=20 latencies; pulling in numpy for that
    would violate the "no heavy deps" guidance (CLAUDE.md Section 10).
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * pct
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return ordered[int(k)]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _mean(values: list[float]) -> float | None:
    """Mean, or ``None`` for an empty list (so empty categories report N/A, not 0.0)."""
    return sum(values) / len(values) if values else None


# --- Dataclasses -------------------------------------------------------------


@dataclass
class EvalItem:
    """One authored ground-truth item (mirrors the ``ground_truth.json`` schema).

    ``evidence`` maps an expected article to the sentence the expected answer rests on,
    quoted verbatim; ``tests/test_ground_truth.py`` checks the quotes against the PDFs.
    """

    id: int
    category: str
    question: str
    expected_articles: list[str]
    should_refuse: bool
    answer_must_contain: str
    split: str = "tuning"
    evidence: dict[str, str] = field(default_factory=dict)


@dataclass
class ItemResult:
    """Per-item evaluation outcome, serialised verbatim into the report's ``per_item``."""

    id: int
    category: str
    question: str
    should_refuse: bool
    refused: bool
    refusal_correct: bool
    expected_articles: list[str]
    cited_articles: list[str]
    retrieval_recall: float | None
    retrieval_recall_raw: float | None
    raw_retrieved_articles: list[str]
    answer_correct: bool | None
    answer_match_tier: str
    answer_must_contain: str
    answer: str
    latency_seconds: float
    used_chunk_count: int
    generation_call_made: bool
    # Whether the answer is fully supported by its sources; None for refusals and when no
    # judge verdict exists. ``faithfulness_judged`` tells those two apart.
    faithful: bool | None = None
    faithfulness_judged: bool = False
    faithfulness_reasoning: str = ""
    evidence_recall: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0


class RequestPacer:
    """Spaces LLM calls evenly so a run stays inside the provider's per-minute quota.

    Even spacing rather than bursts: a 429 would make the client retry with backoff inside
    the timed section and inflate the measured latency.
    """

    def __init__(self, requests_per_minute: int) -> None:
        self._interval = 60 / requests_per_minute
        self._next_slot = 0.0

    def wait(self) -> None:
        """Block until the next request may be sent."""
        delay = self._next_slot - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next_slot = time.monotonic() + self._interval


def _no_wait() -> None:
    """Default pacing: none (tests, or a paid tier with a high quota)."""


# --- IO + per-item evaluation ------------------------------------------------


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> list[EvalItem]:
    """Load and validate the authored ground-truth set into typed :class:`EvalItem`s.

    Fails fast with an actionable message if the file is missing or an item is malformed
    — a silent schema drift here would corrupt every downstream metric.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Ground-truth dataset not found at {path}. Author it first "
            "(see evaluation/ground_truth.json)."
        )

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"{path} must contain a JSON array of items.")

    items: list[EvalItem] = []
    for entry in raw:
        items.append(
            EvalItem(
                id=int(entry["id"]),
                category=str(entry["category"]),
                question=str(entry["question"]),
                expected_articles=list(entry["expected_articles"]),
                should_refuse=bool(entry["should_refuse"]),
                answer_must_contain=str(entry["answer_must_contain"]),
                split=str(entry["split"]),
                evidence=dict(entry["evidence"]),
            )
        )
    logger.info("Loaded %d ground-truth items from %s", len(items), path)
    return items


def _cited_labels(result: GeneratedAnswer) -> list[str]:
    """Render the labels the system actually CITED, as "<document_type> <article_id>".

    These are the post-guardrail sources — exactly what the user sees — so cited-recall
    measures the citations that survived generation + the output guardrail.
    """
    return [
        f"{s.get('document_type', '')} {s.get('article_id', '')}".strip()
        for s in result.sources
    ]


def evaluate_item(
    item: EvalItem,
    use_llm_judge: bool = False,
    wait_for_quota: Callable[[], None] = _no_wait,
    fetch_chunks: Callable[[str], list[RetrievedChunk]] | None = None,
) -> ItemResult:
    """Run the real pipeline on one item and score it.

    Calls :func:`answer_with_guardrails` ONCE (timed for latency) — the single real
    pipeline path. Where the retrieved articles are needed for scoring, it additionally
    calls :func:`retrieve` directly (untimed): for raw recall, so a low cited recall can be
    attributed to the generator (found but not cited) or the retriever (never found), and
    to rebuild the context the answer is checked against.

    Args:
        item: The ground-truth item to evaluate.
        use_llm_judge: When True, answer correctness for ANSWERABLE items is decided by
            the LLM judge (semantic entailment) instead of the tiered string matcher (the
            deciding method is recorded in ``answer_match_tier``), and every answer given,
            including one that should have been a refusal, is checked for faithfulness.
        wait_for_quota: Called before each LLM request, outside the timed section.
        fetch_chunks: Used for the untimed retrieval; defaults to :func:`retrieve`. A
            repeated run passes a cached version to save embedding quota.

    Returns:
        A fully-scored :class:`ItemResult`.
    """
    wait_for_quota()
    start = time.perf_counter()
    result = answer_with_guardrails(item.question)
    latency = time.perf_counter() - start

    answerable = not item.should_refuse
    # A refusal states nothing, so there is nothing to check against the sources.
    check_faithfulness = use_llm_judge and not result.refused
    fetch_chunks = fetch_chunks or retrieve
    raw_chunks = fetch_chunks(item.question) if answerable or check_faithfulness else []

    # Recall and answer correctness are undefined for items that should be refused; those
    # are scored by refusal correctness alone.
    cited = _cited_labels(result)
    raw_labels: list[str] = []
    satisfied: bool | None = None
    tier = "n/a"
    if answerable:
        raw_labels = [f"{c.document_type} {c.article_id}".strip() for c in raw_chunks]
        if use_llm_judge:
            wait_for_quota()
            satisfied, tier = _judge_with_tier(result.answer, item.answer_must_contain)
        else:
            satisfied, tier = answer_satisfies(result.answer, item.answer_must_contain)

    context_text = build_context(raw_chunks).context_text
    faithful: bool | None = None
    reasoning = ""
    if check_faithfulness:
        wait_for_quota()
        faithful, reasoning = judge_faithfulness(result.answer, context_text)

    scored = ItemResult(
        id=item.id,
        category=item.category,
        question=item.question,
        should_refuse=item.should_refuse,
        refused=result.refused,
        refusal_correct=result.refused == item.should_refuse,
        expected_articles=item.expected_articles,
        cited_articles=cited,
        retrieval_recall=compute_retrieval_recall(item.expected_articles, cited),
        retrieval_recall_raw=compute_retrieval_recall(item.expected_articles, raw_labels),
        raw_retrieved_articles=raw_labels,
        answer_correct=satisfied,
        answer_match_tier=tier,
        answer_must_contain=item.answer_must_contain,
        answer=result.answer,
        latency_seconds=latency,
        used_chunk_count=result.used_chunk_count,
        generation_call_made=result.used_chunk_count > 0,
        faithful=faithful,
        faithfulness_judged=check_faithfulness,
        faithfulness_reasoning=reasoning,
        evidence_recall=compute_evidence_recall(item.evidence, context_text),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
    logger.info(
        "Item %d (%s): refused=%s refusal_correct=%s recall_cited=%s recall_raw=%s "
        "answer_correct=%s tier=%s faithful=%s latency=%.2fs",
        scored.id, scored.category, scored.refused, scored.refusal_correct,
        scored.retrieval_recall, scored.retrieval_recall_raw, satisfied, tier, faithful,
        latency,
    )
    return scored


# --- Aggregation -------------------------------------------------------------


def _subset_metrics(results: list[ItemResult]) -> dict:
    """Compute the metric block (refusal/answer/recall/latency) over a result subset.

    Shared by the overall aggregate and each per-category breakdown so the math is
    defined in exactly one place. ``None`` is used wherever a metric is undefined for the
    subset (e.g. answer accuracy over a category with no answerable items).
    """
    if not results:
        return {
            "n": 0,
            "refusal_accuracy": None,
            "answer_accuracy": None,
            "retrieval_recall_mean": None,
            "retrieval_recall_raw_mean": None,
            "evidence_recall_mean": None,
            "hallucination_rate": None,
            "latency": {"mean": None, "p50": None, "p95": None},
        }

    refusal_flags = [1.0 if r.refusal_correct else 0.0 for r in results]
    # Answerable-only sub-metrics.
    answer_flags = [1.0 if r.answer_correct else 0.0 for r in results if r.answer_correct is not None]
    recall_cited = [r.retrieval_recall for r in results if r.retrieval_recall is not None]
    recall_raw = [r.retrieval_recall_raw for r in results if r.retrieval_recall_raw is not None]
    evidence = [r.evidence_recall for r in results if r.evidence_recall is not None]
    unsupported = [0.0 if r.faithful else 1.0 for r in results if r.faithful is not None]
    latencies = [r.latency_seconds for r in results]

    return {
        "n": len(results),
        "refusal_accuracy": _mean(refusal_flags),
        "answer_accuracy": _mean(answer_flags),
        "retrieval_recall_mean": _mean(recall_cited),
        "retrieval_recall_raw_mean": _mean(recall_raw),
        "evidence_recall_mean": _mean(evidence),
        # Share of the answers given (refusals excluded) that say something their sources
        # do not support.
        "hallucination_rate": _mean(unsupported),
        "latency": {
            "mean": _mean(latencies),
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
        },
    }


def aggregate(results: list[ItemResult], items: list[EvalItem]) -> dict:
    """Roll per-item results into overall + per-category metrics and a cost block.

    The estimated cost covers answering only, from the token counts the provider reported;
    judge calls exist only in evaluation, so they are counted but not priced.

    Call counts (Module 3): a generation call happens iff the pipeline had non-empty
    context to ground on (``used_chunk_count > 0``); input-blocked and empty-context
    refusals spend 0 generation calls. Retrievals = one pipeline retrieval per item that
    passes the input guard, plus the direct retrieval we run per answerable item and per
    answer checked for faithfulness.

    Args:
        results: Per-item outcomes.
        items: The source items (used to count pipeline retrievals via the input guard
            without re-running the network).

    Returns:
        A JSON-ready dict with ``overall``, ``per_category``, and ``cost_proxy``.
    """
    overall = _subset_metrics(results)
    overall["n_answerable"] = sum(1 for r in results if not r.should_refuse)
    overall["n_refusal_expected"] = sum(1 for r in results if r.should_refuse)
    # Reported next to the rate, so a missing judge verdict cannot pass unnoticed.
    overall["n_answers_checked"] = sum(1 for r in results if r.faithful is not None)
    overall["n_hallucinated"] = sum(1 for r in results if r.faithful is False)

    per_category: dict[str, dict] = {}
    for cat in CATEGORIES:
        subset = [r for r in results if r.category == cat]
        if subset:
            per_category[cat] = _subset_metrics(subset)

    # Cost proxy.
    generation_calls = sum(1 for r in results if r.generation_call_made)
    # Pipeline retrieves once per item that clears the input guard (offline check, no
    # network) — mirrors exactly when answer_with_guardrails reaches retrieval.
    pipeline_retrievals = sum(1 for it in items if check_input(it.question).ok)
    # Mirrors when evaluate_item retrieves directly: once per question, however often the
    # question is repeated.
    raw_retrievals = len(
        {r.id for r in results if not r.should_refuse or r.faithfulness_judged}
    )
    # A judge call was made for every item scored by the judge (clean verdict OR
    # fallback), detectable by its tier label. 0 when --llm-judge is off, and always
    # <= the number of answerable items (refusal items are never judged).
    judge_calls = sum(1 for r in results if r.answer_match_tier.startswith("llm_judge"))
    input_tokens = sum(r.input_tokens for r in results)
    output_tokens = sum(r.output_tokens for r in results)
    cost_usd = estimate_cost_usd(input_tokens, output_tokens)

    cost_proxy = {
        "generation_calls": generation_calls,
        "pipeline_retrievals": pipeline_retrievals,
        "raw_retrievals": raw_retrievals,
        "total_retrievals": pipeline_retrievals + raw_retrievals,
        "judge_calls": judge_calls,
        "faithfulness_judge_calls": sum(1 for r in results if r.faithfulness_judged),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "estimated_cost_usd": cost_usd,
        "estimated_cost_usd_per_question": cost_usd / len(results) if results else None,
    }

    return {"overall": overall, "per_category": per_category, "cost_proxy": cost_proxy}


def summarize_runs(runs: list[list[ItemResult]]) -> dict:
    """Show how much the metrics move when the same questions are asked again.

    Generation is not deterministic, so one run can look better or worse by luck. A question
    whose verdicts differ between runs is unstable, even if the average looks fine.
    """
    verdicts: dict[int, set[tuple]] = {}
    for result in (r for run in runs for r in run):
        verdicts.setdefault(result.id, set()).add(
            (result.refused, result.answer_correct, result.faithful)
        )
    names = ("refusal_accuracy", "answer_accuracy", "retrieval_recall_mean", "hallucination_rate")
    per_run = [_subset_metrics(run) for run in runs]
    return {
        "n_runs": len(runs),
        "per_run": [{name: metrics[name] for name in names} for metrics in per_run],
        "unstable_items": sorted(id_ for id_, seen in verdicts.items() if len(seen) > 1),
    }


# --- Reporting ---------------------------------------------------------------


def write_results(
    aggregate_block: dict, results: list[ItemResult], complete: bool = True
) -> Path:
    """Persist a timestamped JSON report (metrics + per-category + full per-item) to disk.

    Args:
        aggregate_block: The metrics.
        results: Per-item outcomes, of all runs.
        complete: False if the run stopped early, so its numbers are never quoted.

    Returns:
        The path written. The ``evaluation/results/`` dir is gitignored (build output).
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = "" if complete else "_partial"
    out_path = RESULTS_DIR / f"eval_{timestamp}{suffix}.json"

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "complete": complete,
        "config": {
            "generation_model": config.GEMINI_GENERATION_MODEL,
            "embedding_model": config.GEMINI_EMBEDDING_MODEL,
            "retrieval_top_k": config.RETRIEVAL_TOP_K,
            "similarity_threshold": config.SIMILARITY_THRESHOLD,
            "hybrid_search": config.HYBRID_SEARCH,
            "generation_input_price_per_mtok": config.GENERATION_INPUT_PRICE_PER_MTOK,
            "generation_output_price_per_mtok": config.GENERATION_OUTPUT_PRICE_PER_MTOK,
        },
        "aggregate": aggregate_block,
        "per_item": [asdict(r) for r in results],
    }
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("Wrote evaluation report to %s", out_path)
    return out_path


def _fmt(value: float | None) -> str:
    """Format a metric for the console table: 3 decimals, or 'n/a' when undefined."""
    return "n/a" if value is None else f"{value:.3f}"


def print_summary(aggregate_block: dict) -> None:
    """Print a concise per-category + overall summary table to stdout."""
    overall = aggregate_block["overall"]
    per_category = aggregate_block["per_category"]
    cost = aggregate_block["cost_proxy"]

    header = (
        f"{'category':<13} {'n':>3} {'refusal':>8} {'answer':>8} "
        f"{'recall':>8} {'recall_r':>9} {'halluc':>8} {'lat_mean':>9} {'lat_p95':>8}"
    )
    print("\n" + header)
    print("-" * len(header))

    def _row(name: str, block: dict) -> str:
        lat = block["latency"]
        return (
            f"{name:<13} {block['n']:>3} "
            f"{_fmt(block['refusal_accuracy']):>8} {_fmt(block['answer_accuracy']):>8} "
            f"{_fmt(block['retrieval_recall_mean']):>8} {_fmt(block['retrieval_recall_raw_mean']):>9} "
            f"{_fmt(block['hallucination_rate']):>8} "
            f"{_fmt(lat['mean']):>9} {_fmt(lat['p95']):>8}"
        )

    for cat in CATEGORIES:
        if cat in per_category:
            print(_row(cat, per_category[cat]))
    print("-" * len(header))
    print(_row("OVERALL", overall))

    runs = aggregate_block["runs"]
    if runs["n_runs"] > 1:
        for name in runs["per_run"][0]:
            values = ", ".join(_fmt(run[name]) for run in runs["per_run"])
            print(f"{name} per run: {values}")
        print(f"Questions whose result changed between runs: {runs['unstable_items']}")

    print(
        f"\nAnswers checked against sources: {overall['n_answers_checked']}, "
        f"unsupported: {overall['n_hallucinated']}"
        f"\nEstimated cost: ${cost['estimated_cost_usd']:.5f} "
        f"({cost['input_tokens']} input + {cost['output_tokens']} output tokens, "
        "judge excluded)"
        f"\nCalls: generation_calls={cost['generation_calls']} "
        f"pipeline_retrievals={cost['pipeline_retrievals']} "
        f"raw_retrievals={cost['raw_retrievals']} "
        f"total_retrievals={cost['total_retrievals']} "
        f"judge_calls={cost['judge_calls']} "
        f"faithfulness_judge_calls={cost['faithfulness_judge_calls']}"
    )


def run_evaluation(
    limit: int | None = None,
    use_llm_judge: bool = False,
    split: str | None = None,
    repeat: int = 1,
) -> dict:
    """Orchestrate a full (or limited) evaluation run: load → evaluate → aggregate → write.

    Args:
        limit: If set, evaluate only the first N items (cheap smoke test before the full
            quota spend).
        use_llm_judge: If True, score answer correctness for answerable items with the
            LLM judge (semantic entailment) instead of the tiered string matcher, and
            check every answer against its sources. Adds up to two LLM calls per item; the
            default (False) is LLM-judge-free.
        split: Evaluate only this split ("tuning" or "test"); None means both.
        repeat: How many times to ask every question. The metrics cover all runs.

    Returns:
        The aggregate block (also persisted to disk and printed).

    Raises:
        Exception: Whatever stopped the run (usually an exhausted quota). The results so
            far are written first, marked incomplete, and the runs that did finish get a
            report of their own.
    """
    items = [i for i in load_ground_truth() if split is None or i.split == split]
    if limit is not None:
        items = items[:limit]
        logger.info("Limiting evaluation to first %d item(s).", len(items))
    if use_llm_judge:
        logger.info("LLM judge ENABLED: answerable items scored by semantic entailment.")

    pacer = RequestPacer(config.GENERATION_REQUESTS_PER_MINUTE)
    # The untimed retrieval may use cached vectors; the timed one must pay for the embedding
    # like a real question, or the latency would look better than it is.
    fetch_chunks = lru_cache(maxsize=None)(
        partial(retrieve, index=load_index(CachedEmbeddings()))
    )
    runs: list[list[ItemResult]] = []
    try:
        for _ in range(repeat):
            runs.append([])
            for item in items:
                runs[-1].append(
                    evaluate_item(item, use_llm_judge, pacer.wait, fetch_chunks)
                )
    except BaseException:  # Ctrl+C included: the answers so far cost quota.
        path = write_results({}, [r for run in runs for r in run], complete=False)
        logger.error("Evaluation stopped early; partial results are in %s", path)
        finished = [run for run in runs if len(run) == len(items)]
        if finished:
            _report(finished, items)
        raise

    return _report(runs, items)


def _report(runs: list[list[ItemResult]], items: list[EvalItem]) -> dict:
    """Aggregate, save and print completed runs; an interrupted evaluation keeps them too."""
    results = [r for run in runs for r in run]
    aggregate_block = aggregate(results, items * len(runs))
    aggregate_block["runs"] = summarize_runs(runs)

    out_path = write_results(aggregate_block, results)
    print_summary(aggregate_block)
    print(f"\nFull report: {out_path}")
    return aggregate_block


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI args for ``python -m pipeline.evaluator``."""
    parser = argparse.ArgumentParser(
        description="Run InsuranceIQ evaluation over the ground-truth set (live API)."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Evaluate only the first N items (cheap smoke test before the full run).",
    )
    parser.add_argument(
        "--split",
        choices=SPLITS,
        help="Evaluate only the questions used for choosing settings (tuning) or the "
        "held-out ones (test). Default: both.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="Ask every question N times and report which results change.",
    )
    parser.add_argument(
        "--llm-judge",
        action="store_true",
        help="Score answerable items with an LLM judge (semantic entailment) instead of "
        "the tiered string matcher, and check every answer against its sources "
        "(hallucination rate). Adds up to two LLM calls per item.",
    )
    return parser.parse_args(argv)


def _main() -> None:
    """CLI entrypoint. WARNING: a real run makes live Gemini calls (embeddings + generation)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    run_evaluation(args.limit, args.llm_judge, args.split, args.repeat)


if __name__ == "__main__":
    _main()
