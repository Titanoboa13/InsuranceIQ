"""Module 2 — Generator (Gemini generation boundary, CLAUDE.md Section 5).

Responsibility: turn a user question into a Turkish answer that is *grounded only* in
the retrieved SEDDK context, carrying citations (ADR-2) and refusing rather than
fabricating when the context is insufficient (ADR-3 — the core anti-hallucination
contract).

This module reuses the existing pipeline boundaries rather than duplicating them:
:func:`pipeline.retriever.retrieve` for search and
:func:`pipeline.context_builder.build_context` for the source-labeled context block.
:func:`get_generation_model` is the SINGLE place a chat LLM is constructed (mirroring
:func:`pipeline.embeddings.get_embeddings`), so the provider stays swappable and
mockable in tests (ADR-4). The API key is read only from :mod:`pipeline.config`,
never hardcoded (CLAUDE.md Section 8).

Model note: ``GEMINI_GENERATION_MODEL`` defaults to a Gemini flash model that may be
retired over time (just as ``text-embedding-004`` was). If a generation call fails
with a "model not found / not supported" error, set ``GEMINI_GENERATION_MODEL`` in
``.env`` to a current Gemini flash model and re-run — no code change is needed.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from pipeline import config
from pipeline.context_builder import ContextBundle, build_context
from pipeline.retriever import retrieve

logger = logging.getLogger(__name__)

# Canonical Turkish refusal. Used both as the instruction the model is told to emit
# when context is insufficient AND as the short-circuit answer when retrieval is
# empty, so the refusal contract reads identically on both paths (ADR-3).
REFUSAL_MESSAGE = "Bu bilgi sağlanan belgelerde bulunmamaktadır."

# Low temperature: this is a factual, grounded task. We want faithfulness to the
# source articles, not creative paraphrase that could drift from the legal text.
_GENERATION_TEMPERATURE = 0.1

# Model names we know belong to older Gemini lines that may already be retired. Used
# only to surface a helpful warning — we never rewrite the user's configured model to
# a name we cannot verify exists.
_POSSIBLY_RETIRED_PREFIXES = ("gemini-1.", "gemini-2.", "gemini-pro")

# The grounded system prompt (Turkish). It hard-codes the non-negotiable rules:
# grounding-only, mandatory citation by article, answering from any relevant provision,
# refusal-over-fabrication, and a plain-but-accurate Turkish answer. Rule 3 exists because
# smaller models otherwise refuse whenever the wording differs or coverage is conditional. Kept as a module constant so tests and reviewers
# can inspect the exact contract sent to the model.
SYSTEM_PROMPT = (
    "Sen, Türk sigortacılık mevzuatına ilişkin resmi Genel Şartlar belgelerine "
    "dayanarak soruları yanıtlayan bir asistansın.\n\n"
    "Kurallar:\n"
    "1. Yalnızca aşağıda [Kaynak N] etiketleriyle verilen bağlamı kullan. Kendi "
    "genel bilgini ASLA kullanma ve bağlamda olmayan hiçbir bilgiyi ekleme.\n"
    "2. Yanıtında dayandığın kaynağı/kaynakları, her kaynak başlığında gösterilen "
    "madde etiketiyle ve PARANTEZ içinde belirt (örneğin \"(Kasko A.1)\"). "
    "\"Kaynak N\" gibi numara yazmak yerine her zaman bu parantezli madde biçimini "
    "kullan.\n"
    "3. Bağlamda soruyla ilgili bir hüküm varsa yanıtı o hükme dayandır. Soru gündelik "
    "dille sorulmuş, hüküm ise farklı sözcüklerle yazılmış olabilir. Teminat bir koşula "
    "bağlıysa (örneğin ek sözleşme veya kloz) koşulu belirt. Soru birden çok sigortayı "
    "karşılaştırıyorsa her birine ilişkin hükmü ayrı ayrı açıkla.\n"
    "4. Bağlamda soruyu yanıtlayan hiçbir hüküm yoksa, SADECE "
    f"şu cümleyle yanıt ver: \"{REFUSAL_MESSAGE}\" ve başka hiçbir şey yazma. "
    "Tahmin etme, genel bilgiye başvurma.\n"
    "5. Önce soruyu tam bir cümleyle doğrudan yanıtla (evet/hayır sorularında açıkça "
    "\"Evet\" veya \"Hayır\" de), kaynağı cümlenin sonuna ekle. Yalnızca kaynak yazma.\n"
    "6. Yanıtını Türkçe, kısa ve bir poliçe sahibinin anlayabileceği sade bir dille "
    "ver; ancak hukuki doğruluğu koru.\n"
)


@dataclass
class GeneratedAnswer:
    """A grounded answer plus the metadata guardrails/evaluation need downstream.

    Attributes:
        answer: The Turkish answer text (or the refusal sentence).
        sources: Citations actually backing the answer, taken from the context bundle.
            Empty on any refusal — a refusal cites nothing.
        refused: True when the system declined for insufficient/absent context (ADR-3),
            or when the input was empty.
        used_chunk_count: How many retrieved chunks fed the context (0 on refusal/empty).
        input_tokens: Prompt tokens billed for this answer (0 if no LLM call was made).
        output_tokens: Reply tokens billed for this answer, thinking tokens included.
    """

    answer: str
    sources: list[dict] = field(default_factory=list)
    refused: bool = False
    used_chunk_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


def get_generation_model() -> ChatGoogleGenerativeAI:
    """Build the one Gemini chat model used for grounded generation.

    Single LLM provider boundary (mirrors :func:`pipeline.embeddings.get_embeddings`):
    constructing the client here keeps the provider swappable and lets tests mock this
    one function instead of patching network internals.

    Why a low temperature: grounded legal Q&A rewards faithfulness over creativity, so
    we pin ``temperature=0.1`` to keep answers close to the cited source text.

    Returns:
        A configured :class:`ChatGoogleGenerativeAI` instance.

    Raises:
        ValueError: If ``GEMINI_API_KEY`` is empty — fail fast with an actionable
            message rather than surfacing an opaque auth error on the first call.
    """
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is empty. Set GEMINI_API_KEY in .env "
            "(see .env.example) before running generation."
        )

    model_name = config.GEMINI_GENERATION_MODEL
    # Cheap, offline heuristic: warn (don't fail, don't rewrite) if the configured
    # model belongs to an older line that may already be retired. We can't verify the
    # current catalogue offline, so we let the real call surface a definitive error.
    if model_name.removeprefix("models/").startswith(_POSSIBLY_RETIRED_PREFIXES):
        logger.warning(
            "GEMINI_GENERATION_MODEL=%r is from an older Gemini line that may be "
            "retired. If generation fails with a model-not-found error, set "
            "GEMINI_GENERATION_MODEL in .env to a current Gemini flash model.",
            model_name,
        )

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=config.GEMINI_API_KEY,
        temperature=_GENERATION_TEMPERATURE,
    )


def build_prompt(question: str, bundle: ContextBundle) -> list[BaseMessage]:
    """Assemble the grounded system + human messages for the chat model.

    The system message carries the non-negotiable grounding/citation/refusal rules
    (see :data:`SYSTEM_PROMPT`); the human message supplies the source-labeled context
    block and the question, so the model sees exactly which [Kaynak N] it may rely on.

    Args:
        question: Validated user question.
        bundle: The assembled context (its ``context_text`` holds the [Kaynak N] blocks).

    Returns:
        ``[SystemMessage, HumanMessage]`` ready to pass to ``model.invoke``.
    """
    human = (
        f"Bağlam:\n{bundle.context_text}\n\n"
        f"Soru: {question}\n\n"
        "Yukarıdaki bağlama dayanarak yanıtla."
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=human)]


def message_text(message: BaseMessage) -> str:
    """Return a model reply as plain text.

    Newer Gemini models sometimes split one reply into a list of parts instead of a
    single string, so ``message.content`` cannot be used as text directly.
    """
    content = message.content
    if isinstance(content, str):
        return content.strip()
    parts = [p if isinstance(p, str) else p.get("text", "") for p in content or []]
    return "".join(parts).strip()


def token_usage(message: BaseMessage) -> tuple[int, int]:
    """Return the ``(input, output)`` token counts reported by the provider.

    Output is derived from the total because thinking tokens are billed as output but are
    not part of the reported reply tokens. Missing usage data counts as zero.
    """
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens", 0)
    return input_tokens, max(usage.get("total_tokens", 0) - input_tokens, 0)


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float:
    """Estimate the generation cost at the configured paid rates (USD).

    Query embeddings are left out: a question is a few dozen tokens, about 1% of the cost
    of an answer.
    """
    return (
        input_tokens * config.GENERATION_INPUT_PRICE_PER_MTOK
        + output_tokens * config.GENERATION_OUTPUT_PRICE_PER_MTOK
    ) / 1_000_000


def _is_refusal(answer_text: str) -> bool:
    """Return True if the model's answer is (essentially) the configured refusal.

    Why substring + case-fold rather than exact equality: the model is told to emit
    the refusal sentence "and nothing else", but small variations (trailing
    whitespace/punctuation) shouldn't defeat detection. We match the core phrase so a
    refusal is reliably classified and its citations cleared.
    """
    normalized = answer_text.strip().casefold()
    return REFUSAL_MESSAGE.casefold() in normalized


def _generate(messages: list[BaseMessage], on_text: Callable[[str], None] | None) -> BaseMessage:
    """Call the model, passing the reply on piece by piece if someone is listening."""
    model = get_generation_model()
    if on_text is None:
        return model.invoke(messages)
    reply = None
    for piece in model.stream(messages):
        reply = piece if reply is None else reply + piece
        content = piece.content
        # Not message_text(): it strips, which would glue the words of two pieces together.
        text = content if isinstance(content, str) else "".join(
            p if isinstance(p, str) else p.get("text", "") for p in content
        )
        if text:
            on_text(text)
    if reply is None:
        raise RuntimeError("The model returned an empty stream.")
    return reply


def answer_with_context(
    question: str, k: int | None = None, on_text: Callable[[str], None] | None = None
) -> tuple[GeneratedAnswer, ContextBundle]:
    """Answer ``question`` AND return the context bundle the answer was built from.

    Same flow/behaviour as :func:`answer`, but it also hands back the
    :class:`ContextBundle` so a caller (e.g. the guardrails wrapper) can reuse the
    exact same retrieval+context instead of re-running ``retrieve`` + ``build_context``
    — one embedding/FAISS round-trip per question, not two.

    Flow: validate input → retrieve → build context → (refuse without an LLM call if
    the context is empty) → generate → classify refusal. Two paths deliberately skip
    the API entirely to save cost and latency: an empty question, and empty retrieval
    context (nothing relevant was found, so there is nothing to ground an answer in).

    Args:
        question: Raw user question.
        k: Optional retrieval top-k override (passed through to ``retrieve``).
        on_text: Receives the reply while it is being written. That text has not passed the
            output guardrails yet, so a caller must replace it with the final result.

    Returns:
        ``(result, bundle)``. On the empty-question short-circuit the bundle is an empty
        :class:`ContextBundle`; on the empty-context refusal it is the empty bundle that
        ``build_context`` produced. ``result.refused`` is True whenever we decline.
    """
    if not question or not question.strip():
        logger.info("Empty question received; returning prompt to enter one (no API call).")
        result = GeneratedAnswer(
            answer="Lütfen bir soru girin.", sources=[], refused=True, used_chunk_count=0
        )
        return result, ContextBundle(context_text="")

    chunks = retrieve(question, k=k)
    bundle = build_context(chunks)

    # Retrieval-empty refusal: no relevant context means nothing to ground on, so we
    # refuse WITHOUT spending an LLM call (ADR-3).
    if bundle.used_chunk_count == 0:
        logger.info(
            "No grounded context (q_len=%d); refusing without LLM call. model=%s",
            len(question),
            config.GEMINI_GENERATION_MODEL,
        )
        result = GeneratedAnswer(
            answer=REFUSAL_MESSAGE, sources=[], refused=True, used_chunk_count=0
        )
        return result, bundle

    response = _generate(build_prompt(question, bundle), on_text)
    answer_text = message_text(response)
    input_tokens, output_tokens = token_usage(response)

    refused = _is_refusal(answer_text)
    sources = [] if refused else bundle.sources

    logger.info(
        "Generation: q_len=%d used_chunks=%d refused=%s model=%s",
        len(question),
        bundle.used_chunk_count,
        refused,
        config.GEMINI_GENERATION_MODEL,
    )
    result = GeneratedAnswer(
        answer=answer_text,
        sources=sources,
        refused=refused,
        used_chunk_count=bundle.used_chunk_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    return result, bundle


def answer(question: str, k: int | None = None) -> GeneratedAnswer:
    """Answer ``question`` grounded only in retrieved SEDDK context, or refuse (ADR-3).

    Thin wrapper over :func:`answer_with_context` that drops the bundle, preserving this
    function's existing public signature and behaviour with zero duplicated logic.

    Args:
        question: Raw user question.
        k: Optional retrieval top-k override (passed through to ``retrieve``).

    Returns:
        A :class:`GeneratedAnswer`. ``refused=True`` whenever the system declines.
    """
    return answer_with_context(question, k)[0]


def _main() -> None:
    """Minimal manual smoke test against the REAL API: ``python -m pipeline.generator "<soru>"``."""
    import sys

    logging.basicConfig(level=logging.INFO)
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print('Usage: python -m pipeline.generator "<soru>"')
        return

    result = answer(question)
    print(result.answer)
    if result.refused or not result.sources:
        print("(reddedildi)")
    else:
        print("\nKaynaklar:")
        for src in result.sources:
            title = f" — {src['title']}" if src.get("title") else ""
            print(f"  - {src['document_type']} {src['article_id']}{title}")


if __name__ == "__main__":
    _main()
