"""Provider boundary for Gemini embeddings (CLAUDE.md Section 3).

This module is the SINGLE place where an embedding client is constructed. Ingestion
and the future retriever both import :func:`get_embeddings`, so the embedding
provider (model, dimension, auth) can be swapped here without touching pipeline
logic. Keeping the boundary thin is what makes the "swap the provider" claim in the
tech-stack table true rather than aspirational.

No key is hardcoded: the API key is read from :mod:`pipeline.config`, which in turn
reads it from the environment / ``.env`` (CLAUDE.md Section 8).
"""

from __future__ import annotations

import logging

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from pipeline import config

logger = logging.getLogger(__name__)


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Build the one Gemini embeddings client used across ingestion and retrieval.

    Why a factory and not a module-level singleton: constructing the client reads
    the API key, so deferring construction to a call keeps imports side-effect-free
    and lets tests import this module without a key present.

    Matryoshka (MRL) truncation: ``gemini-embedding-001`` defaults to 3072 dims but
    can emit a shorter vector via ``output_dimensionality``. We request
    ``EMBEDDING_DIMENSIONS`` (768) to keep the FAISS index compact. Older
    ``langchain-google-genai`` releases (e.g. 2.0.4) don't expose that field and
    would *silently ignore* an extra kwarg — emitting full-size vectors without
    error. So we probe the model's declared fields and only pass the parameter when
    it is genuinely supported; otherwise we log a warning and fall back to the model
    default rather than crash (the index still works, just at the default dimension).

    Returns:
        A configured :class:`GoogleGenerativeAIEmbeddings` instance.

    Raises:
        ValueError: If ``GEMINI_API_KEY`` is empty — fail fast with an actionable
            message instead of surfacing an opaque auth error on the first API call.
    """
    if not config.GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is empty. Set GEMINI_API_KEY in .env "
            "(see .env.example) before running embedding/ingestion."
        )

    kwargs: dict[str, object] = {
        "model": config.GEMINI_EMBEDDING_MODEL,
        "google_api_key": config.GEMINI_API_KEY,
    }

    # Only pass output_dimensionality when the installed client actually declares it;
    # passing it to a version that doesn't would be a no-op, leaving us silently on
    # the 3072-dim default while believing we'd truncated to 768.
    if "output_dimensionality" in GoogleGenerativeAIEmbeddings.model_fields:
        kwargs["output_dimensionality"] = config.EMBEDDING_DIMENSIONS
        logger.info(
            "Embeddings: %s @ %d dims (MRL truncation requested).",
            config.GEMINI_EMBEDDING_MODEL,
            config.EMBEDDING_DIMENSIONS,
        )
    else:
        logger.warning(
            "Installed langchain-google-genai does not support "
            "'output_dimensionality'; falling back to the %s model-default "
            "dimension instead of %d. Upgrade the package to enable MRL truncation.",
            config.GEMINI_EMBEDDING_MODEL,
            config.EMBEDDING_DIMENSIONS,
        )

    return GoogleGenerativeAIEmbeddings(**kwargs)
