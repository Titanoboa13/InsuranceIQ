"""Central configuration for InsuranceIQ.

All "magic numbers", model names, and filesystem paths live here so they can be
reviewed and tuned in one place (CLAUDE.md Section 7: "No magic numbers"). Values
are read from environment variables (loaded via python-dotenv) with documented,
sensible defaults so the system runs without a fully populated `.env`.

Every value carries a short comment explaining *why* the default was chosen, so the
configuration is defensible in a technical interview.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load `.env` from the project root if present. Safe to call when the file is
# absent — real secrets never live in tracked files (CLAUDE.md Section 8).
load_dotenv()


def _get_str(name: str, default: str) -> str:
    """Return an environment string or its default."""
    return os.getenv(name, default)


def _get_int(name: str, default: int) -> int:
    """Return an environment integer or its default."""
    return int(os.getenv(name, str(default)))


def _get_float(name: str, default: float) -> float:
    """Return an environment float or its default."""
    return float(os.getenv(name, str(default)))


def _get_bool(name: str, default: bool) -> bool:
    """Return an environment flag ("true"/"1"/"yes", any case) or its default."""
    return os.getenv(name, str(default)).strip().lower() in {"true", "1", "yes"}


# --- Project paths -----------------------------------------------------------
# Resolve paths relative to the repo root so the app works regardless of the
# current working directory (CLI, Docker, tests).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Source-of-truth PDFs (gitignored binaries). Ingestion reads from here.
RAW_PDFS_PATH: Path = PROJECT_ROOT / _get_str("RAW_PDFS_PATH", "data/raw_pdfs")

# Persisted FAISS index — a build artifact, NOT source (ADR-5). Gitignored.
FAISS_INDEX_PATH: Path = PROJECT_ROOT / _get_str("FAISS_INDEX_PATH", "data/faiss_index")

# Where a server without an index downloads it from, and the SHA-256 it must have (see
# pipeline/index_bundle.py). Empty for local use.
INDEX_URL: str = _get_str("INDEX_URL", "")
INDEX_SHA256: str = _get_str("INDEX_SHA256", "")
INDEX_BUNDLE_PATH: Path = PROJECT_ROOT / "data" / "index_bundle.zip"

# Machine-readable insurance rules emitted by ingestion (Module 1).
BUSINESS_RULES_PATH: Path = PROJECT_ROOT / _get_str(
    "BUSINESS_RULES_PATH", "data/business_rules.json"
)

# Vectors of texts already embedded, so that re-ingestion pays only for new chunks. Gitignored.
EMBEDDING_CACHE_PATH: Path = PROJECT_ROOT / _get_str(
    "EMBEDDING_CACHE_PATH", "data/embedding_cache.sqlite3"
)

# Usage log for the monitoring page (SQLite; no question or answer text). Gitignored.
REQUEST_LOG_PATH: Path = PROJECT_ROOT / _get_str(
    "REQUEST_LOG_PATH", "data/request_log.sqlite3"
)

# --- Gemini models -----------------------------------------------------------
# Same provider for embeddings + generation simplifies ops (CLAUDE.md Section 3).
# Quotes are stripped because `docker run --env-file` and hosting dashboards keep them as part
# of the value, and the provider then rejects the key.
GEMINI_API_KEY: str = _get_str("GEMINI_API_KEY", "").strip().strip("\"'")

# current stable Gemini embedding model (text-embedding-004 was deprecated
# 2026-01-14); strong multilingual coverage incl. Turkish; 2048-token max input,
# which comfortably fits our chunks.
GEMINI_EMBEDDING_MODEL: str = _get_str(
    "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
)

# gemini-embedding-001 defaults to 3072 dims but supports Matryoshka (MRL)
# truncation; 768 keeps the FAISS index compact and search fast with negligible
# quality loss at this corpus size. FAISS infers dimension from the first vector,
# so nothing downstream hardcodes it.
EMBEDDING_DIMENSIONS: int = _get_int("EMBEDDING_DIMENSIONS", 768)

# Ingestion embeds at most this many chunks per minute. The Gemini free tier allows 100
# texts per minute; 90 leaves room for a few queries running alongside. Raise it on a
# paid tier to make ingestion faster.
EMBEDDING_TEXTS_PER_MINUTE: int = _get_int("EMBEDDING_TEXTS_PER_MINUTE", 90)

# The free tier also allows 30,000 tokens per minute, which long chunks reach first.
EMBEDDING_TOKENS_PER_MINUTE: int = _get_int("EMBEDDING_TOKENS_PER_MINUTE", 27_000)

# models/gemini-3.5-flash-lite: fast, low-cost generation, and the replacement the
# Gemini API itself names for gemini-2.5-flash, which now 404s for new API keys
# ("no longer available to new users"). A fresh clone without a .env override must
# therefore NOT fall back to 2.5-flash (or the retired 1.5-flash) (CLAUDE.md
# Section 11). Swap to a larger model via the env var if quality demands.
GEMINI_GENERATION_MODEL: str = _get_str(
    "GEMINI_GENERATION_MODEL", "models/gemini-3.5-flash-lite"
)

# Evaluation sends at most this many generation requests per minute. The Gemini free tier
# allows 15 (and 500 per day); 12 leaves room for a request arriving late in the previous
# window.
GENERATION_REQUESTS_PER_MINUTE: int = _get_int("GENERATION_REQUESTS_PER_MINUTE", 12)

# USD per 1M tokens, used only to estimate cost in evaluation reports. These are the paid
# standard rates for gemini-3.5-flash-lite (output includes thinking tokens), read on
# 2027-01-01 from https://ai.google.dev/gemini-api/docs/pricing. Update them together with
# the model.
GENERATION_INPUT_PRICE_PER_MTOK: float = _get_float("GENERATION_INPUT_PRICE_PER_MTOK", 0.30)
GENERATION_OUTPUT_PRICE_PER_MTOK: float = _get_float("GENERATION_OUTPUT_PRICE_PER_MTOK", 2.50)

# --- Chunking (ADR-1: structure-aware) ---------------------------------------
# 1000 chars ≈ one SEDDK article on average — large enough to keep an article's
# legal meaning intact, small enough to keep embeddings focused.
CHUNK_SIZE: int = _get_int("CHUNK_SIZE", 1000)

# 150-char overlap (~15%) preserves continuity across an article boundary that
# must be split, without excessive duplication inflating the index.
CHUNK_OVERLAP: int = _get_int("CHUNK_OVERLAP", 150)

# Split an oversized article at sentence ends instead of between any two words. Fewer slices
# open mid-sentence, but together with hybrid search it found less on the held-out questions;
# the context builder repairs cut sentences anyway by joining neighbouring slices.
SPLIT_AT_SENTENCES: bool = _get_bool("SPLIT_AT_SENTENCES", False)

# --- Retrieval ---------------------------------------------------------------
# top_k=8: the smallest value at which every article expected by the evaluation set reached
# the context (recall 0.91 at 5, 1.00 at 8). It averages ~1300 context tokens and never
# exceeds MAX_CONTEXT_TOKENS, even for comparisons, which use top_k per domain.
RETRIEVAL_TOP_K: int = _get_int("RETRIEVAL_TOP_K", 8)

# At most this many chunks from one article (or clause), so that a long one cannot fill
# all the slots. 3 still keeps the neighbouring parts of a split article together.
MAX_CHUNKS_PER_ARTICLE: int = _get_int("MAX_CHUNKS_PER_ARTICLE", 3)

# Cosine-similarity floor for "relevant" chunks (higher = more similar). Below this the
# system refuses rather than fabricates (ADR-3).
# Measured on the 20 evaluation questions plus 6 extra ones: every article needed for an
# answer scored >= 0.668, while off-topic questions peaked at 0.60-0.69. The bands
# overlap, so no cutoff separates them cleanly. 0.65 keeps all the needed context and
# still rejects clearly unrelated questions without an LLM call; for the rest, the
# generator's grounded refusal is the real guard. Re-measure if the embedding model or
# the chunking changes.
SIMILARITY_THRESHOLD: float = _get_float("SIMILARITY_THRESHOLD", 0.65)

# Combine the vector ranking with a keyword (BM25) ranking. Off because it did not hold up:
# better than vector search on the tuning questions, worse on the held-out ones (README).
HYBRID_SEARCH: bool = _get_bool("HYBRID_SEARCH", False)

# Keyword search compares only the first characters of each word. Turkish puts its suffixes
# at the end ("sigortacının", "sigortacıya"), so a fixed prefix is a dependency-free stemmer.
KEYWORD_PREFIX_CHARS: int = _get_int("KEYWORD_PREFIX_CHARS", 5)

# Let the LLM reorder the best candidates before the final top_k are kept. Costs a second LLM
# call per question, so it stays off unless the measurements justify it.
RERANK: bool = _get_bool("RERANK", False)

# How many candidates the reranker reads: about 2.5 times the final top_k.
RERANK_CANDIDATES: int = _get_int("RERANK_CANDIDATES", 20)

# --- Output guardrails -------------------------------------------------------
# Minimum lexical-overlap fraction between an answer and the retrieved context for
# the grounding backstop to consider the answer "supported" (ADR-3). The backstop
# refuses only when an answer BOTH resolves to no citation AND falls below this
# overlap with the context — so a genuinely grounded answer that merely missed the
# citation format is kept, not refused. This is a heuristic floor, not a guarantee;
# 0.30 keeps clearly-paraphrased-from-context answers while still catching content
# that has little to do with the retrieved articles.
GROUNDING_OVERLAP_MIN: float = _get_float("GROUNDING_OVERLAP_MIN", 0.30)

# --- Input guardrails --------------------------------------------------------
# Hard cap on user query length at the guardrail boundary (CLAUDE.md Section 8:
# "length caps" on all user input). 500 chars comfortably fits a real insurance
# question while bounding cost and blunting prompt-stuffing; over-long input is
# truncated, not rejected, so legitimate long questions still get an answer.
MAX_QUERY_CHARS: int = _get_int("MAX_QUERY_CHARS", 500)

# --- Context builder ---------------------------------------------------------
# Cap on context tokens fed to the generator. Protects cost/latency and forces
# deliberate selection over dumping every retrieved chunk (Module 2).
MAX_CONTEXT_TOKENS: int = _get_int("MAX_CONTEXT_TOKENS", 4000)

# --- API serving -------------------------------------------------------------
API_HOST: str = _get_str("API_HOST", "0.0.0.0")
API_PORT: int = _get_int("API_PORT", 8000)

# Limits for a public demo, where all visitors share one Gemini quota. 0 = no limit, the
# default, because a local installation has one user.
QUESTIONS_PER_VISITOR_HOUR: int = _get_int("QUESTIONS_PER_VISITOR_HOUR", 0)
QUESTIONS_PER_DAY: int = _get_int("QUESTIONS_PER_DAY", 0)

# Take the visitor's address from X-Forwarded-For. Only correct behind a hosting platform's
# proxy; without one, anybody could send the header and dodge the limit.
TRUST_PROXY_HEADERS: bool = _get_bool("TRUST_PROXY_HEADERS", False)

# The built web UI (Next.js static export). Served by the API when present, so a deployment
# is a single container.
WEB_UI_PATH: Path = PROJECT_ROOT / _get_str("WEB_UI_PATH", "web/out")
# Base URL the UI uses to reach the API. Defaults to a local run; docker-compose.yml
# overrides it with the compose service name.
API_BASE_URL: str = _get_str("API_BASE_URL", "http://localhost:8000")
