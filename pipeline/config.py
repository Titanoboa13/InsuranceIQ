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


# --- Project paths -----------------------------------------------------------
# Resolve paths relative to the repo root so the app works regardless of the
# current working directory (CLI, Docker, tests).
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Source-of-truth PDFs (gitignored binaries). Ingestion reads from here.
RAW_PDFS_PATH: Path = PROJECT_ROOT / _get_str("RAW_PDFS_PATH", "data/raw_pdfs")

# Persisted FAISS index — a build artifact, NOT source (ADR-5). Gitignored.
FAISS_INDEX_PATH: Path = PROJECT_ROOT / _get_str("FAISS_INDEX_PATH", "data/faiss_index")

# Machine-readable insurance rules emitted by ingestion (Module 1).
BUSINESS_RULES_PATH: Path = PROJECT_ROOT / _get_str(
    "BUSINESS_RULES_PATH", "data/business_rules.json"
)

# --- Gemini models -----------------------------------------------------------
# Same provider for embeddings + generation simplifies ops (CLAUDE.md Section 3).
GEMINI_API_KEY: str = _get_str("GEMINI_API_KEY", "")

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

# models/gemini-2.5-flash: fast + low-cost generation with a generous free tier and
# ample context window for grounded prompts. This is the working default — the older
# gemini-1.5-flash has been RETIRED and now 404s on generateContent, so a fresh clone
# without a .env override must NOT fall back to it (CLAUDE.md Section 11). Swap to a
# "pro" model via the env var if quality demands.
GEMINI_GENERATION_MODEL: str = _get_str(
    "GEMINI_GENERATION_MODEL", "models/gemini-2.5-flash"
)

# --- Chunking (ADR-1: structure-aware) ---------------------------------------
# 1000 chars ≈ one SEDDK article on average — large enough to keep an article's
# legal meaning intact, small enough to keep embeddings focused.
CHUNK_SIZE: int = _get_int("CHUNK_SIZE", 1000)

# 150-char overlap (~15%) preserves continuity across an article boundary that
# must be split, without excessive duplication inflating the index.
CHUNK_OVERLAP: int = _get_int("CHUNK_OVERLAP", 150)

# --- Retrieval ---------------------------------------------------------------
# top_k=5: enough context to answer multi-part questions while staying within a
# tight token budget and limiting irrelevant noise.
RETRIEVAL_TOP_K: int = _get_int("RETRIEVAL_TOP_K", 5)

# FAISS index is built with cosine similarity (vectors normalized). This makes the
# score "higher = more similar" so SIMILARITY_THRESHOLD reads naturally. LangChain
# default would be L2 (lower = more similar), which would invert the threshold
# logic — do NOT use L2.
DISTANCE_STRATEGY: str = _get_str("DISTANCE_STRATEGY", "COSINE")

# Cosine-similarity floor for "relevant" chunks. Below this the system refuses
# rather than fabricates (ADR-3). Interpreted against the [0,1] relevance score
# returned by `similarity_search_with_relevance_scores` (higher = more relevant), NOT
# the raw distance from `similarity_search_with_score`.
# Default 0.50: at the live 3072-dim embedding scale, measured relevance scores cluster
# tightly — relevant chunks ~0.57–0.67, irrelevant ~0.54–0.56 — so a strict 0.75 floor
# filtered out EVERY chunk and broke a fresh clone (CLAUDE.md Section 11). The overlap
# between the two bands means a single similarity cutoff cannot cleanly separate them;
# 0.50 admits relevant context (the generator's grounded refusal is the real guard,
# ADR-3) without letting through the clearly-unrelated band. Tune against the eval set.
SIMILARITY_THRESHOLD: float = _get_float("SIMILARITY_THRESHOLD", 0.50)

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
# Base URL the UI uses to reach the API (Docker service name by default).
API_BASE_URL: str = _get_str("API_BASE_URL", "http://api:8000")
