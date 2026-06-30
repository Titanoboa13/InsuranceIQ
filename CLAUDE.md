# CLAUDE.md — InsuranceIQ

> This file is the single source of truth for how Claude Code should reason about,
> build, and modify this repository. Read it fully before touching any file.
> If a request conflicts with the rules here, surface the conflict instead of guessing.

---

## 1. Project Overview

**InsuranceIQ** is a domain-aware Retrieval-Augmented Generation (RAG) system for the
Turkish insurance domain. It answers user questions about insurance policies **strictly
grounded** in official Turkish insurance general-conditions documents (Genel Şartlar)
published by **SEDDK** (Sigortacılık ve Özel Emeklilik Düzenleme ve Denetleme Kurumu).

The system is a **portfolio project** demonstrating production-grade RAG engineering:
ingestion, structure-aware chunking, embeddings, vector search, context engineering,
hallucination guardrails, automated evaluation, and an AI-SDLC example (automated unit
test generation). It must be runnable end-to-end (`docker compose up`) and defensible
line-by-line in a technical interview.

**Primary domains covered:** Kasko, Konut, Sağlık, Trafik (Zorunlu Mali Sorumluluk).

---

## 2. Goals & Non-Goals

### Goals
- Answer insurance questions **only** from retrieved official text; cite the source article (Madde).
- Minimize hallucination: refuse or hedge when retrieved context is insufficient.
- Be measurable: every answer can be scored against a ground-truth dataset.
- Be reproducible: pinned dependencies, deterministic ingestion, containerized runtime.
- Be readable: clean modules, typed functions, docstrings explaining the *why*.

### Non-Goals (explicitly out of scope — do not build these)
- Giving binding legal/financial advice. The system is informational only.
- Multi-tenant auth, user accounts, billing.
- Fine-tuning any model. We use embeddings + prompting only.
- A managed vector DB (Pinecone/Weaviate). FAISS local index is a deliberate choice.
- Real-time document updates / scheduled re-ingestion. Ingestion is a manual batch step.

---

## 3. Tech Stack & Rationale

| Layer | Choice | Why this choice (interview-defensible) |
|---|---|---|
| Language | Python 3.11+ | Mature RAG ecosystem, type hints, async support for FastAPI. |
| RAG framework | LangChain | Standard abstractions for splitters/retrievers; swappable components. |
| Vector store | **FAISS (faiss-cpu)** | Free, local, production-grade for read-heavy single-node search. No external service, no API cost, no data leaves the box. Trade-off: in-process library, not a server — acceptable for this scale. |
| Embeddings | Gemini Embedding API | Strong multilingual (incl. Turkish) embeddings; same provider as generation simplifies ops. |
| Generation | Gemini API | Good Turkish generation, generous free tier, structured-output support. |
| PDF parsing | PyMuPDF (fitz) | Fast, accurate text + layout extraction; better than PyPDF2 on multi-column legal text. |
| API | FastAPI | Async, automatic OpenAPI docs, Pydantic validation. |
| UI | Streamlit | Fastest path to a credible demo UI; not the production frontend. |
| Containerization | Docker + Docker Compose | Reproducible "works on any machine" runtime; demonstrates deployment thinking. |
| Tests | Pytest | Standard; supports fixtures/mocks for deterministic tests without live API calls. |

**Provider abstraction rule:** All Gemini calls (embedding + generation) go through a
single thin wrapper module so the provider can be swapped without touching pipeline logic.

---

## 4. Architecture

```
PDF (SEDDK) → PyMuPDF read → clean + structure-aware chunk → Gemini Embedding
            → FAISS index (persisted to disk)
[Question] → embed query → FAISS semantic search (top-k)
          → context builder (structured, with source metadata)
          → Gemini generation (grounded prompt)
          → guardrails (grounding/refusal/PII/disclaimer)
          → answer + citations
[Offline] → evaluation pipeline (accuracy, faithfulness, latency, cost)
          → AI-SDLC: automated unit test generation
Serving   → FastAPI (REST) + Streamlit (demo UI)
```

### Architecture Decision Records (lightweight)

- **ADR-1 — Structure-aware chunking.** SEDDK Genel Şartlar are organized by lettered/
  numbered articles (e.g. `A.1`, `A.2`, `B.1`). Naive fixed-size chunking splits an article
  mid-sentence and destroys legal meaning. Chunker MUST detect article headers and keep an
  article together where possible, attaching `{document, article_id, title}` metadata to each
  chunk. This is the single biggest driver of answer quality.
- **ADR-2 — Citations are mandatory.** Every generated answer must reference the source
  document and article it relied on. No citation == treat as low-confidence.
- **ADR-3 — Refusal over fabrication.** If retrieval similarity is below a configurable
  threshold or no relevant chunk is found, the system must say it cannot find the answer in
  the documents rather than guess. This is the core anti-hallucination contract.
- **ADR-4 — Deterministic, mockable boundaries.** External calls (Gemini) are isolated so
  tests can run without network/API keys. Evaluation can run against a cached index.
- **ADR-5 — Index is a build artifact, not source.** The FAISS index is generated from PDFs
  and is NOT committed to git. PDFs are the source of truth.

---

## 5. Modules & File Responsibilities

### Module 1 — Domain Knowledge Store
- `pipeline/ingest.py` — Orchestrates: load PDFs → clean → chunk → embed → write FAISS index.
  Also emits a structured `business_rules.json` (key insurance rules in machine-readable form).
- Output: `data/faiss_index/` (vectors + metadata) + structured rules JSON.

### Module 2 — RAG Pipeline + Context Engineering + Guardrails
- `pipeline/retriever.py` — Embeds the query, runs FAISS top-k search, returns chunks + scores + metadata.
- `pipeline/context_builder.py` — Assembles retrieved chunks into a structured, token-budgeted
  prompt context with explicit source labels. No raw dump; deliberate ordering/formatting.
- `pipeline/generator.py` — Thin Gemini wrapper; builds the grounded system+user prompt; returns answer.
- `pipeline/guardrails.py` — Pre-checks (input validation, scope/jailbreak filtering) and
  post-checks (grounding verification, refusal when unsupported, mandatory disclaimer, basic PII guard).

### Module 3 — Evaluation Pipeline + AI-SDLC
- `pipeline/evaluator.py` — Runs the system over `evaluation/ground_truth.json`; computes
  accuracy/faithfulness, hallucination rate, latency, and estimated cost; writes to `evaluation/results/`.
- `sdlc/test_generator.py` — AI-SDLC demo: uses an LLM to generate pytest unit tests for a
  target module, illustrating LLM-assisted software development lifecycle.

### Serving
- `api/main.py` — FastAPI app exposing `/health`, `/ask` (question → grounded answer + citations).
- `ui/app.py` — Streamlit demo calling the API (or pipeline directly) with a clean Q&A interface.

### Tests
- `tests/test_pipeline.py` — Unit tests for chunking, retrieval shape, context building, and
  guardrail behavior, using mocks for Gemini (no live calls in CI).

---

## 6. Domain Context (read before writing prompts)

- All user-facing answers are in **Turkish**. Source documents are Turkish.
- Insurance terms are domain-sensitive; never paraphrase legal definitions loosely. Prefer
  quoting/citing the source article over rewording when precision matters.
- SEDDK Genel Şartlar typically use a section structure like `A. Sigortanın Kapsamı`,
  `A.1`, `A.2`, `B. Teminat Dışında Kalan Haller`, `C. Hasar ve Tazminat`, etc.
- The system must never present itself as an authorized agent of an insurer or of SEDDK.

---

## 7. Coding Standards

- Python 3.11+, **type hints on all public functions**, return types included.
- Docstrings explain **why**, not just what. One-line summary + Args/Returns where non-trivial.
- Pure functions where possible; side effects (I/O, network) isolated in dedicated functions.
- Configuration via environment variables loaded with `python-dotenv`; never hardcoded.
- No magic numbers — chunk size, top-k, similarity threshold, model names live in one config
  module/section and are documented.
- Logging via the `logging` module (not `print`) in pipeline/API code.
- Small, single-responsibility functions. If a function exceeds ~40 lines, reconsider.
- English for code, identifiers, and docstrings. Turkish allowed in prompts, UI text, and
  domain strings.

---

## 8. Security Rules (NON-NEGOTIABLE)

> Context: secrets have leaked in a prior project. Treat these as hard gates.

- **NEVER** write a real API key, token, or secret into any tracked file. Use `.env` (gitignored)
  and provide `.env.example` with placeholder values only.
- `.gitignore` MUST exist and MUST include: `.env`, `*.env` (except `.env.example`),
  `data/faiss_index/`, `data/raw_pdfs/` (large binaries), `__pycache__/`, `*.pyc`, `.venv/`,
  `venv/`, `.pytest_cache/`, `evaluation/results/`, `.DS_Store`.
- Before suggesting any `git add`/commit, **scan staged content for secrets** and refuse if any
  high-entropy/key-like string is present in tracked files.
- Validate and sanitize all user input at the API boundary (length caps, type checks).
- Do not log full prompts/answers containing user PII at INFO level; redact where applicable.
- The Streamlit/FastAPI demo must read keys from the environment only.

---

## 9. Testing Requirements

- All Gemini calls are **mocked** in unit tests — tests run with no network and no API key.
- Cover at minimum: structure-aware chunking (article boundaries preserved), retriever output
  shape/metadata, context builder formatting + token budget, and guardrail refusal logic.
- Tests must be deterministic (seed where randomness exists; freeze inputs).
- `pytest` must pass cleanly from a fresh checkout: `pip install -r requirements.txt && pytest`.
- Evaluation (Module 3) is **not** a unit test — it is an offline script that may call the API.

---

## 10. Working Conventions for Claude Code

- **Incremental delivery.** Build one module/step at a time. Do not scaffold the whole system
  in one shot unless explicitly asked. After each step, stop and report what changed.
- **No silent assumptions.** If a SEDDK document, env var, or interface is missing, state it and
  propose the smallest reasonable default — do not invent file contents or fake data.
- **No placeholder fabrication.** Do not hardcode fake "embeddings" or fake document text to make
  something "work." If real data is absent, write the code path and mark the data dependency.
- **Pin dependencies.** Use specific, mutually compatible versions in `requirements.txt`.
- **Preserve this file.** Do NOT overwrite or rewrite `CLAUDE.md`; it is maintained by the human.
- **Explain trade-offs** briefly in PR-style summaries after each change.
- Prefer standard library + the declared stack. Do not add new heavy dependencies without flagging.

---

## 11. Definition of Done (per module)

- **Module 1:** `python -m pipeline.ingest` reads PDFs from `data/raw_pdfs/`, builds a persisted
  FAISS index with article metadata, and writes `business_rules.json`. Re-running is idempotent.
- **Module 2:** Given a question, the pipeline returns a Turkish answer **with citations** or a
  clean refusal when context is insufficient; guardrails demonstrably block at least one
  out-of-scope and one ungrounded case.
- **Module 3:** Evaluator produces a results file with accuracy, hallucination rate, mean latency,
  and estimated cost over the ground-truth set; `sdlc/test_generator.py` produces a valid pytest file.
- **System:** `docker compose up` starts API + UI; README documents setup, env vars, and a demo flow.
