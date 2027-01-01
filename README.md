# InsuranceIQ

[![tests](https://github.com/Titanoboa13/InsuranceIQ/actions/workflows/tests.yml/badge.svg)](https://github.com/Titanoboa13/InsuranceIQ/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A domain-aware **Retrieval-Augmented Generation (RAG)** system for the Turkish
insurance domain. InsuranceIQ answers questions about official Turkish insurance
*Genel Şartlar* (general conditions) — the documents published by **SEDDK** — and is
built around one contract: **every answer is grounded only in retrieved official
text, cites the source article (*Madde*), and the system refuses rather than
fabricates when the documents don't support an answer.** Anti-hallucination is the
core value proposition, not a feature bolted on at the end. Answers are produced in
Turkish; the engineering, configuration, and evaluation are documented in English for
review.

![Asking a question and opening the cited article](assets/demo.gif)

**Domains covered:** Kasko, Konut/Yangın, Sağlık, Trafik (Zorunlu Mali Sorumluluk),
Hayat — a corpus of **308 article-aware chunks** across the five document families.

> Informational only — not binding legal or financial advice. The system never
> presents itself as an agent of an insurer or of SEDDK.

---

## Implementation status (read this first)

This is a portfolio project built under an incremental-delivery rule (see
`CLAUDE.md`). To stay honest about what runs today:

| Area | Status |
|---|---|
| Ingestion → chunking → FAISS index (`pipeline/ingest.py`) | **Implemented** |
| Machine-readable rules (`pipeline/business_rules.py`) | **Implemented** — ingestion writes `data/business_rules.json` |
| Retrieval, context building, generation, guardrails (`pipeline/*`) | **Implemented** — working end-to-end via `answer_with_guardrails` |
| Hybrid search (`pipeline/keyword_search.py`), reranking (`pipeline/reranker.py`) | **Implemented, off by default** — hybrid search lost to plain vector search on the held-out questions (see [Retrieval experiments](#retrieval-experiments)) |
| Evaluation pipeline (`pipeline/evaluator.py`) | **Implemented** — results below are real runs |
| FastAPI (`api/main.py`) | **Implemented** — `/ask`, `/ask/stream`, `/articles`, `/feedback`, `/metrics`, `/health`, optional question limits |
| Web UI (`web/`, Next.js + TypeScript) | **Implemented** — streamed answers; every citation opens the official article text; served by the API |
| Streamlit (`ui/app.py`) | **Implemented** — internal tool: a plain Q&A page and the monitoring page |
| Monitoring (`pipeline/request_log.py`, `ui/monitoring.py`) | **Implemented** — latency, refusals, cost, most cited articles and votes; question text is never stored |
| Unit tests (`tests/`) | **Implemented** — 432 Python and 24 web tests, all offline/mocked, run by GitHub Actions on every push |
| Docker setup (`Dockerfile`, `docker-compose.yml`) | **Implemented** — `docker compose up` verified with a prebuilt index: a cited answer and an out-of-scope refusal |
| Public deployment (`render.yaml`) | **Prepared, not live yet** — the container was tested locally under the limits of a free plan (512 MB, 0.1 CPU) |
| AI-SDLC test generator (`sdlc/test_generator.py`) | **Implemented** — example output, reviewed by hand, in `tests/generated/` |

The live Q&A path is the **guardrails entrypoint** (`pipeline.guardrails.answer_with_guardrails`).
The `/ask` endpoint and the evaluator both call it, so the API serves exactly the
behaviour the evaluation measures.

---

## Architecture

```
INGEST (offline, pipeline/ingest.py)
  SEDDK PDF
    └─ PyMuPDF text extraction (reading order, page-aware)
        └─ conservative cleaning (drop page furniture/running headers;
           PRESERVE (Değişik:RG-…) legal annotations + Turkish characters)
            └─ structure-aware chunking (dual scheme, auto-detected per doc):
                 • lettered  "A.1 / B.3"  → Kasko, Konut/Yangın, Trafik
                 • "MADDE N"               → Sağlık, Hayat
               (one article kept whole; size-split only if it exceeds CHUNK_SIZE)
                ├─ key rules → data/business_rules.json (deterministic, verbatim text)
                └─ Gemini embeddings (single boundary: pipeline/embeddings.py)
                    └─ FAISS index, L2-normalized + inner product (= cosine)  → data/faiss_index/

ASK (online, pipeline/guardrails.answer_with_guardrails)
  question
   └─ INPUT GUARDRAIL  (length cap, control-char strip, injection heuristic)
       └─ RETRIEVER (pipeline/retriever.py)
            embed query → cosine score for every chunk
            → drop hits below the similarity threshold
            → optional: fuse with a keyword (BM25) ranking (HYBRID_SEARCH)
            → optional: LLM reranking of the best candidates (RERANK)
            → diverse top-k (max 3 chunks per article or clause; per domain for comparisons)
           └─ CONTEXT BUILDER (pipeline/context_builder.py)
                group by article → [Kaynak N] blocks, 1:1 with sources, token-budgeted
               └─ GENERATOR (pipeline/generator.py, Gemini, temp 0.1)
                    grounded Turkish answer with (Doc Article) citations
                    — OR the fixed refusal sentence if context is insufficient
                   └─ OUTPUT GUARDRAIL (pipeline/guardrails.py)
                        citation normalization → cited-source extraction
                        → two-signal grounding backstop → mandatory disclaimer
                       └─ answer + citations  → JSON, or streamed: draft … → checked answer

EVALUATE (offline, pipeline/evaluator.py)
  80-item ground truth (34 tuning + 46 held-out) → refusal acc · answer acc · retrieval recall · latency · cost
```

### Stage notes

- **Ingestion (`pipeline/ingest.py`).** PyMuPDF extracts text in reading order, joined
  with page-break markers so repeated running headers/footers can be detected and
  dropped. Cleaning is deliberately conservative: it reflows hard-wrapped prose and
  removes page furniture, but **preserves** the official inline annotations
  (`(Değişik:RG-…)`, `(Ek:RG-…)`, `(Mülga:RG-…)`) and every Turkish character as
  written — a wrong "correction" would silently change legal meaning. Chunking is
  structure-aware (ADR-1): SEDDK documents use two numbering schemes, auto-detected
  per document — **lettered** (`A.1`, `B.3`) for Kasko/Konut/Trafik and **`MADDE N`**
  for Sağlık/Hayat. A new chunk starts only at a top-level article boundary; deeper
  sub-numbering stays inside its parent article, and each chunk carries
  `{document, document_type, scheme, article_id, title}` metadata for citations. The
  annexes of the traffic policy are kept apart as `Ek 1`, `Ek 2`, ...: they list car parts
  under codes such as `A.5`, which would otherwise be indexed and cited as article A.5.
- **Business rules (`pipeline/business_rules.py`).** Classifies articles by their official
  heading (coverage, exclusions, limitation periods, claim duties, ...) and writes them as
  JSON with the periods they mention as numbers. No LLM is involved and the text is copied
  verbatim, because a paraphrase of a legal rule is a different rule.
- **Embeddings boundary (`pipeline/embeddings.py`).** The single place an embedding
  client is constructed (`gemini-embedding-001`), so the provider/model/dimension can
  be swapped without touching pipeline logic, and the query is always embedded with
  the same model used at ingest time.
- **Retriever (`pipeline/retriever.py`).** Embeds the query, scores every chunk by cosine
  similarity, and drops hits below the configured threshold, so an out-of-scope question
  reaches the generator with thin or empty context. From the rest it picks a *diverse*
  top-k: at most three chunks per article or clause, and a separate top-k per domain when the
  question names two or more ("kasko mu, konut mu?"), so a comparison gets evidence for
  both sides. With `HYBRID_SEARCH=true` the ranking is fused with BM25 keyword search
  (`pipeline/keyword_search.py`), which compares words by their first five letters because
  Turkish puts its suffixes at the end. A question with no similar enough chunk is still
  refused: a shared word alone never makes it answerable.
- **Context builder (`pipeline/context_builder.py`).** Groups admitted chunks by
  article and emits one `[Kaynak N]` block per unique article, kept **1:1** with the
  citation `sources` list (`sources[N-1]` ↔ `[Kaynak N]`). Neighbouring slices of a split
  article are joined back in document order: in score order, a slice that began
  mid-sentence once made the system state that floods are covered without an additional
  agreement, the opposite of Konut A.3. Token-budgeted (~4
  chars/token estimate against `MAX_CONTEXT_TOKENS`) so context cost stays bounded —
  deliberate selection, not a raw dump.
- **Generator (`pipeline/generator.py`).** A single Gemini chat boundary
  (`gemini-3.5-flash-lite`) at low temperature (0.1). The
  system prompt hard-codes these rules: use only the `[Kaynak N]` context; cite the source
  article in parentheses; answer from any relevant provision, stating its conditions;
  refuse with the exact fixed sentence (`"Bu bilgi sağlanan belgelerde
  bulunmamaktadır."`) when no provision answers the question; give a direct answer first;
  and answer in plain but legally accurate Turkish. Empty retrieval short-circuits to
  a refusal with **no** LLM call (cost/latency saving).
- **Guardrails (`pipeline/guardrails.py`).** *Input:* length cap, control-character
  stripping, and a best-effort prompt-injection heuristic. *Output:* normalize
  citations to the `(DocType Article)` form, extract only the sources the answer
  actually cited (not every retrieved chunk), a two-signal grounding backstop, and a
  mandatory informational disclaimer appended to every grounded answer.
- **Evaluation (`pipeline/evaluator.py`).** Runs the real pipeline over an 80-item
  ground-truth set and scores refusal accuracy, answer accuracy
  (offline tiered string matcher by default, or an opt-in LLM judge), retrieval recall
  (articles cited, articles retrieved, and the exact sentence behind the answer), latency (mean/p50/p95), and estimated cost from the
  token counts Gemini reports. With `--llm-judge` it also checks every answer against the
  retrieved text and reports a hallucination rate; the judge has to name the source of each
  claim before its verdict, and that reasoning is kept in the report. Calls are paced to
  the free tier's quota, outside the timed section. Every expected answer carries the
  sentence it rests on, quoted verbatim, and a test checks the quotes against the PDFs.
  34 questions are for choosing settings; the other 46 are held out. `--repeat N` asks
  everything N times and lists the questions whose result changes.
- **Retrieval experiments (`pipeline/experiments.py`).** Compares search settings, ways to
  split long articles, and reranking by retrieval alone. Besides finding the right article it
  checks whether the exact sentence behind the expected answer reached the prompt.
- **Embedding cache (`pipeline/embedding_cache.py`).** Ingestion and experiments embed each
  text once. Re-ingesting after a document changes costs quota only for its new chunks, and a
  run stopped by the quota resumes. Live questions never enter the cache.
- **Streaming (`/ask/stream`) and the web UI (`web/`).** Citations can only be checked once an
  answer is complete, so the text arrives as a *draft*, labelled as unchecked, and is replaced
  by the answer that passed the guardrails. If the stream breaks off, the draft is discarded
  rather than shown as an answer. Clicking a citation opens the official article
  (`/articles`). The UI is exported to static files that the API serves itself, so a
  deployment is one container with one address.
- **Monitoring (`pipeline/request_log.py`, `ui/monitoring.py`).** The API logs one SQLite row
  per question: time, latency, outcome, cited articles, tokens, estimated cost and the
  user's vote. Questions and answers are deliberately not stored, since people may put
  personal data in them. A failing log never costs the user their answer.
- **AI-SDLC (`sdlc/test_generator.py`).** Has Gemini draft a pytest file for a module and
  checks the draft without running it (syntax, real tests, no network imports), with one
  retry. A developer reviews and runs it; generated code is never executed automatically.

---

## Key design decisions (ADR-style)

**1 — Anti-hallucination is layered defense, not a single similarity cutoff.**
A loose retrieval threshold admits candidates; the **generator reading the context and
refusing** is the real guard; and a two-signal output backstop catches what slips
through. *Why:* in the embedding space, relevant and irrelevant similarity scores
**overlap** — measured on the evaluation questions plus a few extra ones, every article
needed for an answer scored `>= 0.668`, while the best hit for off-topic questions
reached `0.60–0.69`. No single threshold cleanly separates them, so a strict cutoff would
drop good context. The threshold is therefore set loose (cosine `0.65`): it rejects
clearly unrelated questions without an LLM call, and grounding is enforced where the
model can actually
see the text. The output backstop converts an answer to a refusal **only** when *both*
signals fire — no resolvable citation **and** low lexical overlap with the retrieved
context — so a correct-but-uncited answer is kept rather than wrongly refused. A
citation of an article that was never retrieved is removed first, so an invented source
counts as no source and the API reports the answer as not grounded.

**2 — Real cosine similarity, with the metric defined in one place.**
Vectors are L2-normalized and stored in an inner-product index, so FAISS returns the
cosine similarity itself (`pipeline/vector_store.py`). *Why one module:* LangChain's
`DistanceStrategy.COSINE` actually builds an L2 index, `load_local` forgets the strategy,
and the built-in inner-product "relevance score" is inverted (`1 − similarity`). An
earlier version of this project hit the first two: ranking was still right (L2 and cosine
order unit vectors identically), but the scores and the threshold were not cosine values.
Building and loading now share one definition, and an index with another metric is
rejected instead of silently mis-scored.

**3 — Article-based context numbering so `[Kaynak N]` ↔ sources are 1:1.**
The context builder emits one numbered block per *unique article* and aligns it to one
`sources` entry. *Why:* an earlier per-chunk numbering scheme drifted from the
deduplicated source list and produced unresolvable `(Kaynak N)` citations in live
answers. Article-based numbering fixed that citation-misalignment defect.

**4 — Pinned model/dimension choices for reproducibility — with one honest caveat.**
Generation runs on `gemini-3.5-flash-lite`; embeddings on `gemini-embedding-001`. The
*intended* embedding dimension is **768** (Matryoshka/MRL truncation, for a compact
index), but the pinned `langchain-google-genai==2.0.4` does not expose
`output_dimensionality`. Rather than silently believe it truncated, the embeddings
boundary probes the client's fields and, finding the parameter unsupported, logs a
warning and falls back to the model default. **The system therefore runs at the
3072-dim default today.** This is documented, not hidden; enabling 768-dim requires a
`langchain-google-genai` major-version upgrade (a separate dependency-resolution task).

**5 — Ground truth tied to the source text + LLM judge, with the judge hand-checked.**
Evaluation defaults to a deterministic, offline tiered string matcher, but the
preferred scoring is the opt-in LLM judge (`--llm-judge`) checking semantic entailment.
*Why:* the string matcher **under-counted** correct Turkish answers (valid paraphrase
like *"iki yılda"* vs *"2 yıl."*, or *"kapsanmaz"* vs *"teminat dışıdır"* scored as
misses), depressing answer accuracy to an artificially low `~0.25`. Switching to
semantic judging — cross-checked by hand against the per-item transcripts — moved
answer accuracy to `~0.94`, reflecting the answers' true quality.

---

## Evaluation results

Measured on 1 January 2027 with the current code: `gemini-3.5-flash-lite`, LLM judge, 80
questions asked twice (160 answers). The **held-out** column is the one to quote, because those
46 questions influenced no setting.

| Metric | Held-out (95% interval) | Tuning |
|---|---|---|
| Right decision to answer or refuse | **0.95** (0.88–1.00) | 0.97 |
| Answer conveys the expected fact | **0.91** (0.82–0.99) | 0.95 |
| Expected articles retrieved | 0.96 (0.89–1.00) | 1.00 |
| Sentence with the answer retrieved | 0.93 (0.84–1.00) | 0.96 |
| Expected articles cited | 0.92 (0.83–0.99) | 0.94 |
| Answers with an unsupported statement (hallucination rate) | 0 of 71 | 1 of 54 |

| All questions | |
|---|---|
| Latency, median / 95th percentile | 1.6 s / 2.7 s |
| Estimated cost at paid rates | $0.76 per 1,000 questions (about 2,060 tokens in, 57 out) |
| Questions whose result changed between the two runs | 5 of 80 |

**What the numbers say.**

- *The system errs on the side of silence.* None of the 14 off-topic questions was answered,
  but 7 of the 11 failures are refusals of questions the documents do answer. For legal text
  that is the cheaper mistake, yet it is still a mistake.
- *Search is the bottleneck.* In 7 of the 11 failures the sentence holding the answer never
  reached the prompt. Article recall hides three of them: the right article was found, but only
  its other parts. That is why the evaluation now tracks the sentence as well.
- *The one "unsupported" answer looks correct* when read next to the article (question 49); the
  judge objected to its wording. The judge is an LLM too, so its verdicts need reading.
- *The sample is small.* The intervals resample whole questions, since two answers to the same
  question are not independent. Zero unsupported answers over 36 held-out questions still
  allows a true rate of up to about 8%.

[`notebooks/evaluation_analysis.ipynb`](notebooks/evaluation_analysis.ipynb) has the charts,
the results by kind of question and every failed question.

Reports are written to `evaluation/results/eval_<timestamp>.json` (gitignored) with
full per-item transcripts, the config used, and the estimated cost. An earlier version, on 20
questions and another model, scored 0.94 for answers and 0.75 for retrieved articles; the two
are not comparable.

### Retrieval experiments

Candidates were picked on the 34 tuning questions and then checked on the 46 held-out ones.
*Evidence* is the share of sentences behind the expected answers that reached the prompt whole.
Everything here uses a similarity threshold of 0.65.

| Questions | Setting | Recall | Evidence | Context tokens |
|---|---|---|---|---|
| Tuning | vector search, 1000-character chunks, k = 8 *(current)* | 1.000 | 0.962 | 1530 |
| Tuning | the same with k = 10 | 1.000 | 1.000 | 1905 |
| Tuning | 1500-character chunks | 1.000 | 1.000 | 2031 |
| Tuning | hybrid search, cut at sentence ends | 1.000 | 1.000 | 1543 |
| Held-out | vector search, 1000-character chunks, k = 8 *(current)* | **0.961** | **0.934** | 1700 |
| Held-out | the same with k = 10 | 0.961 | 0.934 | 2066 |
| Held-out | 1500-character chunks | 0.961 | 0.961 | 2220 |
| Held-out | hybrid search, cut at sentence ends | 0.908 | 0.882 | 1650 |
| Held-out | hybrid search, cut between words | 0.882 | 0.855 | 1754 |

- *Hybrid search looked perfect on the tuning questions and lost on questions it had not seen.*
  The gap is two or three questions: enough to reject the change, not enough to claim that
  hybrid search is worse in general.
- *Longer chunks are the one promising change.* They recovered the decisive sentence of one more
  held-out question (31), and not merely by sending more text, since k = 10 did not. They also
  let one more off-topic question through to the LLM (5 of 8 instead of 4). One question is too
  little to change a default on, and new chunks mean new answers, so this waits for a full
  evaluation of the answers.
- *Reranking* (`RERANK`) is implemented but has not been measured yet, so it stays off.
- The held-out questions have now been used to compare several settings. Each further look makes
  them a little less independent, so the next round of tuning needs new questions.

---

## Known limitations

Stated plainly — these are real and measured.

- **Clause citations are coarse.** The Konut clauses (Deprem / Dahili Su / Fırtına / Kar
  Ağırlığı) have no number in the source PDF. Each clause is chunked separately and every
  chunk names its clause, but all of them are cited as `Konut C.11`, the only number the
  official text offers.
- **The traffic policy text is not current.** The indexed PDF includes amendments up to
  4 December 2021. The amendments in the Official Gazette of 12 June and 15 December 2026 are
  not in it, so answers about traffic insurance can be out of date. No newer version of the
  other four documents was found, but the official sites could not be opened to confirm it.
- **Embeddings run at 3072 dims, not the intended 768.** Due to the
  `langchain-google-genai==2.0.4` constraint described in design decision 4. Functional,
  but the index is larger than the design target.
- **Some answerable questions are refused**, mostly because search missed the decisive passage
  (see Evaluation results). One cause is visible in the transcripts: a question about one policy
  also retrieves articles of others, which take up slots.
- **Recall counts only the expected articles.** Another article that also supports the answer
  scores as a miss, so the reported recall is a lower bound.
- **The injection heuristic is best-effort, not a security guarantee.** It catches
  obvious "ignore your instructions / reveal your system prompt" phrases (Turkish and
  English) before they reach the model. The real defense is the grounded prompt plus the
  grounding backstop, not this list.
- **The ground-truth set is small (80 items).** Enough to be indicative and to catch
  regressions, but a difference of one or two questions is not significant.
- **The usage log is public to API clients.** `/metrics` has no login, in line with the
  project's scope (no user accounts). It exposes no text and no request ids.

---

## How to run

Prerequisites: Python 3.11+, a Gemini API key, and the SEDDK PDFs placed in
`data/raw_pdfs/` (gitignored; PDFs are the source of truth, the index is a build
artifact). The insurance domain is recognised from the file name:

| File | Document (*Genel Şartlar*) |
|---|---|
| `kasko.pdf` | Kara Araçları Kasko Sigortası |
| `konut.pdf` | Yangın Sigortası, with its clauses |
| `saglik.pdf` | Sağlık Sigortası |
| `trafik.pdf` | Karayolları Motorlu Araçlar Zorunlu Mali Sorumluluk Sigortası, with its annexes |
| `hayat.pdf` | Hayat Sigortası |

Official sources: [kasko](https://www.tsb.org.tr/content/Legislations/Kara_Araclar%C4%B1_Kasko_Sigortas%C4%B1_Genel_Sartlar%C4%B1.pdf)
and [trafik](https://www.tsb.org.tr/content/Legislations/9.5.20752.pdf) as PDFs of the Insurance
Association of Turkey (TSB); the others are in the legislation section of
[tsb.org.tr](https://www.tsb.org.tr) under *Genel Şartlar*.

```bash
# 1. Environment
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash);  .venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# 2. Secrets — copy the template and fill in real values (NEVER commit .env)
cp .env.example .env
#   set in .env:
#     GEMINI_API_KEY=...                       (required)
#     GEMINI_GENERATION_MODEL=models/gemini-3.5-flash-lite
#     GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001

# 3. Build the FAISS index from the PDFs (makes real embedding calls; idempotent)
#    Paced for the Gemini free tier (100 texts/minute), so it takes about 5 minutes;
#    raise EMBEDDING_TEXTS_PER_MINUTE on a paid tier.
python -m pipeline.ingest --rebuild
#   offline dry run — chunking preview only, no API calls:
python -m pipeline.ingest --preview

# 4. Ask a question (grounded answer + citations, via the guardrails path)
#    programmatic entrypoint:
python -c "from pipeline.guardrails import answer_with_guardrails as a; r=a('Kasko sigortasında zaman aşımı süresi kaç yıldır?'); print(r.answer); print(r.sources)"
#    quick generator smoke test (CLI):
python -m pipeline.generator "Kasko sigortasında zaman aşımı süresi kaç yıldır?"

# 5. Build the web UI once (Node.js 24), then run the API, which serves it on port 8000
(cd web && npm ci && npm run build)
python -m uvicorn api.main:app --port 8000
#    optional: the internal Streamlit tool with the monitoring page (second terminal)
python -m streamlit run ui/app.py  # keep `python -m`: bare `streamlit` can't import pipeline
#    while changing the web UI: `npm run dev` in web/ proxies to the API on port 8000

# 6. Run the unit tests (offline, all Gemini calls mocked — no key needed)
pytest
(cd web && npm test)

# 7. Run the evaluation over the ground-truth set (makes live calls; use --limit N for a smoke test)
python -m pipeline.evaluator --llm-judge
#    twice over every question, as for the results above; the free tier allows 500 generation
#    requests per day, and finished runs are kept if the quota ends the evaluation early:
python -m pipeline.evaluator --llm-judge --repeat 2
#    compare retrieval settings without generating answers:
python -m pipeline.experiments
python -m pipeline.experiments --chunking   # or --rerank

# 8. Draft unit tests for a module with the LLM, then review them before running
python -m sdlc.test_generator pipeline/text_utils.py
```

### With Docker

With `.env` filled in and the PDFs in `data/raw_pdfs/`:

```bash
docker compose build
docker compose run --rm api python -m pipeline.ingest   # only if data/faiss_index/ is empty
docker compose up
```

Open the web UI at <http://localhost:8000>. The monitoring page is the second entry in the
sidebar at <http://localhost:8501> (opened directly as the very first page after a start,
Streamlit shows a harmless "Page not found" message over it). Or call the API directly (interactive docs at
<http://localhost:8000/docs>):

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Kasko sigortasında zaman aşımı süresi kaç yıldır?"}'
```

The response carries `answer`, `citations`, `grounded` (at least one resolved citation),
`refused`, and a `request_id` for `POST /feedback`. The key is passed at runtime through `env_file`; `.dockerignore` keeps
`.env` out of the image.

### Public deployment

`render.yaml` describes the demo for [Render](https://render.com)'s free plan. The index is not
in the repository, so the server downloads it on its first start:

1. `python -m pipeline.index_bundle` packs the index and prints its SHA-256.
2. Upload `data/index_bundle.zip` to any public address, e.g. as a GitHub release asset.
3. In Render, create a Blueprint from this repository and enter `GEMINI_API_KEY`, `INDEX_URL`
   and `INDEX_SHA256`. An archive with another checksum is rejected, because part of the index
   is a pickle file.

All visitors share one Gemini quota, so the blueprint limits questions per visitor and per
day. Free instances sleep when idle, and the first visit then takes about a minute.

Configuration tunables (chunk size, top-k, similarity
threshold, model names, token budget) live in one place: `pipeline/config.py`, each
overridable via `.env`.

---

## Tech stack

| Layer | Choice |
|---|---|
| Language | Python 3.11+ (type hints on public functions) |
| RAG framework | LangChain 0.3.7 (+ `langchain-community`, `langchain-google-genai` 2.0.4) |
| Vector store | FAISS (`faiss-cpu` 1.9.0), local, L2-normalized + cosine |
| Embeddings | Gemini `gemini-embedding-001` (single provider boundary) |
| Generation | Gemini `gemini-3.5-flash-lite` (single provider boundary, temp 0.1) |
| PDF parsing | PyMuPDF (`fitz`) 1.24.13 |
| API | FastAPI 0.115.4 |
| Web UI | Next.js 16 (static export), React 19, TypeScript |
| Internal tool | Streamlit 1.39.0 |
| Runtime | Docker + Docker Compose |
| Tests | Pytest 8.3.3 + pytest-mock; Vitest + Testing Library |
| Config | python-dotenv, Pydantic v2 |

**Testing.** All **432 Python and 24 web tests** are offline and mocked — every Gemini call is
stubbed, so `pytest` passes from a fresh checkout with **no network and no API key**.
The tests cover the deterministic, pure surfaces: structure-aware chunking (article
boundaries preserved, dual-scheme detection), retriever output shape/metadata, context
builder formatting + token budget + `[Kaynak N]` alignment, guardrail input/output
logic and the grounding backstop, the evaluator's scoring, the business rules, the API contract
(validation, refusals, error mapping, streaming, limits), and the UI states. The
evaluation pipeline is an offline driver script, not a unit test, and does make live
calls when run.

## License

[MIT](LICENSE) for the code. The policy documents are official texts and are not part of
this repository.
