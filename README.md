# EvidenceLens — Clinical Research Evidence Agent

## Version 2 — Python RAG backend

The upgraded application runs as a FastAPI service. It indexes the same 24 licensed Europe PMC records in FAISS using normalized TF-IDF vectors, orchestrates retrieval and conditional generation through LangGraph, and optionally calls Gemini over HTTPS. The prior browser-only version is retained as a static fallback (v1); the Python service is the v2 implementation.

```mermaid
flowchart TD
  U[Browser or Swagger] --> API[FastAPI POST /api/research]
  API --> P[LangGraph planner]
  P --> R[FAISS cosine retriever]
  D[24 licensed Europe PMC records] --> F[TF-IDF vectorizer]
  F --> R
  R --> Q{Relevant evidence?}
  Q -->|No| A[Abstain]
  Q -->|Yes| G{Generation requested?}
  G -->|Yes| L[Gemini REST adapter]
  G -->|No| X[Extractive excerpts]
  L --> V[Citation verifier]
  X --> V
  V --> O[Structured response and trace]
  A --> O
```

### Quick start (Python 3.12 or 3.13)

```bash
python -m venv .venv
# Activate the environment on your OS, then:
python -m pip install -r requirements.txt
python -m uvicorn backend:app --host 127.0.0.1 --port 7860
```

Open `http://127.0.0.1:7860` for the upgraded interactive frontend and `http://127.0.0.1:7860/docs` for Swagger. The OpenAPI schema is at `/openapi.json`. This works without an LLM API key in extractive mode.

### Optional free-tier generative mode

Create your own API key in [Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env`, and set `GEMINI_API_KEY` locally. Do not commit or paste the key into public chat. `GEMINI_MODEL` defaults to `gemini-2.5-flash-lite`; select a model available to your account under the provider's [current pricing](https://ai.google.dev/gemini-api/docs/pricing). Free-tier availability and quotas vary by country and account. The application does not provision billing or charge automatically; use a project without paid billing if zero cost is mandatory. When enabled, the research question and public source excerpts are transmitted to Gemini. Do not use private patient information.

### API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Python-powered user interface |
| GET | `/api/health` | Corpus count, vector index, LLM configuration |
| POST | `/api/research` | Search, synthesize, verify and return evidence |
| GET | `/docs` | Swagger UI |
| GET | `/openapi.json` | Machine-readable API schema |

```bash
curl -X POST http://127.0.0.1:7860/api/research \
  -H 'Content-Type: application/json' \
  -d '{"query":"pneumonia antibiotic treatment","top_k":5,"generate":false}'
```

The response contains `query`, `mode` (`generative`, `extractive`, `abstained`), `sources`, `claims`, `trace`, `citation_verified`, `warning`, and `elapsed_ms`. Claims must contain a retrieved PMC ID and a supporting quote that exactly matches a retrieved excerpt. Invalid generated claims are withheld, and unavailable API or quota falls back to extractive evidence. Quote verification does not establish semantic entailment or clinical correctness.

### Testing and deployment

On 2026-12-09, the local Python suite passed **10/10 tests**: API health, FAISS retrieval, abstention, input validation, Swagger schema, valid mocked generation, invalid-citation rejection, provider fallback, frontend response and Gemini adapter contract. The provider tests use injected mocks; a real Gemini response has not yet been verified because no API key is configured.

```bash
python -m pytest -q test_backend.py
docker build -t evidencelens-v2 .
docker run -p 7860:7860 --env-file .env evidencelens-v2
```

Deploy the Docker image to a Python-capable hosting provider (e.g. a Docker Hugging Face Space). Configure the optional Gemini key as a server secret. GitHub Pages only serves the static v1 application; it cannot execute this Python backend. The upgraded API is not publicly hosted until a server deployment is configured and verified. A public generative service also needs quota enforcement/authentication before enabling a billed key.

**Portfolio project 01 | Retrieval, extractive NLP, explainable agent workflow**

EvidenceLens turns a research question into a source-linked evidence briefing from published medical case reports. It is a research-only educational tool, not a medical device, clinical decision-support system, or substitute for a clinician. It never recommends treatment or analyzes personal medical records.

## Architecture

```mermaid
flowchart TD
  U[Research question] --> P[Planner: tokenize and validate]
  E[Europe PMC REST API] --> F[License and metadata filter]
  F --> C[Public CC BY snapshot or live records]
  P --> R[Retriever: BM25 ranking]
  C --> R
  R --> A[Evidence analyst: select sentences]
  A --> V{Exact source check}
  V -->|Grounded| B[Briefing with source links]
  V -->|Mismatch| N[Withhold output]
  B --> J[Export JSON and trace]
```

### Component responsibilities

| Component | Implementation | Input → Output |
|---|---|---|
| Planner | `engine.mjs` | Query → normalized terms; reject empty/stopword-only input |
| Source adapter | `index.html` | Europe PMC search → licensed public case reports |
| Retriever | `rank()` | Documents + query → BM25 scores, descending |
| Analyst | `extract()` | Abstract + query → at most two relevant source sentences per document |
| Verifier | `runAgent()` | Excerpts → exact source-string matches; withhold if any mismatch |
| Presentation | `index.html` | Trace and evidence → accessible cards with source links; downloadable JSON |

## Data lineage and reproducibility

The snapshot was fetched from the [Europe PMC REST API](https://www.ebi.ac.uk/europepmc/webservices/rest/search) on 2026-12-09. Query: `TITLE_ABS:"case report" AND OPEN_ACCESS:Y AND TITLE_ABS:pneumonia`, format JSON, `resultType=core`, page size 40. Of 40 returned records, 24 contained a PMC identifier, abstract and an explicit `cc by` license. These 24 public articles form `evidence.json`. Records retain author, publication year, DOI (when supplied), original article link, title and abstract. Each article's own attribution and license apply; this is not a hospital EHR dataset. No synthetic patient data is used. The source publication is the authority, not this extraction.

Raw API results are intentionally excluded from the repository because they include other license classes. For other topics use the Live Search control, which applies the same filter. Live results depend on API availability and may differ on subsequent dates.

## Run locally

Requires a modern web browser, Node.js 20+ for tests, and Python 3 for the static server. No API key, GPU, or paid credits are required.

```bash
git clone <repository-url>
cd <repository-directory>
python -m http.server 8000
```

Open `http://localhost:8000`. Do not open the HTML via `file://`, since the browser's module/fetch security policy may prevent reading the snapshot.

```bash
node --test test.mjs
```

## API and algorithm

`runAgent(query, docs, limit=5)` is the pure JavaScript application API. It returns `query`, `trace`, `matched`, `evidence`, `verified`, and `warning`. Each evidence object contains `id`, `title`, `url`, `authors`, `year`, `score`, and `quotes`. It takes no credentials and has no tracking. The external Europe PMC request is `GET /europepmc/webservices/rest/search`, with URL-encoded query, format, pageSize, and resultType parameters. Only the query is sent externally when Live Search is requested; never enter personal health information.

BM25 ranks the document title and abstract using corpus term frequency, inverse document frequency and document-length normalization (`k1=1.2`, `b=0.75`). The analyst sorts source sentences by query term overlap. Exact normalized substring matching prevents generated text being represented as a quote. This is a deterministic multi-stage NLP workflow, not a generative LLM, not a trained clinical model, and not a general-purpose autonomous agent. No unsupported claim of LLM integration or clinical accuracy is made. Future improvements: semantic embedding reranker, optional licensed LLM with citation-constrained output, and manually adjudicated clinical evaluation.

## Measured evaluation

Executed locally using Node.js v22.20.0 on 2026-12-09: **6/6 tests passed**.

| Research query | Matching documents | Returned sources | Source-grounded excerpts |
|---|---:|---:|---:|
| pneumonia | 24 | 5 | 10 |
| antibiotic treatment | 15 | 5 | 9 |
| infection | 13 | 5 | 8 |
| lung cancer | 3 | 3 | 3 |
| zzzznonexistentxyz | 0 | 0 | 0 |

All 30 returned excerpts in this four-query evaluation passed the exact-text grounding check. This measures source fidelity, **not relevance, factual correctness, clinical validity, or ROUGE against clinician summaries**. No human reference summaries were available; an evaluation with human relevance ratings is future work. Exact matching can preserve misleading statements or miss negation/context, and case reports cannot establish causality or broad clinical recommendations.

## Deployment

The project is a static site using ES modules and a local evidence snapshot. Deploy the repository root to GitHub Pages (Settings → Pages → Deploy from a branch → main / root), or any HTTPS static host. `index.html`, `engine.mjs` and `evidence.json` must be served together. Live query functionality requires browser network access to Europe PMC. GitHub Actions executes the test suite on pushes.

## Security and limitations

- No private clinical records, patient identifiers, API secrets, or external persistence should be entered.
- Source and search text is rendered as text, not unsanitized HTML; remote URLs are built from PMC identifiers.
- The verification stage checks quotations, not truth. This is a research explorer only.
- The snapshot concerns pneumonia-related reports, not all medicine. Use live search for other research topics.
- Network/API failure retains the current snapshot rather than fabricating evidence.

## Project structure

```text
index.html        Responsive research interface and source adapter
engine.mjs        Planner, BM25, extraction, grounding and orchestration
evidence.json     24 attributed CC BY public source records
test.mjs          Reproducible Node test suite
README.md         Architecture, data lineage, setup and evaluation
```
