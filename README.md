# implementation-agent (Federal PSC RAG Assistant)

ADK agent answering questions over the Federal Product & Service Codes (PSC) catalog (`data/pscs.json`, 2,344 records) using a composable, Ollama-backed RAG pipeline, token-instrumented context compaction, explicit retry/degradation resilience, deterministic tests, and gated ADK evaluations.

## Project Structure

```
implementation-agent/
├── app/
│   ├── agent.py                 # ADK root_agent + App (compaction, resilience plugin, tools)
│   ├── tools.py                 # ADK tool wrappers (search_pscs, lookup_psc_code, filter_pscs_by_metadata)
│   ├── resilience.py            # Shared HttpRetryOptions, build_model, error classifier, telemetry/fallback plugin
│   ├── fast_api_app.py          # FastAPI / A2A serving entrypoint
│   └── rag/                     # Composable RAG modules
│       ├── models.py            # Pydantic schemas (PscRecord, DocumentChunk, IndexMetadata, Ollama contract)
│       ├── ingest.py            # Load, validate, and format data/pscs.json into DocumentChunks
│       ├── embed.py             # Embedder protocol + batched OllamaEmbedder (nomic-embed-text, or hard error)
│       ├── store.py             # Persist/load binary float32 VectorIndex tagged with {provider, model, dimensions}
│       └── retrieve.py          # PscRetriever (semantic search, exact PSC lookup, metadata filtering)
├── data/
│   ├── pscs.json                # Source Federal PSC catalog (2,344 records)
│   └── psc_index/               # Persisted vector index (metadata.json, chunks.json, vectors.f32)
├── tests/
│   ├── unit/                    # Deterministic unit tests for non-model code
│   ├── integration/             # Mocked-LLM ADK Runner integration tests (+ template E2E tests)
│   ├── contract/                # External API contract tests for Ollama POST /api/embed
│   └── eval/                    # ADK eval config, judge metric, 18-case suite, and 12-case fast CI subset
├── cloudbuild.yaml              # CI pipeline: lint + mocked tests + fast eval gate
├── mise.toml                    # Reproducible tool versions and project tasks
├── PLAN.md                      # Implementation plan and task checklist
└── pyproject.toml               # Locked Python dependencies
```

---

## Reproducible Setup (`mise`)

All tool versions (`python 3.12`, `uv`) and workflows are managed through `mise.toml`:

```bash
# Full reproducible setup: install deps, pull Ollama nomic-embed-text, build PSC index
mise run setup
```

| Command | Description |
| --- | --- |
| `mise run setup` | Install deps, pull `nomic-embed-text` in Ollama, and build `data/psc_index/` |
| `mise run install` | Install locked Python dependencies (`uv sync --group dev --extra lint`) |
| `mise run ollama-pull` | Pull the Ollama embedding model (`nomic-embed-text`) |
| `mise run index` | Build/rebuild `data/psc_index/` from `data/pscs.json` in batches |
| `mise run test` | Run unit, mocked-LLM integration, and Ollama contract tests (zero live LLM calls) |
| `mise run lint` | Run `ruff check .` |
| `mise run eval` | Run the full 18-case ADK eval suite (`agents-cli eval run`) |
| `mise run eval-fast` | Run the 12-case fast CI eval subset |
| `mise run ask "<prompt>"` | Send a single prompt to the local ADK agent |
| `mise run playground` | Start the local ADK playground UI |

---

## Architecture & Engineering Decisions

### 1. Composable RAG Pipeline (`app/rag/` + `app/tools.py`)
- **Single-responsibility modules:** Ingestion (`ingest.py`), batched embedding (`embed.py`), binary vector persistence (`store.py`), and retrieval (`retrieve.py`) are cleanly separated and composed via the `Embedder` protocol and `PscRetriever`.
- **Batched Ollama embeddings (or hard error):** `OllamaEmbedder` sends batches of 64 texts to `POST /api/embed` (`nomic-embed-text`), indexing all 2,344 PSC records in ~37 HTTP requests. If Ollama is unreachable or returns a non-retryable error, it raises `EmbeddingError` rather than silently producing stub/fallback vectors.
- **Embedding-space safety:** `store.py` persists `{provider, model, dimensions}` alongside the L2-normalized float32 vectors, and `PscRetriever` validates compatibility on every semantic search.
- **Model-explainable tool outputs:** `app/tools.py` returns structured dicts (`status: "ok" | "not_found" | "no_match" | "invalid_input" | "error"`) so bad inputs, missing codes, and embedding outages are communicated clearly by the agent.

### 2. Resilience Strategy (`app/resilience.py`)
- **Exponential backoff with jitter across *all* model calls:**
  `DEFAULT_RETRY_OPTIONS` explicitly configures `types.HttpRetryOptions(attempts=4, initial_delay=1.0, max_delay=30.0, exp_base=2.0, jitter=1.0, http_status_codes=[408, 429, 500, 502, 503, 504])`. Under the hood, `google-genai` applies `tenacity.wait_exponential_jitter` for retryable HTTP/transport errors and fails fast on non-retryable errors (`400`, `401`, `403`, `404`).
  Both `root_agent` and the compaction `LlmEventSummarizer` construct their `Gemini` client through `build_model(MODEL)` so no LLM call bypasses the retry policy.
- **Separate handling of retryable vs. non-retryable errors:**
  `classify_model_error()` categorizes failures into `transient_api_error`, `transient_transport_error`, `non_retryable_api_error`, and `non_retryable_error`.
- **Fallback path — graceful degradation to explicit failure signal:**
  `ResilienceAndTelemetryPlugin.on_model_error_callback` (attached to `App`) intercepts failures after retries are exhausted (or immediately on non-retryable errors), passes through `asyncio.CancelledError` untouched, logs structured error telemetry, stores `last_model_error` in session state, and returns an explicit failure `LlmResponse` (e.g., `[FAILURE: transient_api_error (HTTP 503)] ...`) instead of crashing or hallucinating.

### 3. Context Management & Token Instrumentation (`app/agent.py` + `app/resilience.py`)
- **Token-instrumented conversation history:**
  ADK records `usage_metadata` on every model `Event` and exports OpenTelemetry spans (`google-adk[otel-gcp]`). In addition, `ResilienceAndTelemetryPlugin.after_model_callback` records per-turn and cumulative prompt/output/total token counts in `session.state["token_usage"]`.
- **Active context management via `EventsCompactionConfig`:**
  `App` is configured with `EventsCompactionConfig(summarizer=LlmEventSummarizer(llm=build_model(MODEL)), token_threshold=8000, event_retention_size=4)` (configurable via `COMPACTION_TOKEN_THRESHOLD` and `COMPACTION_EVENT_RETENTION_SIZE`). Once prompt tokens meet or exceed the threshold, ADK summarizes older events into a compact summary while retaining the 4 most recent raw events.
- **Why compaction over `ContextCacheConfig`:**
  ADK's `ContextCacheConfig` is explicitly a no-op on Gemini 4 models (`gemini-4-hydrogen`), making token-triggered event compaction the effective active strategy.

### 4. Evaluation Dataset Design Rationale (`tests/eval/`)
- **Full suite (`tests/eval/datasets/basic-dataset.json`, 18 cases):**
  - **Happy path (7 cases):** Exact PSC lookups (`1005`, `R425`, `Q201`), semantic searches (cloud storage `DK10`, cybersecurity SaaS `DJ10`, janitorial `S201`), and NAICS metadata filtering (`332994`).
  - **Edge cases (6 cases):** Case-insensitive lookup (`dk10`), legacy code replacement (`DJ01` replacing `D310`/`D324`), SaaS vs. labor disambiguation (`DJ10` vs. `DJ01`), exclusion boundaries (`6515`), multi-turn pronoun resolution (`edge_multi_turn_followup`), and records with missing optional fields (`Y1AA`).
  - **Known failure modes (5 cases across 3 distinct modes):**
    1. *Non-existent catalog entries* (`ZZZ999`, NAICS `999999`) — verifies zero hallucination when tools return `not_found`/`no_match`.
    2. *Out-of-scope requests* (live weather, GSA Schedule hourly labor rates) — verifies clear domain boundaries.
    3. *Underspecified requests* ("Filter the PSC catalog for me.") — verifies the agent asks for criteria instead of guessing.
- **Fast CI subset (`tests/eval/datasets/fast-ci-dataset.json`, 12 cases):**
  Selects 5 happy path, 3 edge cases, and 4 failure-mode cases so CI checks core retrieval, boundary reasoning, and all failure modes quickly.
- **Scoring & Threshold (`tests/eval/eval_config.yaml`):**
  Graded by `custom_response_quality` (1–5 scale, grounded against verified `data/pscs.json` references in `tests/eval/response_quality.py`). The pass gate is **`custom_response_quality >= 4.0`** (≥ 80% quality bar, with zero errored cases allowed).
- **Latest ADK Eval Run Output (`artifacts/grade_results/results_20261211_151718.json`):**
  - **18 / 18 cases valid, 0 errors, mean score `5.0000`, pass rate `1.0000`**
  - `RESULT: PASS (custom_response_quality 5.00 >= 4.00)`

### 5. CI Gate Logic (`cloudbuild.yaml`)
`cloudbuild.yaml` enforces two sequential quality gates:
1. **Deterministic Gate (`install-deps` → `lint` + `test-mocked-suite`):**
   - Runs `ruff check .` and `pytest tests/unit tests/integration/test_agent_mocked.py tests/contract` with `GOOGLE_GENAI_USE_VERTEXAI=FALSE` (zero live LLM or external network calls).
   - Covers unit tests for all non-model code (`app/rag/`, `app/tools.py`, `app/resilience.py`), mocked `BaseLlm` integration tests for ADK `Runner` (tool round-trip, token tracking, compaction firing, error degradation), and contract tests for Ollama's `POST /api/embed` API shape.
   - **Any lint or test failure exits non-zero and fails the build immediately.**
2. **Fast Eval Gate (`fast-eval-gate`, waits for `lint` + `test-mocked-suite`):**
   - Runs `agents-cli eval run --dataset tests/eval/datasets/fast-ci-dataset.json --config tests/eval/eval_config.yaml` (12 cases).
   - **Fails the build (exit 1)** if `custom_response_quality` mean score drops below `4.0` or if any case errors.

---

## Deployment & Observability

```bash
gcloud config set project <your-project-id>
agents-cli deploy
```

Built-in ADK telemetry exports traces and token metrics to Cloud Trace, BigQuery, and Cloud Logging. The agent also supports the [A2A Protocol](https://a2a-protocol.org/).
