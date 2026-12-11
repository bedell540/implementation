# Implementation Plan

## Checklist
- [x] **1. Core RAG Pipeline (`app/rag/` + `app/tools.py`)**
- [x] **2. Context Management & Token Instrumentation**
- [x] **3. Model Call Retry & Error Handling**
- [x] **4. Fallback Path: Graceful Degradation to Explicit Failure Signal**
- [x] **5. Test Suite: Unit, Integration (Mocked Model), and Contract Tests**
- [ ] **6. Evaluation Dataset & ADK Eval Run**
- [ ] **7. CI Pipeline (`cloudbuild.yaml`) & Fast Eval Gate**
- [ ] **8. Documentation (`README.md`)**

---

## 1. Core RAG Pipeline (`app/rag/` + `app/tools.py`) — Done

### Goal
Answer questions over the Federal Product & Service Codes catalog (`data/pscs.json`, 2,344 records) using a composable, modular RAG pipeline backed by **batched Ollama embeddings** (`nomic-embed-text` via `/api/embed`, or hard error if unavailable) and structured + semantic retrieval.

### Composable Module Architecture
- **`app/rag/models.py`** — Pydantic schemas (`PscRecord`, `DocumentChunk`, `IndexMetadata`, `SearchResult`, `OllamaEmbedRequest`, `OllamaEmbedResponse`).
- **`app/rag/ingest.py`** — Load, validate, and normalize `data/pscs.json` into `DocumentChunk`s (1 PSC record → 1 rich searchable text chunk + structured metadata).
- **`app/rag/embed.py`** — `Embedder` protocol + `OllamaEmbedder` (`POST /api/embed`, `nomic-embed-text`) with configurable batching (`batch_size`), exponential backoff + jitter on retryable transport/HTTP errors, and hard `EmbeddingError` failure when Ollama is unreachable or returns a non-retryable error.
- **`app/rag/store.py`** — Persist and load the local vector index (binary float32 vectors + JSON chunks/metadata tagged with `{provider, model, dimensions}` so mismatched embedding spaces raise an explicit error).
- **`app/rag/retrieve.py`** — Composable retrieval operations (`semantic_search`, `lookup_psc`, `filter_pscs` by NAICS/spend category) over the loaded index + records.
- **`app/tools.py`** — ADK tool functions wrapping `app/rag/retrieve.py`, returning structured dicts (with bad input, missing data, and no-match handled as model-explainable results rather than uncaught exceptions).

### Verification Plan
1. Build the persisted index from `data/pscs.json` using batched Ollama embeddings and verify 2,344 chunks × 768 dimensions are indexed cleanly.
2. Smoke-test semantic search, exact PSC lookup, and NAICS/category filtering via `app/rag/retrieve.py` and `agents-cli run`.

---

## 2. Context Management & Token Instrumentation — Done

### Goal
Ensure the agent tracks token usage across conversation history and actively manages context growth via summarization once prompt tokens exceed a configured threshold.

### Approach: ADK `EventsCompactionConfig` (Token-Triggered Summarization)
Configure `EventsCompactionConfig` on `App` in `app/agent.py` using the token-threshold trigger pair:

- **`token_threshold`**: Prompt token count at which ADK triggers post-invocation compaction (based on the most recently observed `usage_metadata` prompt token count).
- **`event_retention_size`**: Number of most recent raw events to keep un-compacted when compaction runs (required alongside `token_threshold`).
- **`summarizer`** *(optional)*: Defaults to ADK's built-in LLM event summarizer; can be customized with `LlmEventSummarizer` if we want to pin a specific model or prompt template.

> **Note on `ContextCacheConfig`:** ADK's `ContextCacheConfig` is a no-op on Gemini 4 models (`gemini-4-hydrogen`), so token-triggered compaction via `EventsCompactionConfig` is the preferred active context management strategy here.

### Token Instrumentation
- ADK automatically records `usage_metadata` (prompt, output, and total tokens) on session `Event`s and emits token metrics via OpenTelemetry (`google-adk[otel-gcp]`).
- *(Optional)* Add a lightweight `after_model_callback` or `BasePlugin` to log/surface per-turn and cumulative token counts in session state or structured logs for easier debugging and verification.

### Verification Plan
1. Configure `EventsCompactionConfig(token_threshold=..., event_retention_size=...)` on `App` in `app/agent.py`.
2. Smoke-test multi-turn sessions (with a temporarily low `token_threshold` if needed to confirm compaction fires) and verify compacted summary events appear in session history while the last `event_retention_size` raw events are preserved.
3. Run `uv run pytest tests/unit tests/integration` and `agents-cli eval run` to confirm no regressions in agent behavior.

### Open Decisions
- Choose concrete values for `token_threshold` and `event_retention_size`.
- Decide whether to add an explicit token-logging callback/plugin in addition to ADK's built-in `usage_metadata` / OTel instrumentation.

---

## 3. Model Call Retry & Error Handling — Done

### Goal
Ensure every model call uses retry logic with exponential backoff and jitter, and that retryable vs. non-retryable errors are classified and handled separately.

### Approach: Explicit `HttpRetryOptions` + Shared Model Factory + `on_model_error_callback`
1. **Explicit retry policy (`types.HttpRetryOptions`):**
   Define a shared `HttpRetryOptions` config rather than relying on implicit SDK defaults:
   - `attempts`: e.g. `4` (1 initial + 3 retries)
   - `initial_delay`: `1.0`s
   - `max_delay`: `30.0`s (or `60.0`s)
   - `exp_base`: `2.0`
   - `jitter`: `1.0`
   - `http_status_codes`: `[408, 429, 500, 502, 503, 504]`

   Under the hood, `google-genai` uses `tenacity.wait_exponential_jitter` for these status codes (plus transient `httpx`/`aiohttp` network errors) and fails fast without retrying on non-retryable errors (`400`, `401`, `403`, `404`, etc.).

2. **Apply to *all* model calls:**
   Create a shared helper (e.g., `build_model(model_name=MODEL)`) returning `Gemini(model=model_name, retry_options=RETRY_OPTIONS)` and use it consistently for:
   - `root_agent`
   - Any sub-agents
   - `LlmEventSummarizer(llm=build_model(...))` inside `EventsCompactionConfig`

3. **Separate handling for retryable-exhausted vs. non-retryable errors:**
   Add an `on_model_error_callback` (on `BasePlugin` attached to `App` so it covers all agents) that inspects the exception:
   - **Retryable error (exhausted retries):** `APIError` with status in `RETRYABLE_STATUS_CODES` or transient transport error → log as transient service failure and return a graceful retry-later `LlmResponse`.
   - **Non-retryable error:** `APIError` with `4xx` (non-408/429) or client/config error → log with error details (no retry attempted) and return a clear, non-transient error `LlmResponse` (or re-raise depending on caller needs).

### Verification Plan
1. Add unit tests verifying:
   - Retryable errors (`429`, `503`) are retried with backoff up to `attempts` and handled by the retryable-exhausted path if all attempts fail.
   - Non-retryable errors (`400`, `401`, `403`, `404`) fail fast (single attempt, no retry) and take the non-retryable error handling path.
   - All `Gemini` model instances (root agent, sub-agents, compaction summarizer) share the configured `HttpRetryOptions`.
2. Run `uv run pytest tests/unit tests/integration`.

### Open Decisions
- Confirm final `attempts` and `max_delay` bounds (balancing resilience vs. request latency budget).
- Align on the exact structured failure signal schema returned by `on_model_error_callback` (see Fallback Path below).

---

## 4. Fallback Path: Graceful Degradation to Explicit Failure Signal — Done

### Goal
Implement and test a fallback path that degrades gracefully to an explicit, structured failure signal rather than crashing or returning silent/hallucinated output when a model call fails.

### Approach: `BasePlugin.on_model_error_callback`
Extend the `App`-level error-handling plugin with `on_model_error_callback(*, callback_context, llm_request, error) -> LlmResponse | None`:
1. **Pass through cancellation:** If `isinstance(error, asyncio.CancelledError)`, return `None` so cancellation propagates cleanly.
2. **Classify the error:** Distinguish retryable-exhausted errors (`408`, `429`, `5xx`, transient transport errors) from non-retryable errors (`400`, `401`, `403`, `404`, client/config errors).
3. **Record structured failure metadata:** Log structured error details (error category, status code, agent name, invocation ID) and record a failure marker in `callback_context.state` (e.g., `last_error` with `code`, `retryable`, `message`).
4. **Return an explicit failure `LlmResponse`:** Return a clear `LlmResponse` communicating the degraded/failure state (with explicit failure reason and whether the user should retry) instead of raising an unhandled exception or producing an empty/hallucinated answer.

### Verification Plan
1. Unit-test `on_model_error_callback` for:
   - Retryable error after retries exhausted → returns explicit transient failure `LlmResponse` + records failure state.
   - Non-retryable error → returns explicit non-retryable failure `LlmResponse` + records failure state (no retry attempted).
   - `asyncio.CancelledError` → returns `None` (not swallowed).
2. Integration-test an agent run with a mocked failing model to confirm the caller receives the explicit degraded response cleanly.

---

## 6. Evaluation Dataset & ADK Eval Run — Pending

### Goal
Build an evaluation dataset of **at least 15 cases** covering happy path, edge cases, and at least two known failure modes, and capture the ADK eval run output.

### Approach: `tests/eval/` + `agents-cli eval run`
Build on the existing eval scaffolding in `tests/eval/` (`tests/eval/datasets/`, `tests/eval/eval_config.yaml`, `tests/eval/response_quality.py`):
1. **Dataset design (≥ 15 cases):**
   - **Happy path (~6–8 cases):** Core agent capabilities, expected tool selection/arguments, and multi-turn conversation coherence.
   - **Edge cases (~5–6 cases):** Ambiguous or partial queries, unsupported/missing lookup values, boundary inputs, and multi-turn context retention.
   - **Known failure modes (≥ 2 distinct modes, ~3–4 cases):** Explicit cases targeting known failure modes (e.g., missing/unsupported data where the agent must not hallucinate, out-of-scope requests, malformed/invalid tool inputs, or graceful failure signaling).
2. **Iterative eval loop:**
   - Start with a small subset, run `agents-cli eval run`, inspect failing cases/metrics, refine instructions/tools/rubrics, and expand to the full ≥ 15-case suite.
3. **Capture run output:**
   - Run the full suite with `agents-cli eval run` and save/include the complete eval output (all case scores and summary) as verification evidence.

### Verification Plan
1. Confirm the dataset in `tests/eval/datasets/` has ≥ 15 cases tagged/organized across happy path, edge cases, and ≥ 2 known failure modes.
2. Run `agents-cli eval run` and record every case's score and overall results.

### Open Decisions
- Define the exact domain/capabilities of the agent so the ≥ 15 eval cases and ≥ 2 known failure modes reflect real user scenarios rather than placeholder weather/time tools.

---

## 5. Test Suite: Unit, Integration (Mocked Model), and Contract Tests — Done

### Goal
Maintain a fast, deterministic pytest suite covering:
1. **Unit tests** for all non-model code
2. **Integration tests** exercising the ADK `App`/`Runner` with mocked model responses
3. **Contract tests** validating at least one external API request/response shape

### Approach
1. **Unit tests (`tests/unit/`):**
   - Test all deterministic, non-model code in isolation (no live LLM or network calls):
     - Tool functions in `app/tools.py` (happy path, bad input, missing data, no-match responses).
     - Retry configuration (`HttpRetryOptions`), shared `build_model` wiring, and retryable vs. non-retryable error classification.
     - `EventsCompactionConfig` settings and token instrumentation helpers.
     - `on_model_error_callback` behavior (retryable-exhausted, non-retryable, and `CancelledError` passthrough).
2. **Integration tests with mocked model responses (`tests/integration/`):**
   - Run the ADK `Runner` against `app` using a stub/mocked `BaseLlm` returning scripted `LlmResponse` objects (with `usage_metadata`, function calls, text responses, and raised `APIError`s).
   - Verify end-to-end orchestration without live model calls:
     - Multi-step tool call → tool result → final response flow.
     - Token-triggered compaction firing when `usage_metadata` crosses `token_threshold` while retaining `event_retention_size` raw events.
     - Fallback path returning an explicit failure signal on model error.
3. **Contract tests (`tests/contract/`):**
   - Define Pydantic / JSON Schema contract tests for at least one external API boundary (e.g., an external REST/MCP API consumed by `app/tools.py`, and/or the agent's HTTP/A2A serving contract).
   - Validate both request construction and response parsing against realistic golden fixtures (success payloads, partial/optional fields, and error payloads) so schema drift is caught immediately.

### Verification Plan
- Run `uv run pytest tests/unit tests/integration tests/contract` (fast, deterministic, zero live LLM/network dependency) and confirm all tests pass.

### Open Decisions
- Identify the specific external API (REST service, MCP server, or A2A endpoint) to target for the contract test suite once the agent's real tools/integrations are finalized.

---

## 7a. CI Pipeline (`cloudbuild.yaml`) — Pending

### Goal
Add a `cloudbuild.yaml` pipeline that runs the full unit, integration (mocked-LLM), and contract test suite without live model calls and fails the build on any test failure.

### Approach
Create `cloudbuild.yaml` at the repository root with steps using a Python + `uv` container image (e.g., `ghcr.io/astral-sh/uv:python3.12-bookworm-slim` or `python:3.12-slim` + `uv`):
1. **Install dependencies:** Run `uv sync --frozen --group dev` to install locked dependencies from `uv.lock`.
2. **Run test suite (mocked LLM):** Run `uv run pytest tests/unit tests/integration tests/contract` with explicit non-live / mocked env settings (no live Vertex AI or Gemini API calls). Any failing unit, integration, or contract test returns a non-zero exit code and fails the Cloud Build step.
3. *(Optional)* **Lint / static checks:** Run `uv run ruff check .` as an additional gate.

### Verification Plan
1. Validate `cloudbuild.yaml` syntax and step definitions.
2. Run the exact Cloud Build test command locally in an environment without live LLM credentials to confirm all mocked tests pass and that introducing a deliberate failure returns a non-zero exit code.
3. *(If a GCP project is connected)* Run `gcloud builds submit --config=cloudbuild.yaml` (or trigger via Cloud Build) to verify end-to-end execution.

---

## 7b. CI Eval Gate (Fast Eval Subset) — Pending

### Goal
Wire a curated fast eval subset (**10–15 cases**) into `cloudbuild.yaml` with a documented, enforced pass threshold so quality regressions fail the pipeline.

### Approach
1. **Fast eval dataset (`tests/eval/datasets/`):**
   - Maintain a dedicated fast-subset dataset (10–15 representative cases drawn from the ≥ 15-case suite: core happy path, key edge cases, and the known failure modes) that runs quickly enough for CI.
2. **Documented pass threshold (`tests/eval/eval_config.yaml`):**
   - Explicitly configure and document per-metric thresholds (e.g., tool trajectory / response quality / overall pass rate) in `tests/eval/eval_config.yaml` so `agents-cli eval run` exits non-zero when scores fall below threshold or any case errors.
3. **Wire into `cloudbuild.yaml`:**
   - Add a CI step after the mocked unit/integration/contract test step that runs the fast eval subset via `agents-cli eval run` (or `uv run ...` against the fast subset dataset and `tests/eval/eval_config.yaml`), failing the build if the pass threshold is not met.
   - Keep the mocked unit/integration/contract tests completely isolated from live credentials so deterministic tests always run first and fail fast.

### Verification Plan
1. Run the fast eval subset locally with the exact CI command and confirm it passes above the documented threshold and exits `0`.
2. Confirm that lowering a score below the configured threshold causes a non-zero exit code.

### Open Decisions
- Choose the exact pass threshold(s) in `tests/eval/eval_config.yaml` (e.g., `≥ 0.80` response quality / `100%` no-crash rate on known failure modes) and confirm how CI supplies Vertex AI / GCP credentials for the eval step.

---

## 8. Documentation (`README.md`) — Pending

### Goal
Update `README.md` so another engineer or reviewer can understand the system's architecture, resilience, context management, eval design, and CI gates without reading every source file.

### Sections to Include in `README.md`
1. **Resilience Strategy:**
   - Explicit `HttpRetryOptions` (exponential backoff, jitter, retryable HTTP status codes vs. fail-fast non-retryable errors) applied across all model calls via the shared model factory.
   - Fallback path via `BasePlugin.on_model_error_callback` degrading gracefully to an explicit, structured failure signal (and passing through `asyncio.CancelledError`).
2. **Context Management Approach:**
   - Token-instrumented conversation history (`usage_metadata` + OTel) paired with ADK `EventsCompactionConfig` (`token_threshold` + `event_retention_size`) for automatic summarization past threshold.
   - Rationale for choosing compaction over `ContextCacheConfig` on Gemini 4 models.
3. **Eval Dataset Design Rationale:**
   - How the ≥ 15-case eval suite is structured across happy path, edge cases, and ≥ 2 known failure modes.
   - How the 10–15 case fast CI subset is selected, what metrics are evaluated, and why the chosen pass thresholds make sense.
   - Summary / reference to the captured ADK eval run output.
4. **CI Gate Logic:**
   - Stage-by-stage breakdown of `cloudbuild.yaml`: deterministic mocked unit, integration, and contract tests (hard fail on any failure) followed by the fast eval subset gate (hard fail below pass threshold).

### Verification Plan
- Review `README.md` against the final implementation, `tests/eval/eval_config.yaml`, and `cloudbuild.yaml` to ensure all commands, thresholds, and file paths match reality.
