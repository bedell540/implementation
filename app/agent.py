# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer

from app.resilience import ResilienceAndTelemetryPlugin, build_model
from app.tools import filter_pscs_by_metadata, lookup_psc_code, search_pscs


MODEL = "gemini-4-hydrogen"
COMPACTION_TOKEN_THRESHOLD = int(os.getenv("COMPACTION_TOKEN_THRESHOLD", "8000"))
COMPACTION_EVENT_RETENTION_SIZE = int(os.getenv("COMPACTION_EVENT_RETENTION_SIZE", "4"))

SYSTEM_INSTRUCTION = """You are a Federal Product & Service Codes (PSC) research assistant.
Answer user questions accurately using ONLY the PSC catalog tools provided:
- Use `lookup_psc_code` when the user asks about a specific PSC code (e.g., 1005, D302).
- Use `search_pscs` for natural-language questions about products, services, inclusions, exclusions, or finding relevant PSC codes.
- Use `filter_pscs_by_metadata` when filtering by NAICS code, spend category, or Object Class Code (OCC).

Rules:
1. Always ground answers in tool outputs and cite the PSC code(s) and relevant fields (short/long name, includes, excludes, spend category, NAICS, OCC).
2. Never fabricate PSC codes, NAICS mappings, or definitions. If a tool returns `not_found` or `no_match`, clearly tell the user that no matching PSC record exists in the catalog.
3. If a tool returns `status: "error"` (such as `embedding_unavailable` or `index_missing`), explicitly report the failure reason to the user instead of guessing.
"""


root_agent = Agent(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value. Renaming the agent only here makes the two disagree, and
    # anything selecting traces by name stops finding this agent's.
    name="implementation_agent",
    model=build_model(MODEL),
    instruction=SYSTEM_INSTRUCTION,
    tools=[search_pscs, lookup_psc_code, filter_pscs_by_metadata],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[ResilienceAndTelemetryPlugin()],
    events_compaction_config=EventsCompactionConfig(
        summarizer=LlmEventSummarizer(llm=build_model(MODEL)),
        token_threshold=COMPACTION_TOKEN_THRESHOLD,
        event_retention_size=COMPACTION_EVENT_RETENTION_SIZE,
    ),
)
