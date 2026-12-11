"""Integration tests running ADK App + Runner with mocked BaseLlm responses."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Sequence
from pathlib import Path
from typing import Any

import pytest
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import PrivateAttr

from app.rag.retrieve import PscRetriever
from app.rag.store import build_index
from app.resilience import ResilienceAndTelemetryPlugin
from app.tools import (
    configure_retriever,
    filter_pscs_by_metadata,
    lookup_psc_code,
    search_pscs,
)

SAMPLE_RECORDS = [
    {
        "PSC": "1005",
        "shortName": "GUNS, THROUGH 30MM",
        "startDate": "10/1/11",
        "longName": "Guns, through 30 mm",
        "includes": "Machine guns; Brushes, Machine Gun and Pistol.",
        "excludes": "Turrets, Aircraft.",
        "spendCategoryParent": "12",
        "spendCategoryParentTitle": "Weapons & Ammunition",
        "spendCategory": "12.4",
        "spendCategoryTitle": "Guns",
        "NAICS": ["332994"],
        "OCC": "31.0",
        "OCCDesc": "Equipment",
    },
]


class _StubEmbedder:
    provider = "ollama"
    model = "nomic-embed-text"

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0]


class ScriptedLlm(BaseLlm):
    """Deterministic BaseLlm returning scripted LlmResponses or raising scripted errors."""

    model: str = "mock-gemini"
    _steps: list[LlmResponse | Exception] = PrivateAttr(default_factory=list)
    _requests: list[LlmRequest] = PrivateAttr(default_factory=list)

    def __init__(self, steps: list[LlmResponse | Exception], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._steps = list(steps)
        self._requests = []

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        self._requests.append(llm_request)
        if not self._steps:
            raise AssertionError("ScriptedLlm ran out of scripted responses")
        step = self._steps.pop(0)
        if isinstance(step, Exception):
            raise step
        yield step


@pytest.fixture
def mock_psc_retriever(tmp_path: Path):
    src = tmp_path / "pscs.json"
    src.write_text(json.dumps(SAMPLE_RECORDS), encoding="utf-8")
    embedder = _StubEmbedder()
    index = build_index(source_path=src, embedder=embedder, output_dir=None)
    retriever = PscRetriever(index=index, embedder=embedder)
    configure_retriever(retriever)
    yield retriever
    configure_retriever(None)


@pytest.mark.asyncio
async def test_agent_tool_call_round_trip_and_token_instrumentation(
    mock_psc_retriever: PscRetriever,
) -> None:
    llm = ScriptedLlm(
        steps=[
            LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_function_call(
                            name="lookup_psc_code",
                            args={"psc_code": "1005"},
                        )
                    ],
                ),
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=100,
                    candidates_token_count=20,
                    total_token_count=120,
                ),
            ),
            LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[
                        types.Part.from_text(
                            text="PSC 1005 covers Guns, through 30 mm and excludes Turrets, Aircraft."
                        )
                    ],
                ),
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=220,
                    candidates_token_count=40,
                    total_token_count=260,
                ),
            ),
        ]
    )

    agent = Agent(
        name="implementation_agent",
        model=llm,
        instruction="Answer PSC questions using tools.",
        tools=[search_pscs, lookup_psc_code, filter_pscs_by_metadata],
    )
    test_app = App(
        name="app",
        root_agent=agent,
        plugins=[ResilienceAndTelemetryPlugin()],
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="app", user_id="u1")
    runner = Runner(app=test_app, session_service=session_service)

    events = [
        event
        async for event in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="What does PSC 1005 exclude?")],
            ),
        )
    ]

    # Verify tool response event actually came from lookup_psc_code
    tool_responses = [
        part.function_response
        for e in events
        if e.content and e.content.parts
        for part in e.content.parts
        if part.function_response is not None
    ]
    assert len(tool_responses) == 1
    assert tool_responses[0].name == "lookup_psc_code"
    assert tool_responses[0].response["status"] == "ok"
    assert tool_responses[0].response["record"]["excludes"] == "Turrets, Aircraft."

    # Verify final text response
    final_texts = [
        part.text
        for e in events
        if e.content and e.content.parts
        for part in e.content.parts
        if part.text
    ]
    assert any("Turrets, Aircraft." in t for t in final_texts)

    # Verify token instrumentation in session state
    updated = await session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert updated is not None
    usage = updated.state["token_usage"]
    assert len(usage["turns"]) == 2
    assert usage["cumulative_prompt_tokens"] == 320
    assert usage["cumulative_total_tokens"] == 380


@pytest.mark.asyncio
async def test_agent_graceful_degradation_on_model_error(
    mock_psc_retriever: PscRetriever,
) -> None:
    failing_llm = ScriptedLlm(
        steps=[
            genai_errors.APIError(
                503,
                {"error": {"code": 503, "message": "Overloaded", "status": "UNAVAILABLE"}},
                None,
            )
        ]
    )
    agent = Agent(
        name="implementation_agent",
        model=failing_llm,
        instruction="Answer PSC questions.",
        tools=[lookup_psc_code],
    )
    test_app = App(
        name="app",
        root_agent=agent,
        plugins=[ResilienceAndTelemetryPlugin()],
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="app", user_id="u1")
    runner = Runner(app=test_app, session_service=session_service)

    events = [
        event
        async for event in runner.run_async(
            user_id="u1",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="Look up PSC 1005")],
            ),
        )
    ]

    texts = [
        part.text
        for e in events
        if e.content and e.content.parts
        for part in e.content.parts
        if part.text
    ]
    assert any("FAILURE: transient_api_error (HTTP 503)" in t for t in texts)

    updated = await session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert updated is not None
    assert updated.state["last_model_error"]["category"] == "transient_api_error"
    assert updated.state["last_model_error"]["retryable"] is True


@pytest.mark.asyncio
async def test_agent_compaction_triggers_past_token_threshold(
    mock_psc_retriever: PscRetriever,
) -> None:
    agent_llm = ScriptedLlm(
        steps=[
            LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Turn 1 answer.")],
                ),
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=80,
                    candidates_token_count=10,
                    total_token_count=90,
                ),
            ),
            LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Turn 2 answer.")],
                ),
                usage_metadata=types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=200,
                    candidates_token_count=15,
                    total_token_count=215,
                ),
            ),
        ]
    )
    summarizer_llm = ScriptedLlm(
        steps=[
            LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="Summary: discussed PSC 1005.")],
                )
            )
        ]
    )

    agent = Agent(
        name="implementation_agent",
        model=agent_llm,
        instruction="Answer PSC questions.",
        tools=[lookup_psc_code],
    )
    test_app = App(
        name="app",
        root_agent=agent,
        plugins=[ResilienceAndTelemetryPlugin()],
        events_compaction_config=EventsCompactionConfig(
            summarizer=LlmEventSummarizer(llm=summarizer_llm),
            token_threshold=150,
            event_retention_size=2,
        ),
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name="app", user_id="u1")
    runner = Runner(app=test_app, session_service=session_service)

    for prompt in ("First question", "Second question"):
        _ = [
            e
            async for e in runner.run_async(
                user_id="u1",
                session_id=session.id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prompt)],
                ),
            )
        ]

    updated = await session_service.get_session(
        app_name="app", user_id="u1", session_id=session.id
    )
    assert updated is not None
    compaction_events = [
        e for e in updated.events if e.actions and e.actions.compaction is not None
    ]
    assert len(compaction_events) >= 1
    assert len(summarizer_llm._requests) == 1
