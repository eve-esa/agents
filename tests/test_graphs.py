"""Import and prompt checks for the graphs this package ships."""

from __future__ import annotations

import asyncio
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from agents import __version__
from agents.graphs.deep.graph import DeepAgent
from agents.graphs.react.graph import ReactAgent
from agents.graphs.simple.graph import SimpleChatAgent
from agents.graphs.utils import clock_context

_ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_pyproject() -> None:
    with (_ROOT / "pyproject.toml").open("rb") as handle:
        project_version = tomllib.load(handle)["project"]["version"]
    assert __version__ == project_version


def test_graphs_import_and_load_system_prompt() -> None:
    react = ReactAgent()
    simple = SimpleChatAgent()
    assert react.name == "react"
    assert simple.name == "simple"
    assert react.prompts["system"].strip()
    assert simple.prompts["system"].strip()


def test_format_history_empty() -> None:
    agent = SimpleChatAgent()
    assert agent.format_history([], None) is None
    assert agent.format_history([], "   ") is None


def test_format_history_summary_and_roles() -> None:
    text = SimpleChatAgent().format_history(
        [
            HumanMessage(content="hello"),
            {"role": "assistant", "content": "hi"},
            AIMessage(content="again"),
        ],
        "earlier talk",
    )
    assert text is not None
    assert "Previous conversation summary:\nearlier talk\n" in text
    assert "User: hello" in text
    assert "Assistant: hi" in text
    assert "Assistant: again" in text


def test_instruction_text_prepends_history() -> None:
    agent = SimpleChatAgent()
    body = agent.prompts["system"].strip()
    text = agent.instruction_text(
        history=[{"role": "user", "content": "ping"}],
        summary=None,
    )
    assert text is not None
    assert text.startswith("User: ping\n\n")
    assert text.endswith(body)


class _RecordingModel(FakeMessagesListChatModel):
    calls: List[Any] = []

    def bind_tools(self, tools, **kwargs):
        return self

    async def _agenerate(self, messages, *args, **kwargs):
        self.calls.append(messages)
        return await super()._agenerate(messages, *args, **kwargs)


def test_react_clock_follows_static_prompt() -> None:
    # The provider reuses its prompt cache only up to the first token that
    # differs, so the clock goes last.
    agent = ReactAgent()
    llm = _RecordingModel(responses=[AIMessage("ok")], calls=[])
    graph = agent.compile(llm=llm, tools=[], checkpointer=InMemorySaver())
    asyncio.run(
        graph.ainvoke(
            {"messages": [HumanMessage("hi")]}, {"configurable": {"thread_id": "t"}}
        )
    )
    text = llm.calls[0][0].content
    assert text.startswith(agent.prompts["system"].strip())
    assert text.rindex("\n## ") == text.index("\n## Clock")


def test_clock_is_the_same_all_day() -> None:
    # A clock that changes on every call makes the provider reprocess every
    # token after it, conversation history included.
    morning = datetime(2026, 12, 17, 0, 0, 1, tzinfo=timezone.utc)
    night = datetime(2026, 12, 17, 23, 59, 59, tzinfo=timezone.utc)
    clock = clock_context(morning)
    assert clock == clock_context(night)
    assert "Current UTC date: 2026-12-17" in clock
    assert "Current UTC year: 2026" in clock
    assert clock != clock_context(datetime(2026, 12, 18, tzinfo=timezone.utc))


@pytest.mark.parametrize("graph", [ReactAgent, DeepAgent])
def test_an_external_model_is_not_told_it_is_eve(graph) -> None:
    agent = graph()
    eve = agent.prompts["system"]

    system = agent.without_identity().prompts["system"]

    for text in (
        "You are EVE",
        "## Your Identity",
        "Pi School",
        "Imperative Space",
        "Mistral AI",
        "Φ-lab",
        "## Your Purpose",
        "identity section",
        "ESA's values",
    ):
        assert text in eve, text
        assert text not in system, text
    # The rules that do not depend on who answers are the same.
    for text in (
        "## Use Your Tools",
        "## Current Date and Live Information",
        "## Core Operating Principles",
        "**Avoid Toxic or Harmful Content**",
        "### Document retrieval",
        "## Response Format Guidelines",
    ):
        assert text in eve and text in system, text
    assert system.startswith("You are an AI assistant")
    assert agent.prompts["system"] == eve


def test_deep_keeps_its_addendum_without_the_identity() -> None:
    assert "## Sandbox" in DeepAgent().without_identity().prompts["system"]


@pytest.mark.parametrize("graph", [ReactAgent, DeepAgent, SimpleChatAgent])
def test_no_identity_marker_reaches_a_model(graph) -> None:
    agent = graph()
    for built in (agent, agent.without_identity()):
        assert built.prompts["system"].strip()
        assert "[[" not in built.prompts["system"]
