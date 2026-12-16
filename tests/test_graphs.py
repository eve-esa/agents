"""Import and prompt checks for the graphs this package ships."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agents import __version__
from agents.graphs.deep.graph import DeepAgent
from agents.graphs.react.graph import ReactAgent
from agents.graphs.simple.graph import SimpleChatAgent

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
