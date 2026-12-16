"""The react and simple graphs trim to the model's own window."""

from __future__ import annotations

import asyncio
from typing import Any, List

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from agents.graphs.react.graph import ReactAgent
from agents.graphs.simple.graph import SimpleChatAgent
from agents.graphs.utils import prompt_budget, tiktoken_counter, trim_budget


class Recorder(FakeMessagesListChatModel):
    calls: List[Any] = []

    def bind_tools(self, tools, **kwargs):
        return self

    async def _agenerate(self, messages, *args, **kwargs):
        self.calls.append(messages)
        return await super()._agenerate(messages, *args, **kwargs)


@tool
def lookup(q: str) -> str:
    """Look something up."""
    return q


def test_prompt_budget_keeps_room_for_the_answer() -> None:
    assert prompt_budget(128_000) == 120_000
    assert prompt_budget(32_000) == 24_000
    assert prompt_budget(8_000) == 6_000
    with pytest.raises(ValueError):
        prompt_budget(0)


def test_trim_budget_never_raises_the_limit() -> None:
    assert trim_budget(96_000, 128_000, [lookup]) == 96_000
    assert trim_budget(96_000, 1_000_000) == 96_000
    assert trim_budget(16_384, 32_000) == 16_384
    assert 23_000 < trim_budget(96_000, 32_000, [lookup]) < 24_000


def _sent(agent, **kwargs) -> List[Any]:
    llm = Recorder(responses=[AIMessage("ok")], calls=[])
    graph = agent.compile(llm=llm, tools=[lookup], checkpointer=InMemorySaver(), **kwargs)
    history: List[Any] = []
    for turn in range(20):
        history += [HumanMessage(f"turn {turn} " + "word " * 2_000), AIMessage("ok")]
    asyncio.run(
        graph.ainvoke(
            {"messages": [*history, HumanMessage("last question")]},
            {"configurable": {"thread_id": "t"}},
        )
    )
    return llm.calls[0]


@pytest.mark.parametrize(
    ("agent", "window", "limit"),
    [(ReactAgent, 32_000, 24_000), (SimpleChatAgent, 16_000, 12_000)],
)
def test_a_long_chat_fits_a_small_window(agent, window, limit) -> None:
    sent = _sent(agent(), context_window=window)
    assert tiktoken_counter(sent) <= limit
    assert isinstance(sent[0], SystemMessage)
    assert sent[-1].content == "last question"


@pytest.mark.parametrize("agent", [ReactAgent, SimpleChatAgent])
def test_the_default_window_trims_as_before(agent) -> None:
    assert len(_sent(agent())) == len(_sent(agent(), context_window=128_000))
