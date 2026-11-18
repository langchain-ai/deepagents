"""Tests for dcode-specific ACP approval context."""

from typing import TYPE_CHECKING, Any, cast

from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from langgraph.pregel import Pregel

    from deepagents_code._cli_context import CLIContextSchema


async def test_auto_graph_adds_trusted_prompt_context() -> None:
    class Graph:
        checkpointer = object()

        async def astream(
            self, value: dict[str, object], **kwargs: object
        ) -> AsyncIterator[object]:
            self.call = {"value": value, **kwargs}
            return
            yield

    graph = Graph()
    store = InMemoryStore()
    from deepagents_code.acp import _AutoGraph, _prompt, _PromptTurn

    token = _prompt.set(_PromptTurn(text="Update parser.py", turn_id="turn-1"))
    try:
        chunks = [
            chunk
            async for chunk in _AutoGraph(
                cast("Pregel[Any, Any, Any, Any]", graph), store
            ).astream(
                {"messages": [{"role": "user", "content": "expanded"}]},
                config={"configurable": {"thread_id": "session-1"}},
            )
        ]
    finally:
        _prompt.reset(token)

    assert not chunks
    context = cast("CLIContextSchema", graph.call["context"])
    assert context.approval_mode == "auto"
    assert context.thread_id == "session-1"
    assert context.approval_mode_key
    item = store.get(("deepagents_code", "approval_mode"), context.approval_mode_key)
    assert item
    assert item.value == {"mode": "auto"}
    message = cast("dict[str, Any]", graph.call["value"])["messages"][0]
    assert isinstance(message, HumanMessage)
    metadata = message.additional_kwargs["deepagents_code_user_prompt"]
    assert metadata["literal_user_text"] == "Update parser.py"
    assert metadata["turn_id"] == context.turn_id


async def test_resumes_within_a_prompt_keep_its_turn_id() -> None:
    from langgraph.types import Command

    from deepagents_code.acp import _AutoGraph, _prompt, _PromptTurn

    contexts: list[CLIContextSchema] = []

    class Graph:
        checkpointer = object()

        async def astream(self, _value: object, **kwargs: Any) -> AsyncIterator[object]:
            contexts.append(kwargs["context"])
            return
            yield

    auto = _AutoGraph(cast("Pregel[Any, Any, Any, Any]", Graph()), InMemoryStore())
    config: Any = {"configurable": {"thread_id": "session-1"}}
    prompt = {"messages": [{"role": "user", "content": "Ask me"}]}
    token = _prompt.set(_PromptTurn(text="Ask me", turn_id="turn-1"))
    try:
        for value in (prompt, Command(resume={"answers": ["yes"]})):
            async for _ in auto.astream(value, config=config):
                pass
    finally:
        _prompt.reset(token)

    assert [context.turn_id for context in contexts] == ["turn-1", "turn-1"]
