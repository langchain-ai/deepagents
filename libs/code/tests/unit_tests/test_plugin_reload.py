"""Check that a new graph can resume an interrupted plugin activation."""

from __future__ import annotations

from typing import TYPE_CHECKING

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from deepagents_code.plugins.reload import request_reload

if TYPE_CHECKING:
    from langchain_core.runnables import RunnableConfig


class _Model(GenericFakeChatModel):
    def bind_tools(self, tools: object, **kwargs: object) -> _Model:
        _ = tools, kwargs
        return self


def test_restart_resumes_original_tool_call() -> None:
    saver = InMemorySaver()
    config: RunnableConfig = {"configurable": {"thread_id": "demo"}}
    message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "request_reload",
                "id": "call-1",
                "args": {"plugin_id": "linear@official"},
            }
        ],
    )
    original = create_agent(
        _Model(messages=iter([message])), tools=[request_reload], checkpointer=saver
    )
    paused = original.invoke({"messages": [HumanMessage(content="post note")]}, config)
    (request,) = paused["__interrupt__"]
    assert request.value == {"type": "plugin_reload", "plugin_id": "linear@official"}
    replacement = create_agent(
        _Model(messages=iter([AIMessage(content="done")])),
        tools=[request_reload],
        checkpointer=saver,
    )
    resumed = replacement.invoke(Command(resume={request.id: "Reloaded"}), config)
    _, _, result, reply = resumed["messages"]
    assert isinstance(result, ToolMessage)
    assert result.tool_call_id == "call-1"
    assert result.content == "Reloaded"
    assert reply.content == "done"
