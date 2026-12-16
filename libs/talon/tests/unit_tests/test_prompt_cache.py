from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from deepagents_talon.interfaces import AgentRequest
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.subagents import prepare_subagents

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel
    from langchain_core.tools import BaseTool


class _Usage(UsageMetadataCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.roles: list[str] = []

    def on_chat_model_start(
        self, *_args: object, metadata: dict[str, Any] | None = None, **_kwargs: object
    ) -> None:
        self.roles.append((metadata or {}).get("talon_agent", "unknown"))


@tool
def lookup(topic: str) -> str:
    """Look up a topic."""
    return topic


async def _worker(model: BaseChatModel, assignment: str, *tools: BaseTool) -> None:
    spec = {
        "name": "worker",
        "description": "Check",
        "system_prompt": "Help.",
        "tools": list(tools),
    }
    prepared, _ = prepare_subagents([spec], model, interrupt_on={})
    await prepared[0]["runnable"].ainvoke({"messages": [{"role": "user", "content": assignment}]})


def _anthropic_reply(*, first: bool) -> httpx.Response:
    content: dict[str, object] = {"type": "text", "text": "done"}
    usage = {"input_tokens": 10, "output_tokens": 1}
    if first:
        content = {"type": "tool_use", "id": "t", "name": "lookup", "input": {"topic": "a"}}
        usage.update(cache_read_input_tokens=0, cache_creation_input_tokens=20)
    else:
        usage["cache_read_input_tokens"] = 15
    return httpx.Response(
        200,
        json={
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [content],
            "stop_reason": "tool_use" if first else "end_turn",
            "usage": usage,
        },
    )


async def test_worker_reuses_prefix_across_turns_and_assignments(tmp_path: Path) -> None:
    usage = _Usage()
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return _anthropic_reply(first=len(requests) == 1)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = ChatAnthropic(
            model="test-model", api_key="test", http_async_client=client, callbacks=[usage]
        )
        search = lookup.model_copy(update={"name": "search"})
        await _worker(model, "Check A", search, lookup)
        await _worker(model, "Check B", lookup, search)
        runtime = DeepAgentRuntime(
            model=model, assistant_dir=tmp_path, env={}, include_web_tools=False
        )
        await runtime.start()
        try:
            await runtime.invoke(AgentRequest("chat", "Hello"))
            await runtime.invoke_planner(AgentRequest("planner", "Wake"))
        finally:
            await runtime.stop()

    first, followup, fresh, main, planner = requests
    assert first["tools"] == followup["tools"] == fresh["tools"]
    assert first["system"] == followup["system"] == fresh["system"]
    assert first["messages"] == followup["messages"][:1]
    assert "Check A" in str(first["messages"])
    assert "Check B" in str(fresh["messages"])
    assert [item["name"] for item in first["tools"]] == ["lookup", "search"]
    assert first["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert main["cache_control"] == planner["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert usage.roles == ["worker", "worker", "worker", "main", "planner"]
    details = usage.usage_metadata["test-model"]["input_token_details"]
    assert details["cache_creation"] == 20
    assert details["cache_read"] == 60


@pytest.mark.parametrize("provider", ["openai", "gemini"])
async def test_native_worker_cache(provider: str) -> None:
    requests: list[bytes] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        if provider == "openai":
            message = {"role": "assistant", "content": "done"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            return httpx.Response(200, json={"model": "test-model", "choices": [choice]})
        content = {"role": "model", "parts": [{"text": "done"}]}
        return httpx.Response(
            200, json={"candidates": [{"content": content, "finishReason": "STOP"}]}
        )

    transport = httpx.MockTransport(respond)
    if provider == "openai":
        async with httpx.AsyncClient(transport=transport) as client:
            model = ChatOpenAI(model="test-model", api_key="test", http_async_client=client)
            await _worker(model, "Check", lookup)
    else:
        model = ChatGoogleGenerativeAI(
            model="test-model", api_key="test", client_args={"transport": transport}, vertexai=False
        )
        await _worker(model, "Check", lookup)
    assert len(requests) == 1
    assert b"cache_control" not in requests[0]
