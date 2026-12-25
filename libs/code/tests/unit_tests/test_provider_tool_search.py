"""Network-free native-search request and execution coverage."""

import json
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import httpx
import pytest
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.types import ExtendedModelResponse, ModelRequest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.configurable_model import ConfigurableModelMiddleware
from deepagents_code.provider_tool_search import MCPProviderToolSearchMiddleware

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import RunnableConfig
    from langgraph.pregel import Pregel


@tool
def core_read() -> str:
    """Read the local source."""
    return "source"


@tool
def mcp_lookup(query: str) -> str:
    """Look up a remote document."""
    return f"document: {query}"


def response(output: list[dict]) -> dict:
    return {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "model": "gpt-5.4",
        "output": output,
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }


def text_output(text: str = "done") -> list[dict]:
    return [
        {
            "type": "message",
            "id": "msg_test",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }
    ]


def model_with_transport(
    payloads: list[dict],
    outputs: list[list[dict]],
    *,
    base_url: str | None = None,
    model_name: str = "gpt-5.4",
) -> ChatOpenAI:
    def handle(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        body = response(outputs.pop(0))
        body["id"] = f"resp_{len(payloads)}"
        return httpx.Response(200, json=body)

    return ChatOpenAI(
        model=model_name,
        base_url=base_url,
        api_key="fake",
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


@pytest.mark.parametrize(
    ("base_url", "model_name"),
    [
        (None, "gpt-5.4"),
        ("https://gateway.smith.langchain.com/openai/v1", "gpt-6.1-sol"),
        ("https://gateway.smith.langchain.com/v1", "openai/gpt-6.1-sol"),
    ],
)
def test_serialization_execution_approval_and_resume(
    base_url: str | None, model_name: str
) -> None:
    payloads: list[dict] = []
    search = [
        {
            "type": "tool_search_call",
            "id": "ts_1",
            "status": "completed",
            "arguments": {"query": "document"},
            "execution": "server",
        },
        {
            "type": "tool_search_output",
            "id": "tso_1",
            "status": "completed",
            "tools": [],
            "execution": "server",
        },
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "mcp_lookup",
            "arguments": '{"query":"hello"}',
            "status": "completed",
        },
    ]
    model = model_with_transport(
        payloads,
        [search, text_output(), text_output()],
        base_url=base_url,
        model_name=model_name,
    )
    saver = InMemorySaver()
    graph = create_agent(
        model,
        tools=[core_read, mcp_lookup],
        middleware=[
            MCPProviderToolSearchMiddleware([mcp_lookup]),
            HumanInTheLoopMiddleware(interrupt_on={"mcp_lookup": True}),
        ],
        checkpointer=saver,
    )
    config: RunnableConfig = {"configurable": {"thread_id": "native-search"}}
    paused = graph.invoke({"messages": [HumanMessage("find hello")]}, config)
    assert paused["__interrupt__"]
    assert not any(
        getattr(message, "type", "") == "tool" for message in paused["messages"]
    )
    tools = payloads[0]["tools"]
    assert tools[0]["name"] == "core_read"
    assert not tools[0].get("defer_loading")
    assert tools[1]["name"] == "mcp_lookup"
    assert tools[1]["defer_loading"] is True
    assert tools[-1] == {"type": "tool_search"}
    assert "parameters" in tools[1]
    assert not (mcp_lookup.extras or {}).get("defer_loading")
    approved = graph.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}), config
    )
    assert any(
        getattr(message, "content", None) == "document: hello"
        for message in approved["messages"]
    )
    assert any(item["type"] == "tool_search_output" for item in payloads[1]["input"])
    rebuilt = create_agent(
        model,
        tools=[core_read, mcp_lookup],
        middleware=[MCPProviderToolSearchMiddleware([mcp_lookup])],
        checkpointer=saver,
    )
    rebuilt.invoke({"messages": [HumanMessage("continue")]}, config)
    assert any(item["type"] == "tool_search_output" for item in payloads[2]["input"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"model": "gpt-4.1"},
        {"model": "gpt-unknown"},
        {
            "model": "gpt-5.4",
            "base_url": "https://gateway.smith.langchain.com/openai/v1",
            "use_responses_api": False,
        },
        {"model": "gpt-5.4", "use_responses_api": False},
        {
            "model": "google/gemini-3-pro",
            "base_url": "https://gateway.smith.langchain.com/v1",
        },
        {
            "model": "gpt-6.1-sol",
            "base_url": "https://gateway.smith.langchain.com/google/v1",
        },
        {
            "model": "gpt-6.1-sol",
            "base_url": "https://gateway.smith.langchain.com.evil.example/openai/v1",
        },
    ],
)
def test_unsupported_requests_remain_eager(kwargs: dict) -> None:
    middleware = MCPProviderToolSearchMiddleware([mcp_lookup])
    request = ModelRequest(
        model=ChatOpenAI(api_key="fake", **kwargs),
        tools=[core_read, mcp_lookup],
        messages=[],
    )
    prepared = middleware._prepare(request)
    assert prepared.tools == [core_read, mcp_lookup]
    assert not (mcp_lookup.extras or {}).get("defer_loading")


def test_switching_and_filtered_tools() -> None:
    middleware = MCPProviderToolSearchMiddleware([mcp_lookup])
    model = ChatOpenAI(model="gpt-5.4", api_key="fake")
    request = ModelRequest(model=model, tools=[core_read, mcp_lookup], messages=[])
    native = middleware._prepare(request)
    assert native.tools[-1] == {"type": "tool_search"}
    unsupported = request.override(model=MagicMock())
    assert middleware._prepare(unsupported).tools == [core_read, mcp_lookup]
    assert middleware._prepare(request.override(tools=[core_read])).tools == [core_read]
    assert middleware._prepare(request).tools[-1] == {"type": "tool_search"}


def test_cross_provider_search_history_is_not_replayed() -> None:
    original = AIMessage(
        content=[
            {"type": "tool_search_call", "id": "ts_1"},
            {"type": "tool_search_output", "id": "tso_1"},
            {"type": "text", "text": "found"},
        ]
    )
    request = ModelRequest(model=MagicMock(), tools=[mcp_lookup], messages=[original])
    prepared = MCPProviderToolSearchMiddleware([mcp_lookup])._prepare(request)
    assert prepared.messages[0].content == [{"type": "text", "text": "found"}]
    assert len(original.content) == 3


def test_runtime_model_switch_serialization(monkeypatch: pytest.MonkeyPatch) -> None:
    payloads: list[dict] = []
    model = model_with_transport(
        payloads, [text_output(), text_output(), text_output()]
    )
    unsupported = model.model_copy(
        update={
            "model_name": "gpt-4.1",
            "use_responses_api": True,
            "profile": {"provider_tool_search": False},
        }
    )
    resolved = MagicMock(model=unsupported, model_spec="openai:gpt-4.1")
    monkeypatch.setattr(
        "deepagents_code.config.create_model", lambda *_args, **_kwargs: resolved
    )
    graph = create_agent(
        model,
        tools=[core_read, mcp_lookup],
        middleware=[
            ConfigurableModelMiddleware(
                persist_model_state=False, openai_prompt_cache_key=False
            ),
            MCPProviderToolSearchMiddleware([mcp_lookup]),
        ],
    )
    graph.invoke({"messages": [HumanMessage("hello")]})
    from deepagents_code.configurable_model import _apply_overrides

    switched = _apply_overrides(
        ModelRequest(
            model=model,
            tools=[core_read, mcp_lookup],
            messages=[],
            runtime=MagicMock(context=CLIContextSchema(model="openai:gpt-4.1")),
        ),
        openai_prompt_cache_key=None,
        cli_max_retries=None,
    )
    switched_graph = create_agent(
        switched.request.model,
        tools=[core_read, mcp_lookup],
        middleware=[MCPProviderToolSearchMiddleware([mcp_lookup])],
    )
    switched_graph.invoke({"messages": [HumanMessage("hello")]})
    graph.invoke({"messages": [HumanMessage("hello")]})
    assert payloads[0]["tools"][-1] == {"type": "tool_search"}
    assert all(tool.get("type") != "tool_search" for tool in payloads[1]["tools"])
    assert all(not tool.get("defer_loading") for tool in payloads[1]["tools"])
    assert payloads[2]["tools"][-1] == {"type": "tool_search"}


@pytest.mark.parametrize("setting", [None, "false"])
def test_cli_graph_default_and_opt_out(
    tmp_path, monkeypatch: pytest.MonkeyPatch, setting: str | None
) -> None:
    from deepagents_code.agent import create_cli_agent

    if setting is None:
        monkeypatch.delenv("DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH", raising=False)
    else:
        monkeypatch.setenv("DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH", setting)
    payloads: list[dict] = []
    model = model_with_transport(payloads, [text_output()])
    model.use_responses_api = True
    from deepagents_code.config import _apply_profile_overrides

    _apply_profile_overrides(
        model, {"provider_tool_search": True}, model.model_name, label="test"
    )
    graph, _ = create_cli_agent(
        model,
        "native-search-test",
        cwd=tmp_path,
        tools=[mcp_lookup],
        mcp_tools=[mcp_lookup],
        auto_approve=True,
        enable_memory=False,
        enable_skills=False,
        enable_shell=False,
    )
    graph.invoke({"messages": [HumanMessage("hello")]})
    names = {tool.get("name") for tool in payloads[0]["tools"]}
    # By default OpenAI dispatches: the MCP tool stays off the list entirely.
    dispatched = setting is None
    assert ("mcp_lookup" in names) is not dispatched
    assert {"search_tools", "call_tool"} <= names if dispatched else True
    assert not any(tool.get("type") == "tool_search" for tool in payloads[0]["tools"])
    assert not any(tool.get("defer_loading") for tool in payloads[0]["tools"])


@pytest.mark.parametrize("forked", ["true", "false"])
async def test_cli_subagent_dispatches_mcp_tools_like_the_main_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, forked: str
) -> None:
    from deepagents_code.agent import create_cli_agent
    from deepagents_code.config import _apply_profile_overrides

    monkeypatch.delenv("DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH", raising=False)
    monkeypatch.setenv("DEEPAGENTS_CODE_FORKED_SUBAGENTS", forked)
    task = {
        "type": "function_call",
        "id": "fc_task",
        "call_id": "call_task",
        "name": "task",
        "arguments": json.dumps(
            {"description": "Look something up", "subagent_type": "general-purpose"}
        ),
    }
    payloads: list[dict] = []
    model = model_with_transport(payloads, [[task], text_output(), text_output()])
    model.use_responses_api = True
    _apply_profile_overrides(
        model, {"provider_tool_search": True}, model.model_name, label="test"
    )
    graph, _ = create_cli_agent(
        model,
        "subagent-search-test",
        cwd=tmp_path,
        tools=[core_read, mcp_lookup],
        mcp_tools=[mcp_lookup],
        auto_approve=True,
        enable_memory=False,
        enable_skills=False,
        enable_shell=False,
    )
    await graph.ainvoke({"messages": [HumanMessage("hello")]})

    # The second request is the subagent's: like the main agent's first, it
    # hides the MCP tool behind dispatch instead of OpenAI's native search.
    main, subagent = payloads[0]["tools"], payloads[1]["tools"]
    for tools in (main, subagent):
        names = {item.get("name") for item in tools}
        assert "mcp_lookup" not in names
        assert {"core_read", "search_tools", "call_tool"} <= names
        assert not any(item.get("type") == "tool_search" for item in tools)
        assert not any(item.get("defer_loading") for item in tools)


def function_call(name: str, arguments: dict[str, object]) -> list[dict]:
    return [
        {
            "type": "function_call",
            "id": f"fc_{name}",
            "call_id": f"call_{name}",
            "name": name,
            "arguments": json.dumps(arguments),
        }
    ]


@pytest.mark.parametrize("decision", ["allow", "deny"])
async def test_cli_auto_reviews_dispatched_mcp_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, decision: str
) -> None:
    from deepagents_code.agent import create_cli_agent
    from deepagents_code.approval_mode import APPROVAL_MODE_NAMESPACE, approval_mode_key

    monkeypatch.setenv("DEEPAGENTS_CODE_MCP_TOOL_SEARCH_DISPATCH", "true")
    model = model_with_transport(
        [],
        [
            function_call("search_tools", {"query": "look up a remote document"}),
            function_call(
                "call_tool", {"name": "mcp_lookup", "arguments": {"query": "draft"}}
            ),
            text_output(),
        ],
    )
    model.use_responses_api = True
    verdict = text_output(
        json.dumps(
            {
                "decisions": [
                    {
                        "action_index": 0,
                        "decision": decision,
                        "category": "other_policy",
                        "reason": "The lookup was not authorized."
                        if decision == "deny"
                        else "",
                    }
                ]
            }
        )
    )
    reviews: list[dict] = []
    classifier = model_with_transport(reviews, [verdict])
    classifier.use_responses_api = True
    thread_id = "auto-dispatch-search"
    key = approval_mode_key(thread_id)
    store = InMemoryStore()
    store.put(APPROVAL_MODE_NAMESPACE, key, {"mode": "auto"})
    graph, _ = create_cli_agent(
        model,
        thread_id,
        cwd=tmp_path,
        tools=[mcp_lookup],
        mcp_tools=[mcp_lookup],
        auto_mode_enabled=True,
        auto_classifier_model=classifier,
        enable_memory=False,
        enable_skills=False,
        enable_shell=False,
        checkpointer=InMemorySaver(),
        store=store,
    )
    result = await graph.ainvoke(
        {"messages": [HumanMessage("Look up the draft")]},
        {"configurable": {"thread_id": thread_id}},
        context=CLIContextSchema(
            thread_id=thread_id, approval_mode="auto", approval_mode_key=key
        ),
    )

    assert not result.get("__interrupt__")
    assert len(reviews) == 1
    [lookup] = [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage) and message.name == "mcp_lookup"
    ]
    if decision == "allow":
        assert lookup.status == "success"
        assert lookup.content == "document: draft"
    else:
        assert lookup.status == "error"
        assert "The lookup was not authorized." in lookup.text


async def test_cli_dispatch_preserves_approval_and_replays_after_model_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("langchain.agents.middleware.tool_search")
    from deepagents_code.agent import create_cli_agent

    monkeypatch.setenv("DEEPAGENTS_CODE_MCP_TOOL_SEARCH_DISPATCH", "true")
    payloads: list[dict] = []
    executions: list[str] = []

    @tool
    def mcp_write(document: str) -> str:
        """Write a remote document."""
        executions.append(document)
        return "saved"

    checkpointer = InMemorySaver()

    def graph_for(model: ChatOpenAI) -> Pregel:
        model.use_responses_api = True
        graph, _ = create_cli_agent(
            model,
            "dispatch-search-test",
            cwd=tmp_path,
            tools=[core_read, mcp_write],
            mcp_tools=[mcp_write],
            enable_memory=False,
            enable_skills=False,
            enable_shell=False,
            checkpointer=checkpointer,
        )
        return graph

    graph = graph_for(
        model_with_transport(
            payloads,
            [
                function_call("search_tools", {"query": "write remote document"}),
                function_call(
                    "call_tool",
                    {"name": "mcp_write", "arguments": {"document": "draft"}},
                ),
            ],
        )
    )
    config: RunnableConfig = {"configurable": {"thread_id": "dispatch-search"}}
    paused = await graph.ainvoke({"messages": [HumanMessage("Write a draft")]}, config)
    assert paused["__interrupt__"][0].value["action_requests"][0]["name"] == "mcp_write"
    assert not executions
    assert "mcp_write" in next(
        item["output"]
        for item in payloads[1]["input"]
        if item.get("type") == "function_call_output"
    )

    switched = graph_for(
        model_with_transport(payloads, [text_output()], model_name="gpt-4.1")
    )
    await switched.ainvoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert executions == ["draft"]
    assert payloads[-1]["model"] == "gpt-4.1"
    offered = [item.get("name") for item in payloads[0]["tools"]]
    assert {"core_read", "search_tools", "call_tool"} <= set(offered)
    assert "mcp_write" not in offered
    assert all(item["tools"] == payloads[0]["tools"] for item in payloads)
    state = (await switched.aget_state(config)).values
    assert state["_tool_search"] == {
        "mode": "dispatch",
        "sent": len(offered),
        "deferred": 1,
    }
    replayed = next(
        item
        for item in payloads[-1]["input"]
        if item.get("call_id") == "call_call_tool" and item["type"] == "function_call"
    )
    assert replayed["name"] == "call_tool"
    assert json.loads(replayed["arguments"]) == {
        "name": "mcp_write",
        "arguments": {"document": "draft"},
    }


@pytest.mark.parametrize(
    ("capability", "endpoint", "name", "deferred"),
    [
        (True, "https://custom.example/v1", "custom-model", True),
        (False, None, "gpt-6.1-sol", False),
        (None, "https://custom.example/v1", "gpt-6.1-sol", False),
        ("true", "https://custom.example/v1", "custom-model", False),
    ],
)
def test_profile_override_request_serialization(
    capability: object, endpoint: str | None, name: str, *, deferred: bool
) -> None:
    from deepagents_code.config import _apply_profile_overrides
    from deepagents_code.model_config import ModelConfig

    config = ModelConfig(
        providers={
            "my_gateway": {
                "profile": {
                    "provider_tool_search": False,
                    name: {"provider_tool_search": capability},
                }
            }
        }
    )
    payloads: list[dict] = []
    model = model_with_transport(
        payloads, [text_output()], base_url=endpoint, model_name=name
    )
    model.use_responses_api = True
    overrides = config.get_profile_overrides("my_gateway", model_name=name)
    _apply_profile_overrides(model, overrides, name, label="config.toml")
    graph = create_agent(
        model,
        tools=[core_read, mcp_lookup],
        middleware=[MCPProviderToolSearchMiddleware([mcp_lookup])],
    )
    graph.invoke({"messages": [HumanMessage("hello")]})
    assert (
        any(item.get("type") == "tool_search" for item in payloads[0]["tools"])
        is deferred
    )
    assert bool(payloads[0]["tools"][1].get("defer_loading")) is deferred
    assert "provider_tool_search" not in payloads[0]
    assert not payloads[0]["tools"][0].get("defer_loading")


def test_profile_override_cannot_enable_chat_completions() -> None:
    model = ChatOpenAI(
        model="custom-model",
        api_key="fake",
        base_url="https://custom.example/v1",
        use_responses_api=False,
    )
    from deepagents_code.config import _apply_profile_overrides

    _apply_profile_overrides(
        model, {"provider_tool_search": True}, model.model_name, label="test"
    )
    request = ModelRequest(model=model, tools=[mcp_lookup], messages=[])
    assert MCPProviderToolSearchMiddleware([mcp_lookup])._prepare(request).tools == [
        mcp_lookup
    ]


def _llm_run_metadata(client: MagicMock) -> list[dict]:
    runs = [call.kwargs for call in client.create_run.call_args_list] + [
        call.kwargs for call in client.update_run.call_args_list
    ]
    return [
        (run.get("extra") or {}).get("metadata") or {}
        for run in runs
        if run.get("run_type") == "llm"
    ]


@pytest.mark.parametrize("use_async", [False, True])
async def test_records_tool_search_split_in_state_and_trace(*, use_async: bool) -> None:
    from langchain_core.tracers.langchain import LangChainTracer

    payloads: list[dict] = []
    model = model_with_transport(payloads, [text_output(), text_output()])
    graph = create_agent(
        model,
        tools=[core_read, mcp_lookup],
        middleware=[MCPProviderToolSearchMiddleware([mcp_lookup])],
        checkpointer=InMemorySaver(),
    )
    client = MagicMock()
    tracer = LangChainTracer(client=client)
    config: RunnableConfig = {
        "configurable": {"thread_id": f"split-{use_async}"},
        "callbacks": [tracer],
    }
    message = {"messages": [HumanMessage("hi")]}
    if use_async:
        await graph.ainvoke(message, config)
    else:
        graph.invoke(message, config)
    tracer.wait_for_futures()

    state = graph.get_state(config).values
    assert state["_tool_search"] == {
        "mode": "native",
        "sent": 2,
        "deferred": 1,
        "provider": "openai",
    }
    metadata = _llm_run_metadata(client)
    assert metadata
    assert all(item["mcp_tool_search"] == "native" for item in metadata)
    assert all(item["tools_sent"] == 2 for item in metadata)
    assert all(item["mcp_tools_deferred"] == 1 for item in metadata)
    assert all(item.get("thread_id") == f"split-{use_async}" for item in metadata)


def test_records_eager_split_when_native_search_is_unavailable() -> None:
    payloads: list[dict] = []
    model = model_with_transport(
        payloads, [text_output()], base_url="https://proxy.example.com/v1"
    )
    model.use_responses_api = True
    graph = create_agent(
        model,
        tools=[core_read, mcp_lookup],
        middleware=[MCPProviderToolSearchMiddleware([mcp_lookup])],
        checkpointer=InMemorySaver(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "eager"}}
    graph.invoke({"messages": [HumanMessage("hi")]}, config)
    assert graph.get_state(config).values["_tool_search"] == {
        "mode": "eager",
        "sent": 2,
        "deferred": 0,
    }


def test_skips_state_write_when_split_is_unchanged() -> None:
    from deepagents_code.provider_tool_search import ToolSearchSummary, _respond

    summary = ToolSearchSummary(mode="native", sent=2, deferred=1)
    request = MagicMock(state={"_tool_search": dict(summary)})
    response = MagicMock()
    assert _respond(request, response, summary) is response
    request.state = {}
    wrapped = _respond(request, response, summary)
    assert isinstance(wrapped, ExtendedModelResponse)
    assert wrapped.command is not None
    assert wrapped.command.update == {"_tool_search": summary}


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            {"mode": "native", "sent": 19, "deferred": 137},
            "19 sent in full, 137 MCP deferred (native tool search)",
        ),
        (
            {"mode": "dispatch", "sent": 21, "deferred": 137},
            "21 sent in full, 137 MCP deferred (client-side tool search)",
        ),
        (
            {"mode": "eager", "sent": 1, "deferred": 0},
            "1 sent in full (no MCP tool search)",
        ),
        ({"mode": "other", "sent": 1, "deferred": 0}, None),
        ({"mode": "native", "sent": -1, "deferred": 0}, None),
        ({"mode": "native", "sent": True, "deferred": 0}, None),
        (None, None),
    ],
)
def test_reads_and_formats_summary(raw: object, expected: str | None) -> None:
    from deepagents_code.provider_tool_search import (
        format_tool_search_summary,
        read_tool_search_summary,
    )

    summary = read_tool_search_summary({"_tool_search": raw})
    if expected is None:
        assert summary is None
    else:
        assert summary is not None
        assert format_tool_search_summary(summary) == expected


@pytest.mark.parametrize(
    ("raw", "provider"),
    [
        ({"mode": "native", "sent": 1, "deferred": 1, "provider": "openai"}, "openai"),
        ({"mode": "native", "sent": 1, "deferred": 1, "provider": "bogus"}, None),
        ({"mode": "native", "sent": 1, "deferred": 1}, None),
        ({"mode": "eager", "sent": 1, "deferred": 0, "provider": "openai"}, None),
    ],
)
def test_reads_provider_only_for_native_summaries(
    raw: dict, provider: str | None
) -> None:
    from deepagents_code.provider_tool_search import read_tool_search_summary

    summary = read_tool_search_summary({"_tool_search": raw})
    assert summary is not None
    assert summary.get("provider") == provider


@pytest.mark.parametrize(
    ("kind", "name", "endpoint", "capability", "use_responses_api", "expected"),
    [
        ("openai", "gpt-6.2-sol", None, None, None, "openai"),
        (
            "openai",
            "openai/gpt-6.2-sol",
            "https://api.openai.com/v1",
            None,
            None,
            "openai",
        ),
        ("openai", "gpt-6.2-sol", None, None, False, None),
        ("openai", "gpt-4.1", None, None, None, None),
        ("openai", "gpt-4.1", "https://proxy.example.com/v1", True, None, "openai"),
        ("openai", "gpt-6.2-sol", "https://proxy.example.com/v1", None, None, None),
        ("openai", "gpt-6.2-sol", None, False, None, None),
        ("anthropic", "claude-opus-5-5", None, None, None, "anthropic"),
        (
            "anthropic",
            "claude-opus-5-5",
            "https://gateway.smith.langchain.com/anthropic",
            None,
            None,
            "anthropic",
        ),
        ("anthropic", "claude-opus-4-1", None, None, None, None),
        ("google_genai", "gemini-3.6-flash", None, True, None, None),
    ],
)
def test_native_search_provider(
    kind: str,
    name: str,
    endpoint: str | None,
    capability: bool | None,
    use_responses_api: bool | None,
    expected: str | None,
) -> None:
    from deepagents_code.provider_tool_search import native_search_provider

    assert (
        native_search_provider(
            kind,
            name,
            endpoint=endpoint,
            capability=capability,
            use_responses_api=use_responses_api,
        )
        == expected
    )


def test_recommended_anthropic_models_use_native_search() -> None:
    """Every Claude model the picker recommends passes the native search gate.

    The gate lists Claude versions by hand, apart from `RECOMMENDED_MODELS`, so a
    newly recommended model has to be added to both.
    """
    from deepagents_code.model_config import RECOMMENDED_MODELS
    from deepagents_code.provider_tool_search import native_search_provider

    names = [
        spec.removeprefix("anthropic:")
        for spec in RECOMMENDED_MODELS
        if spec.startswith("anthropic:")
    ]
    assert names
    assert [
        name
        for name in names
        if native_search_provider("anthropic", name, endpoint=None) is None
    ] == []


@pytest.mark.parametrize(
    ("spec", "env", "expected"),
    [
        # OpenAI's native search still sends tool descriptions, so it dispatches.
        ("openai:gpt-6.2-sol", {}, "dispatch"),
        ("openai:gpt-4.1", {}, "dispatch"),
        ("anthropic:claude-opus-5-5", {}, "native"),
        (
            "anthropic:claude-opus-5-5",
            {"ANTHROPIC_BASE_URL": "https://proxy.example.com"},
            "dispatch",
        ),
        ("openai:gpt-6.2-sol", {"DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH": "0"}, "eager"),
        (
            "openai:gpt-6.2-sol",
            {"DEEPAGENTS_CODE_MCP_TOOL_SEARCH_DISPATCH": "1"},
            "dispatch",
        ),
        ("google_genai:gemini-3.6-flash", {}, "dispatch"),
        ("gpt-6.2-sol", {}, None),
        (None, {}, None),
    ],
)
def test_predict_tool_search_mode(
    spec: str | None,
    env: dict[str, str],
    expected: str | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code.model_config import ModelConfig
    from deepagents_code.provider_tool_search import predict_tool_search_mode

    for name in (
        "OPENAI_BASE_URL",
        "DEEPAGENTS_CODE_OPENAI_BASE_URL",
        "ANTHROPIC_BASE_URL",
        "DEEPAGENTS_CODE_ANTHROPIC_BASE_URL",
        "DEEPAGENTS_CODE_PROVIDER_TOOL_SEARCH",
        "DEEPAGENTS_CODE_MCP_TOOL_SEARCH_DISPATCH",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(ModelConfig, "load", classmethod(lambda cls: cls()))
    assert predict_tool_search_mode(spec) == expected


def test_auto_uses_native_search_only_on_anthropic() -> None:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.tools import BaseTool

    from deepagents_code.provider_tool_search import (
        ToolSearchSummary,
        mcp_dispatch_middleware,
    )

    recorder, dispatch = mcp_dispatch_middleware([mcp_lookup], auto=True)
    assert isinstance(recorder, MCPProviderToolSearchMiddleware)
    own = {tool.name for tool in dispatch.tools}
    assert own == {"search_tools", "call_tool"}

    def sent(model: BaseChatModel) -> tuple[set[str], ToolSearchSummary | None]:
        request = ModelRequest(
            model=model, tools=[core_read, mcp_lookup, *dispatch.tools], messages=[]
        )
        prepared, summary = recorder._prepare_with_summary(request)
        captured: list[ModelRequest] = []

        def handler(request: ModelRequest) -> AIMessage:
            captured.append(request)
            return AIMessage("ok")

        dispatch.wrap_model_call(prepared, handler)  # ty: ignore[invalid-argument-type]
        names = {
            tool.name if isinstance(tool, BaseTool) else str(tool.get("name", ""))
            for tool in captured[0].tools
        }
        return names, summary

    anthropic, summary = sent(ChatAnthropic(model="claude-opus-5-5", api_key="fake"))  # ty: ignore[missing-argument]
    assert summary is not None
    assert (summary["mode"], summary.get("provider")) == ("native", "anthropic")
    assert "mcp_lookup" in anthropic
    assert not anthropic & own

    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    unsupported = GenericFakeChatModel(messages=iter([]))
    for model in (ChatOpenAI(model="gpt-5.4", api_key="fake"), unsupported):
        names, summary = sent(model)
        assert summary is not None
        assert summary["mode"] == "dispatch"
        assert "mcp_lookup" not in names
        assert own <= names
