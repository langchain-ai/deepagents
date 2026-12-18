"""End-to-end tests for `CodeInterpreterMiddleware` with a fake LLM.

Regression gate for the sync tool handler: before the worker-thread
refactor, sync `invoke` ran `ctx.eval`, which cannot dispatch async
host functions (PTC bridges are `is_async=True`). Any eval that
referenced `tools.*` surfaced as:

    <error type="ConcurrentEval">sync ctx.eval dispatched a registered
    async host function; use ctx.eval_async for code that awaits async
    host calls</error>

We reproduce the exact production snippet on both the sync and async
handlers and assert it no longer errors.
"""

from __future__ import annotations

import asyncio
from collections.abc import (
    Callable,  # noqa: TC003 — pydantic resolves field annotations at runtime
    Iterator,  # noqa: TC003 — pydantic resolves field annotations at runtime
    Sequence,  # noqa: TC003 — pydantic resolves field annotations at runtime
)
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Any
from uuid import uuid4

import pytest
from deepagents import create_deep_agent
from langchain.tools import (
    ToolRuntime,  # noqa: TC002  # tool decorator resolves type hints at import time
)
from langchain_core.callbacks import (
    BaseCallbackHandler,
    CallbackManagerForLLMRun,
)
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig  # noqa: TC002
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from langchain_quickjs import CodeInterpreterMiddleware
from tests._common import FakeChatModel

if TYPE_CHECKING:
    from uuid import UUID

# The exact snippet a model produced in production when this regressed.
_EVAL_CODE = "var result = tools.listUserIds({}); result;"


@tool
def list_user_ids() -> list[int]:
    """List user IDs."""
    return [1, 21, 35, 41, 42, 43]


@tool("sync_label")
def sync_label_tool(value: str) -> str:
    """Return a labeled value from a synchronous LangChain tool."""
    return f"sync:{value}"


@tool("async_label")
async def async_label_tool(value: str) -> str:
    """Return a labeled value from an asynchronous LangChain tool."""
    await asyncio.sleep(0)
    return f"async:{value}"


@tool("runtime_configurable")
def runtime_configurable(value: str, runtime: ToolRuntime) -> str:
    """Return configurable runtime data for testing ToolRuntime context propagation."""
    return f"{value}:{runtime.config['configurable']['user_id']}"


@tool("always_fails")
async def always_fails(value: str) -> str:
    """Raise to verify host-call failures surface to the model."""
    await asyncio.sleep(0)
    msg = f"boom:{value}"
    raise RuntimeError(msg)


@tool("stream_progress")
async def stream_progress(value: str, runtime: ToolRuntime) -> str:
    """Emit one output delta before returning."""
    runtime.emit_output_delta({"progress": value})
    return f"done:{value}|{runtime.tool_call_id}"


@tool
def echo_foo(foo: str) -> str:
    """Echo the value of `foo`."""
    return f"got {foo}"


@tool
def get_user_count() -> int:
    """Return a count of users."""
    return 7


@tool
def get_user_profile() -> dict[str, Any]:
    """Return a small user profile object."""
    return {"id": 21, "name": "Bob", "tags": ["admin", "ops"]}


@tool
def get_user_profile_with_dates() -> dict[str, Any]:
    """Return a user profile containing nested datetimes (non JS-native values)."""
    return {
        "id": 21,
        "created_at": datetime(2024, 1, 1, 12, 30),  # noqa: DTZ001 — fixture
        "events": [
            {"seen_at": datetime(2024, 1, 2, 15, 45)}  # noqa: DTZ001 — fixture
        ],
    }


@tool
def get_user_email_or_none(user_id: int) -> str | None:
    """Return an email if the user has one, otherwise None."""
    return None if user_id < 0 else "alice@example.com"


@tool
def echo_call_id(
    value: str,
    correlation: Annotated[str, InjectedToolCallId],
) -> str:
    """Return the synthetic tool_call_id back to the caller."""
    return f"{value}|{correlation}"


class _StreamingFakeChatModel(BaseChatModel):
    responses: list[AIMessage] = Field(default_factory=list)
    tools: Sequence[dict[str, Any] | type | Callable | BaseTool] = ()
    _idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "streaming-fake"

    def _generate(
        self,
        messages: Sequence[Any],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del messages, stop, run_manager, kwargs
        index = min(self._idx, len(self.responses) - 1)
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=self.responses[index])])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        del tool_choice, kwargs
        self.tools = tools
        return self


def _script(code: str, *, final_message: str = "Done.") -> Iterator[AIMessage]:
    return iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "eval",
                        "args": {"code": code},
                        "id": "call_1",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content=final_message),
        ]
    )


def _make_agent(
    code: str,
    middleware: CodeInterpreterMiddleware,
    *,
    final_message: str = "Done.",
    streaming: bool = False,
) -> Any:
    responses = list(_script(code, final_message=final_message))
    model: BaseChatModel = (
        _StreamingFakeChatModel(responses=responses)
        if streaming
        else FakeChatModel(messages=iter(responses))
    )
    return create_deep_agent(model=model, middleware=[middleware])


def _make_agent_with_messages(
    messages: Iterator[AIMessage],
    middleware: CodeInterpreterMiddleware,
) -> Any:
    return create_deep_agent(
        model=FakeChatModel(messages=messages),
        middleware=[middleware],
    )


def _eval_tool_message(result: dict[str, Any]) -> ToolMessage:
    messages = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == "eval"
    ]
    assert messages, "expected at least one eval ToolMessage"
    return messages[-1]


def _assert_no_error(content: str) -> None:
    assert "ConcurrentEval" not in content, content
    assert "<error" not in content, content


def _assert_result_contains(content: str, expected: str) -> None:
    assert "<error" not in content, content
    assert "<result" in content, content
    assert expected in content, content


def test_deepagent_with_quickjs_interpreter_sync() -> None:
    """Basic sync test with QuickJS interpreter."""
    result = _make_agent(
        "6 * 7",
        CodeInterpreterMiddleware(),
        final_message="The answer is 42.",
    ).invoke(
        {"messages": [HumanMessage(content="Use the eval tool to calculate 6 * 7")]}
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "42")
    assert result["messages"][-1].content == "The answer is 42."


def test_deepagent_with_quickjs_list_returning_foreign_function_sync() -> None:
    """A PTC tool returning a Python `list` surfaces as a native JS Array."""
    code = "const ids = await tools.listUserIds({});\nids.join(',');"
    result = _make_agent(code, CodeInterpreterMiddleware(ptc=[list_user_ids])).invoke(
        {
            "messages": [
                HumanMessage(
                    content="Use the eval tool to print the available user ids"
                )
            ]
        }
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "1,21,35,41,42,43")


def test_ptc_int_return_is_native_js_number() -> None:
    """A PTC tool returning a Python `int` surfaces as a JS `number`."""
    code = "const n = await tools.getUserCount({});\n`${typeof n}:${n + 1}`;"
    result = _make_agent(code, CodeInterpreterMiddleware(ptc=[get_user_count])).invoke(
        {"messages": [HumanMessage(content="go")]}
    )
    _assert_result_contains(_eval_tool_message(result).content, "number:8")


def test_ptc_dict_return_is_native_js_object() -> None:
    """A PTC tool returning a Python `dict` surfaces as a JS object."""
    code = (
        "const u = await tools.getUserProfile({});\n"
        "`${u.id}:${u.name}:${u.tags.join(',')}`;"
    )
    result = _make_agent(
        code, CodeInterpreterMiddleware(ptc=[get_user_profile])
    ).invoke({"messages": [HumanMessage(content="go")]})
    _assert_result_contains(_eval_tool_message(result).content, "21:Bob:admin,ops")


def test_ptc_dict_with_nested_non_native_values_does_not_break_eval() -> None:
    """A PTC tool returning nested non-native values should not break eval."""
    code = (
        "const u = await tools.getUserProfileWithDates({});\n"
        "`${u.id}:${u.created_at}:${u.events[0].seen_at}`;"
    )
    result = _make_agent(
        code,
        CodeInterpreterMiddleware(ptc=[get_user_profile_with_dates]),
    ).invoke({"messages": [HumanMessage(content="go")]})

    _assert_result_contains(
        _eval_tool_message(result).content,
        "21:2024-01-01 12:30:00:2024-01-02 15:45:00",
    )


def test_ptc_none_return_is_js_null() -> None:
    """A PTC tool returning `None` surfaces as JS `null`."""
    code = "const r = await tools.getUserEmailOrNone({user_id: -1});\n`${r === null}`;"
    result = _make_agent(
        code, CodeInterpreterMiddleware(ptc=[get_user_email_or_none])
    ).invoke({"messages": [HumanMessage(content="go")]})
    _assert_result_contains(_eval_tool_message(result).content, "true")


def test_ptc_injects_tool_call_id_per_call() -> None:
    """`InjectedToolCallId` receives a fresh id on each PTC sub-call."""
    code = (
        "const a = await tools.echoCallId({value: 'a'});\n"
        "const b = await tools.echoCallId({value: 'b'});\n"
        "`${a !== b}:${a.startsWith('a|')}:${b.startsWith('b|')}`;"
    )
    result = _make_agent(code, CodeInterpreterMiddleware(ptc=[echo_call_id])).invoke(
        {"messages": [HumanMessage(content="go")]}
    )
    _assert_result_contains(_eval_tool_message(result).content, "true:true:true")


def test_ptc_calls_surface_in_native_tool_stream() -> None:
    """PTC calls use the standard tool-call stream with correlated IDs."""
    code = "await tools.streamProgress({value: 'working'})"
    agent = _make_agent(
        code,
        CodeInterpreterMiddleware(ptc=[stream_progress]),
        streaming=True,
    )
    events = list(
        agent.stream(
            {"messages": [HumanMessage(content="go")]},
            stream_mode="tools",
        )
    )

    started = [event for event in events if event["event"] == "tool-started"]
    assert [event["tool_name"] for event in started] == ["eval", "stream_progress"]
    outer_id, ptc_id = (event["tool_call_id"] for event in started)
    deltas = [event for event in events if event["event"] == "tool-output-delta"]
    assert [(event["tool_call_id"], event["delta"]) for event in deltas] == [
        (ptc_id, {"progress": "working"})
    ]
    outputs = {
        event["tool_call_id"]: event["output"]
        for event in events
        if event["event"] == "tool-finished"
    }
    assert set(outputs) == {outer_id, ptc_id}
    assert outputs[ptc_id].startswith("done:working|ptc_stream_progress_")
    assert not [event for event in events if event["event"] == "tool-error"]


def test_ptc_calls_do_not_add_child_graph_messages() -> None:
    """Streaming visibility does not add the inner call to graph state."""
    code = "await tools.syncLabel({value: 'inner'})"
    result = _make_agent(
        code,
        CodeInterpreterMiddleware(ptc=[sync_label_tool]),
    ).invoke({"messages": [HumanMessage(content="go")]})

    assert [message.type for message in result["messages"]] == [
        "human",
        "ai",
        "tool",
        "ai",
    ]
    assert result["messages"][-2].name == "eval"


def test_shared_middleware_instance_still_isolates_repl_state_across_agents() -> None:
    """Separate agent instances do not reuse interpreter globals."""
    middleware = CodeInterpreterMiddleware()
    config = {"configurable": {"thread_id": "shared-thread"}}

    first = _make_agent_with_messages(
        iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "globalThis.shared = 123; 'ok';"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        middleware,
    ).invoke(
        {"messages": [HumanMessage(content="seed the interpreter")]}, config=config
    )
    _assert_result_contains(_eval_tool_message(first).content, "ok")

    second = _make_agent_with_messages(
        iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "typeof shared;"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        middleware,
    ).invoke(
        {"messages": [HumanMessage(content="read the interpreter state")]},
        config=config,
    )
    _assert_result_contains(_eval_tool_message(second).content, "undefined")


def test_fresh_middleware_instance_gets_fresh_repl_state() -> None:
    """A new middleware object starts with an empty interpreter slot."""
    config = {"configurable": {"thread_id": "shared-thread"}}
    first = _make_agent_with_messages(
        iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "globalThis.shared = 123; 'ok';"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        CodeInterpreterMiddleware(),
    ).invoke(
        {"messages": [HumanMessage(content="seed the interpreter")]}, config=config
    )
    _assert_result_contains(_eval_tool_message(first).content, "ok")

    second = _make_agent_with_messages(
        iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "typeof shared;"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        ),
        CodeInterpreterMiddleware(),
    ).invoke(
        {"messages": [HumanMessage(content="read the interpreter state")]},
        config=config,
    )
    _assert_result_contains(_eval_tool_message(second).content, "undefined")


def test_deepagent_with_quickjs_mixed_foreign_function_sync() -> None:
    """Verify sync eval can call sync and async LangChain tools in one run."""
    code = (
        "const [left, right] = await Promise.all([\n"
        "  tools.syncLabel({value: 'left'}),\n"
        "  tools.asyncLabel({value: 'right'}),\n"
        "]);\n"
        "`${left}|${right}`;"
    )
    result = _make_agent(
        code,
        CodeInterpreterMiddleware(ptc=[sync_label_tool, async_label_tool]),
    ).invoke(
        {
            "messages": [
                HumanMessage(content="Use the eval tool to call sync and async tools")
            ]
        }
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "sync:left|async:right")


def test_quickjs_sync_timeout_error() -> None:
    """Verify sync eval path surfaces QuickJS eval timeouts."""
    result = _make_agent(
        "while (true) {}",
        CodeInterpreterMiddleware(timeout=1),
        final_message="timeout hit",
    ).invoke(
        {
            "messages": [
                HumanMessage(content="Use the eval tool and keep looping until timeout")
            ]
        }
    )

    tool_message = _eval_tool_message(result)
    assert '<error type="Timeout">' in tool_message.content
    assert result["messages"][-1].content == "timeout hit"


def test_ptc_errors_surface_in_native_tool_stream() -> None:
    """PTC failures close the standard tool stream with the original error."""
    agent = _make_agent(
        "await tools.alwaysFails({value: 'stream'})",
        CodeInterpreterMiddleware(ptc=[always_fails]),
        streaming=True,
    )
    events: list[dict[str, Any]] = []

    with pytest.raises(RuntimeError, match="boom:stream"):
        events.extend(
            agent.stream(
                {"messages": [HumanMessage(content="go")]},
                stream_mode="tools",
            )
        )

    started = [event for event in events if event["event"] == "tool-started"]
    assert [event["tool_name"] for event in started] == ["eval", "always_fails"]
    outer_id, ptc_id = (event["tool_call_id"] for event in started)
    errors = {
        event["tool_call_id"]: event["message"]
        for event in events
        if event["event"] == "tool-error"
    }
    assert errors == {ptc_id: "boom:stream", outer_id: "boom:stream"}
    assert not [event for event in events if event["event"] == "tool-finished"]


def test_quickjs_sync_tool_exception_propagates() -> None:
    """Tool exceptions propagate as the original Python exception so
    ToolNode's default handler reraises and the agent crashes — same
    semantics as a non-quickjs tool that raises."""
    agent = _make_agent(
        "await tools.alwaysFails({value: 'x'})",
        CodeInterpreterMiddleware(ptc=[always_fails]),
    )
    with pytest.raises(RuntimeError, match="boom:x"):
        agent.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="Use the eval tool to call the async tool that raises"
                    )
                ]
            }
        )


def test_quickjs_sync_host_call_budget_exceeded() -> None:
    """Verify sync eval surfaces per-eval PTC call budget exhaustion."""
    result = _make_agent(
        "await tools.syncLabel({value: 'a'});\n"
        "await tools.syncLabel({value: 'b'});\n"
        "'done'",
        CodeInterpreterMiddleware(ptc=[sync_label_tool], max_ptc_calls=1),
    ).invoke(
        {"messages": [HumanMessage(content="Use eval and call sync_label twice.")]}
    )
    tool_message = _eval_tool_message(result)
    assert '<error type="PTCCallBudgetExceeded">' in tool_message.content
    assert "limit=1" in tool_message.content


def test_quickjs_sync_toolruntime_configurable_foreign_function() -> None:
    """Verify sync PTC tool calls see configurable runtime data."""
    result = _make_agent(
        "await tools.runtimeConfigurable({value: 'value'})",
        CodeInterpreterMiddleware(ptc=[runtime_configurable]),
    ).invoke(
        {
            "messages": [
                HumanMessage(
                    content="Use the eval tool to inspect configurable runtime"
                )
            ]
        },
        config={"configurable": {"user_id": "user-123"}},
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "value:user-123")


def test_quickjs_sync_parallel_agents_across_threads() -> None:
    """Verify many sync agents can run in parallel threads with REPL middleware."""

    def _run_agent(index: int) -> tuple[int, dict[str, object]]:
        result = _make_agent(
            f"{index} * 10",
            CodeInterpreterMiddleware(),
            final_message=f"done-{index}",
        ).invoke(
            {
                "messages": [
                    HumanMessage(content=f"Use the eval tool to multiply {index} by 10")
                ]
            }
        )
        return index, result

    with ThreadPoolExecutor(max_workers=8) as executor:
        runs = list(executor.map(_run_agent, range(12)))

    assert len(runs) == 12
    for index, result in runs:
        tool_message = _eval_tool_message(result)
        _assert_result_contains(tool_message.content, str(index * 10))
        assert result["messages"][-1].content == f"done-{index}"


def test_sync_ptc_eval_through_repl() -> None:
    """`invoke` path: the observed production snippet must not error."""
    result = _make_agent(
        _EVAL_CODE, CodeInterpreterMiddleware(ptc=[list_user_ids])
    ).invoke({"messages": [HumanMessage(content="go")]})
    _assert_no_error(_eval_tool_message(result).content)


async def test_async_ptc_eval_through_repl() -> None:
    """`ainvoke` path: same guard on the async handler."""
    result = await _make_agent(
        _EVAL_CODE,
        CodeInterpreterMiddleware(ptc=[list_user_ids]),
    ).ainvoke({"messages": [HumanMessage(content="go")]})
    _assert_no_error(_eval_tool_message(result).content)


def test_wrong_arg_name_surfaces_to_model() -> None:
    """Document what the model sees when JS calls a tool with a misspelled arg."""
    agent = create_deep_agent(
        model=FakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "eval",
                                "args": {
                                    "code": 'await tools.echoFoo({not_foo: "x"})',
                                },
                                "id": "call_1",
                                "type": "tool_call",
                            },
                        ],
                    ),
                    AIMessage(content="Done."),
                ]
            )
        ),
        middleware=[CodeInterpreterMiddleware(ptc=[echo_foo])],
    )
    result = agent.invoke({"messages": [HumanMessage(content="go")]})
    message_types = [message.type for message in result["messages"]]
    assert message_types == ["human", "ai", "tool", "ai"]
    tool_message = result["messages"][-2]
    assert tool_message.text.startswith("Error invoking tool")


@pytest.mark.parametrize("use_async", [False, True])
async def test_eval_rejects_keys_spilled_from_cut_code(use_async: bool) -> None:
    """An unescaped quote that ends `code` early spills the rest into extra keys."""
    call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "eval",
                "args": {"code": "tools.search({query: ", "foo": 'bar"})'},
                "id": "call_1",
                "type": "tool_call",
            },
        ],
    )
    agent = _make_agent_with_messages(
        iter([call, AIMessage(content="Done.")]), CodeInterpreterMiddleware()
    )
    payload = {"messages": [HumanMessage(content="go")]}
    if use_async:
        result = await agent.ainvoke(payload)
    else:
        result = await asyncio.to_thread(agent.invoke, payload)

    tool_message = _eval_tool_message(result)
    assert tool_message.status == "error"
    assert "`foo`" in tool_message.text
    assert 'unescaped `"`' in tool_message.text
    # Every eval that runs reports a `<result>` or an `<error>`.
    assert "<result" not in tool_message.text
    assert "<error" not in tool_message.text


def test_eval_without_code_reports_missing_code() -> None:
    call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "eval",
                "args": {"script": "1 + 1"},
                "id": "call_1",
                "type": "tool_call",
            },
        ],
    )
    agent = _make_agent_with_messages(
        iter([call, AIMessage(content="Done.")]), CodeInterpreterMiddleware()
    )
    result = agent.invoke({"messages": [HumanMessage(content="go")]})

    tool_message = _eval_tool_message(result)
    assert tool_message.status == "error"
    assert "code: Field required" in tool_message.text
    assert "unescaped" not in tool_message.text


class _ToolRunRecorder(BaseCallbackHandler):
    def __init__(self) -> None:
        self.runs: dict[str, tuple[UUID, UUID | None]] = {}

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self.runs[serialized["name"]] = (run_id, parent_run_id)


@pytest.mark.parametrize("use_async", [False, True])
async def test_ptc_and_task_runs_nest_under_eval(use_async: bool) -> None:
    """PTC calls and `task()` subagents are child runs of the eval run."""
    code = (
        "await tools.syncLabel({value: 'x'});\n"
        "await task({description: 'work', subagentType: 'worker'});"
    )
    agent = create_deep_agent(
        model=FakeChatModel(messages=_script(code)),
        middleware=[CodeInterpreterMiddleware(ptc=[sync_label_tool])],
        subagents=[
            {
                "name": "worker",
                "description": "Does work.",
                "system_prompt": "Do the work.",
                "model": FakeChatModel(messages=iter([AIMessage(content="done")])),
            }
        ],
    )
    recorder = _ToolRunRecorder()
    payload = {"messages": [HumanMessage(content="go")]}
    config: RunnableConfig = {"callbacks": [recorder]}
    if use_async:
        await agent.ainvoke(payload, config=config)
    else:
        await asyncio.to_thread(agent.invoke, payload, config)

    eval_run_id, _ = recorder.runs["eval"]
    assert recorder.runs["sync_label"][1] == eval_run_id
    assert recorder.runs["task"][1] == eval_run_id


def _call(name: str, **args: Any) -> AIMessage:
    tool_call = {"name": name, "args": args, "id": f"call_{uuid4().hex}"}
    return AIMessage(content="", tool_calls=[{**tool_call, "type": "tool_call"}])


def _subagent_case(
    parent: list[AIMessage],
    subagent_code: str,
    *,
    mode: str = "fork",
    snapshot_signing_key: str | None = None,
) -> tuple[Any, list[str]]:
    """Build a parent whose subagent records one value from its own eval."""
    seen: list[str] = []

    @tool
    def record(value: str) -> str:
        """Record a value."""
        seen.append(value)
        return value

    def middleware() -> CodeInterpreterMiddleware:
        return CodeInterpreterMiddleware(
            ptc=[record], snapshot_signing_key=snapshot_signing_key
        )

    subagent: dict[str, Any] = {
        "name": "sub",
        "description": "Does work.",
        "system_prompt": "Do the work.",
        "mode": mode,
        "model": FakeChatModel(messages=_script(subagent_code)),
    }
    if mode == "isolated":
        subagent["middleware"] = [middleware()]
    agent = create_deep_agent(
        model=FakeChatModel(messages=iter([*parent, AIMessage(content="Done.")])),
        middleware=[middleware()],
        subagents=[subagent],
        checkpointer=InMemorySaver(),
    )
    return agent, seen


async def _invoke(agent: Any, config: RunnableConfig, *, use_async: bool) -> Any:
    payload = {"messages": [HumanMessage(content="go")]}
    if use_async:
        return await agent.ainvoke(payload, config)
    return await asyncio.to_thread(agent.invoke, payload, config)


@pytest.mark.filterwarnings("ignore::langchain_core._api.LangChainBetaWarning")
@pytest.mark.parametrize("snapshot_signing_key", [None, "k"])
@pytest.mark.parametrize("use_async", [False, True])
async def test_forked_subagent_evals_in_its_own_slot(
    use_async: bool, snapshot_signing_key: str | None
) -> None:
    """A fork from JS `task()` starts from the parent's last snapshot.

    The parent is mid-eval, so the fork can't see `b`; its own `c` stays out of
    the parent.
    """
    agent, seen = _subagent_case(
        [
            _call("eval", code="var a = 1"),
            AIMessage(content="Done."),
            _call(
                "eval",
                code="var b = 2; await task({description: 'w', subagentType: 'sub'})",
            ),
            _call("eval", code="typeof c"),
        ],
        "var c = 3; await tools.record({value: [typeof a, typeof b].join()})",
        snapshot_signing_key=snapshot_signing_key,
    )
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    await _invoke(agent, config, use_async=use_async)
    result = await _invoke(agent, config, use_async=use_async)

    assert seen == ["number,undefined"]
    _assert_result_contains(_eval_tool_message(result).text, "undefined")


@pytest.mark.filterwarnings("ignore::langchain_core._api.LangChainBetaWarning")
@pytest.mark.parametrize("use_async", [False, True])
async def test_fork_from_task_tool_call_sees_live_state(use_async: bool) -> None:
    """A fork from a `task` tool call clones the parent's live REPL."""
    agent, seen = _subagent_case(
        [
            _call("eval", code="var a = 1"),
            _call("task", description="w", subagent_type="sub"),
            _call("eval", code="typeof c"),
        ],
        "var c = 3; await tools.record({value: typeof a})",
    )
    config: RunnableConfig = {"configurable": {"thread_id": "t"}}
    result = await _invoke(agent, config, use_async=use_async)

    assert seen == ["number"]
    _assert_result_contains(_eval_tool_message(result).text, "undefined")
    state = agent.get_state(config).values
    assert state["_quickjs_fork_source"] == state["_quickjs_slot_id"]


@pytest.mark.parametrize("use_async", [False, True])
async def test_isolated_subagent_starts_empty(use_async: bool) -> None:
    """An isolated subagent gets a fresh REPL, not the parent's."""
    agent, seen = _subagent_case(
        [
            _call("eval", code="var a = 1"),
            _call("task", description="w", subagent_type="sub"),
        ],
        "await tools.record({value: typeof a})",
        mode="isolated",
    )
    await _invoke(agent, {"configurable": {"thread_id": "t"}}, use_async=use_async)

    assert seen == ["undefined"]
