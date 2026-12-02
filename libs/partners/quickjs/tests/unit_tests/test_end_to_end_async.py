"""Async end-to-end tests for `CodeInterpreterMiddleware` with a fake LLM.

Covers the same integration surfaces as the prior quickjs e2e suite:
agent wiring, REPL execution, PTC tool calls, runtime propagation,
error surfacing, and concurrent agent runs.
"""

from __future__ import annotations

import asyncio
from collections.abc import (
    Iterator,  # noqa: TC003 — pydantic resolves field annotations at runtime
)
from typing import Any, NotRequired

import pytest
from deepagents import create_deep_agent
from deepagents.middleware import FilesystemMiddleware
from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    TodoListMiddleware,
    ToolCallRequest,
    ToolErrorMiddleware,
)
from langchain.tools import (
    ToolRuntime,  # noqa: TC002  # tool decorator resolves type hints at import time
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from langchain_quickjs import CodeInterpreterMiddleware
from tests._common import FakeChatModel


@tool
def list_user_ids() -> list[str]:
    """Return example user identifiers for QuickJS bridging tests."""
    return ["user_1", "user_2", "user_3"]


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


def _script(code: str, *, final_message: str = "done") -> Iterator[AIMessage]:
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
    final_message: str = "done",
) -> Any:
    return create_deep_agent(
        model=FakeChatModel(messages=_script(code, final_message=final_message)),
        middleware=[middleware],
    )


def _eval_tool_message(result: dict[str, Any]) -> ToolMessage:
    messages = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == "eval"
    ]
    assert messages, "expected at least one eval ToolMessage"
    return messages[-1]


def _assert_result_contains(content: str, expected: str) -> None:
    assert "<error" not in content, content
    assert "<result" in content, content
    assert expected in content, content


async def test_deepagent_with_quickjs_interpreter() -> None:
    """Basic async test with QuickJS interpreter."""
    result = await _make_agent(
        "6 * 7",
        CodeInterpreterMiddleware(),
        final_message="The answer is 42.",
    ).ainvoke(
        {"messages": [HumanMessage(content="Use the eval tool to calculate 6 * 7")]}
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "42")
    assert result["messages"][-1].content == "The answer is 42."


async def test_deepagent_with_quickjs_list_returning_foreign_function() -> None:
    """A PTC tool returning a Python `list` surfaces as a native JS Array."""
    code = "const ids = await tools.listUserIds({});\nids.join(',');"
    result = await _make_agent(
        code, CodeInterpreterMiddleware(ptc=[list_user_ids])
    ).ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Use the eval tool to print the available user ids"
                )
            ]
        }
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "user_1,user_2,user_3")


async def test_deepagent_with_quickjs_async_foreign_function() -> None:
    """Verify the eval tool can call sync and async LangChain tools in one run."""
    code = (
        "const [left, right] = await Promise.all([\n"
        "  tools.syncLabel({value: 'left'}),\n"
        "  tools.asyncLabel({value: 'right'}),\n"
        "]);\n"
        "`${left}|${right}`;"
    )
    result = await _make_agent(
        code,
        CodeInterpreterMiddleware(ptc=[sync_label_tool, async_label_tool]),
    ).ainvoke(
        {
            "messages": [
                HumanMessage(content="Use the eval tool to call sync and async tools")
            ]
        }
    )

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "sync:left|async:right")


async def test_quickjs_async_timeout_error() -> None:
    """Verify the async eval path surfaces QuickJS eval timeouts."""
    result = await _make_agent(
        "while (true) {}",
        CodeInterpreterMiddleware(timeout=1),
        final_message="timeout hit",
    ).ainvoke(
        {
            "messages": [
                HumanMessage(content="Use the eval tool and keep looping until timeout")
            ]
        }
    )

    tool_message = _eval_tool_message(result)
    assert '<error type="Timeout">' in tool_message.content
    assert result["messages"][-1].content == "timeout hit"


async def test_quickjs_async_tool_exception_propagates() -> None:
    """Tool exceptions propagate as the original Python exception so
    ToolNode's default handler reraises and the agent crashes — same
    semantics as a non-quickjs tool that raises."""
    agent = _make_agent(
        "await tools.alwaysFails({value: 'x'})",
        CodeInterpreterMiddleware(ptc=[always_fails]),
    )
    with pytest.raises(RuntimeError, match="boom:x"):
        await agent.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content="Use the eval tool to call the async tool that raises"
                    )
                ]
            }
        )


async def test_quickjs_async_host_call_budget_exceeded() -> None:
    """Verify async eval surfaces per-eval PTC call budget exhaustion."""
    result = await _make_agent(
        "await tools.syncLabel({value: 'a'});\n"
        "await tools.syncLabel({value: 'b'});\n"
        "'done'",
        CodeInterpreterMiddleware(ptc=[sync_label_tool], max_ptc_calls=1),
    ).ainvoke(
        {"messages": [HumanMessage(content="Use eval and call sync_label twice.")]}
    )
    tool_message = _eval_tool_message(result)
    assert '<error type="PTCCallBudgetExceeded">' in tool_message.content
    assert "limit=1" in tool_message.content


def _stalled_tool(cancelled: list[str]) -> Any:
    """Build a tool that never returns and records when it is cancelled."""

    @tool("stalled")
    async def stalled(value: str) -> str:
        """Wait forever, like a tool whose server never answers."""
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(value)
            raise
        return value

    return stalled


async def test_quickjs_async_stalled_tool_call_times_out() -> None:
    """A `tools.*` call that never returns fails the eval after `ptc_timeout`."""
    cancelled: list[str] = []
    result = await _make_agent(
        "await tools.stalled({value: 'x'})",
        CodeInterpreterMiddleware(ptc=[_stalled_tool(cancelled)], ptc_timeout=0.2),
        final_message="recovered",
    ).ainvoke({"messages": [HumanMessage(content="Use eval and call stalled.")]})

    tool_message = _eval_tool_message(result)
    assert '<error type="PTCCallTimeout">' in tool_message.content
    assert "tools.stalled did not finish within 0.2s" in tool_message.content
    assert result["messages"][-1].content == "recovered"
    assert cancelled == ["x"]


async def test_quickjs_async_caught_tool_timeout_is_opaque_to_the_script() -> None:
    """A script that catches a timed-out call cannot see why it failed."""
    code = (
        "try { await tools.stalled({value: 'x'}); 'no error' }"
        " catch (e) { `${e.name}:${e.message}` }"
    )
    result = await _make_agent(
        code,
        CodeInterpreterMiddleware(ptc=[_stalled_tool([])], ptc_timeout=0.2),
    ).ainvoke({"messages": [HumanMessage(content="Use eval and catch the error.")]})

    tool_message = _eval_tool_message(result)
    _assert_result_contains(tool_message.content, "HostError:Host function failed")
    assert "0.2s" not in tool_message.content


async def test_quickjs_async_eval_after_tool_timeout_still_runs() -> None:
    """The REPL stays usable for the next eval after a tool call times out."""
    model = FakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "await tools.stalled({value: 'x'})"},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "await tools.syncLabel({value: 'y'})"},
                            "id": "call_2",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="done"),
            ]
        )
    )
    middleware = CodeInterpreterMiddleware(
        ptc=[_stalled_tool([]), sync_label_tool], ptc_timeout=0.2
    )
    agent = create_deep_agent(model=model, middleware=[middleware])

    result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

    contents = {
        m.tool_call_id: m.content
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.name == "eval"
    }
    assert '<error type="PTCCallTimeout">' in contents["call_1"]
    _assert_result_contains(contents["call_2"], "sync:y")
    assert result["messages"][-1].content == "done"


async def test_quickjs_async_toolruntime_configurable_foreign_function() -> None:
    """Verify async PTC tool calls see configurable runtime data."""
    result = await _make_agent(
        "await tools.runtimeConfigurable({value: 'value'})",
        CodeInterpreterMiddleware(ptc=[runtime_configurable]),
    ).ainvoke(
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


async def test_quickjs_async_parallel_agents() -> None:
    """Verify many async agents can run in parallel with REPL middleware."""

    async def _run_agent(index: int) -> tuple[int, dict[str, object]]:
        result = await _make_agent(
            f"{index} * 10",
            CodeInterpreterMiddleware(),
            final_message=f"done-{index}",
        ).ainvoke(
            {
                "messages": [
                    HumanMessage(content=f"Use the eval tool to multiply {index} by 10")
                ]
            }
        )
        return index, result

    runs = await asyncio.gather(*(_run_agent(index) for index in range(25)))

    assert len(runs) == 25
    for index, result in runs:
        tool_message = _eval_tool_message(result)
        _assert_result_contains(tool_message.content, str(index * 10))
        assert result["messages"][-1].content == f"done-{index}"


class _ClaimState(AgentState):
    claims: NotRequired[dict[str, str]]


class _ClaimMiddleware(AgentMiddleware):
    state_schema = _ClaimState


@tool("write_claim")
def write_claim(claim_id: str, value: str, runtime: ToolRuntime) -> Command:
    """Store a claim in graph state."""
    claims = {**(runtime.state.get("claims") or {}), claim_id: value}
    message = ToolMessage(content="stored", tool_call_id=runtime.tool_call_id)
    return Command(update={"claims": claims, "messages": [message]})


@tool("read_claim")
def read_claim(claim_id: str, runtime: ToolRuntime) -> str:
    """Read a claim from graph state."""
    return (runtime.state.get("claims") or {}).get(claim_id, "missing")


@tool("route_claim")
def route_claim() -> Command:
    """Store a claim and route to another node."""
    return Command(goto="elsewhere", update={"claims": {"routed": "x"}})


@tool("resume_claim")
def resume_claim() -> Command:
    """Store a claim on the parent graph and resume it."""
    return Command(graph=Command.PARENT, resume="r", update={"claims": {"r": "x"}})


@tool("list_claim")
def list_claim() -> Command:
    """Store a claim as a list of key-value pairs."""
    return Command(update=[("claims", {"listed": "x"})])


@tool("mixed_claim")
def mixed_claim() -> list[Command]:
    """Store a claim, then route to another node."""
    return [Command(update={"claims": {"mixed": "x"}}), Command(goto="elsewhere")]


@tool("ask_human")
def ask_human() -> str:
    """Pause the run for a human answer."""
    return str(interrupt("ok?"))


_CLAIM_TOOLS = [
    write_claim,
    read_claim,
    route_claim,
    resume_claim,
    list_claim,
    mixed_claim,
    ask_human,
]


def _claim_agent(
    code: str, *, ptc_middleware: tuple[AgentMiddleware, ...] = (), **kwargs: Any
) -> Any:
    return create_agent(
        model=FakeChatModel(messages=_script(code)),
        middleware=[
            TodoListMiddleware(),
            FilesystemMiddleware(),
            _ClaimMiddleware(),
            CodeInterpreterMiddleware(
                ptc=["write_todos", "write_file", *_CLAIM_TOOLS],
                ptc_middleware=ptc_middleware,
            ),
        ],
        **kwargs,
    )


_GO = {"messages": [HumanMessage(content="go")]}
_WRITE_C1 = "await tools.writeClaim({claim_id: 'c1', value: 'v1'});\n"


async def test_ptc_state_updates_apply_and_are_readable_in_same_eval() -> None:
    """`tools.*` state updates land in the graph and later calls see them."""
    code = (
        "await tools.writeTodos({todos: [{content: 'a', status: 'pending'}]});\n"
        + _WRITE_C1
        + "await tools.writeFile({file_path: '/one.txt', content: '1'});\n"
        "await tools.writeFile({file_path: '/two.txt', content: '2'});\n"
        "await tools.readClaim({claim_id: 'c1'})"
    )
    result = await _claim_agent(code).ainvoke(_GO)

    _assert_result_contains(_eval_tool_message(result).content, "v1")
    assert result["todos"] == [{"content": "a", "status": "pending"}]
    assert result["claims"] == {"c1": "v1"}
    assert {"/one.txt", "/two.txt"} <= set(result["files"])
    assert [m.name for m in result["messages"] if isinstance(m, ToolMessage)] == [
        "eval"
    ]


def test_ptc_state_updates_apply_under_sync_invoke() -> None:
    result = _claim_agent(_WRITE_C1 + "'ok'").invoke(_GO)

    assert result["claims"] == {"c1": "v1"}


@pytest.mark.parametrize(
    ("call", "returned"),
    [
        ("routeClaim", "Command(goto=...)"),
        ("resumeClaim", "Command(graph=..., resume=...)"),
        ("listClaim", "Command(update=...) as list"),
        ("mixedClaim", "Command(goto=...)"),
    ],
    ids=["goto", "graph-resume", "list-update", "mixed-list"],
)
async def test_ptc_unsupported_command_fails_eval_and_writes_nothing(
    call: str, returned: str
) -> None:
    """A `Command` eval cannot apply fails the eval; none of its result is written."""
    result = await _claim_agent(f"await tools.{call}({{}})").ainvoke(_GO)

    content = _eval_tool_message(result).content
    assert '<error type="UnsupportedCommand">' in content, content
    assert f"tools.{call} returned {returned}" in content
    assert "claims" not in result
    assert result["messages"][-1].content == "done"


async def test_ptc_state_updates_apply_once_after_interrupt_and_resume() -> None:
    code = _WRITE_C1 + "await tools.askHuman({})"
    agent = _claim_agent(code, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "t"}}

    await agent.ainvoke(_GO, config=config)
    assert "claims" not in (await agent.aget_state(config)).values
    result = await agent.ainvoke(Command(resume="yes"), config=config)

    _assert_result_contains(_eval_tool_message(result).content, "yes")
    assert result["claims"] == {"c1": "v1"}


@tool("slow")
async def slow_tool() -> str:
    """Sleep briefly so a sibling eval overlaps this one."""
    await asyncio.sleep(0.1)
    return "done"


async def test_quickjs_mode_call_overlapping_eval_fails_loudly() -> None:
    """Of two overlapping `mode="call"` evals, one fails and the other finishes."""
    model = FakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": "await tools.slow({})"},
                            "id": "call_slow",
                            "type": "tool_call",
                        },
                        {
                            "name": "eval",
                            "args": {"code": "await tools.slow({})"},
                            "id": "call_fast",
                            "type": "tool_call",
                        },
                    ],
                ),
                AIMessage(content="finished"),
            ]
        )
    )
    agent = create_deep_agent(
        model=model,
        middleware=[CodeInterpreterMiddleware(mode="call", ptc=[slow_tool])],
    )

    result = await agent.ainvoke({"messages": [HumanMessage(content="go")]})

    contents = {
        m.tool_call_id: m.content
        for m in result["messages"]
        if isinstance(m, ToolMessage) and m.name == "eval"
    }
    # The tool node may start either eval first; exactly one of them wins.
    failed = [c for c in contents.values() if '<error type="ConcurrentEval">' in c]
    assert len(failed) == 1
    assert sum("done" in c for c in contents.values()) == 1
    assert result["messages"][-1].content == "finished"


def _error_message(request: ToolCallRequest, content: str) -> ToolMessage:
    return ToolMessage(
        content=content, tool_call_id=request.tool_call["id"], status="error"
    )


class _TimeoutMiddleware(AgentMiddleware):
    def __init__(self, limit: float = 0.2) -> None:
        super().__init__()
        self.limit = limit

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        try:
            async with asyncio.timeout(self.limit):
                return await handler(request)
        except TimeoutError:
            return _error_message(request, "tool timed out")


class _AsyncErrorMiddleware(AgentMiddleware):
    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        try:
            return await handler(request)
        except RuntimeError:
            return _error_message(request, "tool failed")


class _RecordingMiddleware(AgentMiddleware):
    def __init__(self, label: str, calls: list[str]) -> None:
        super().__init__()
        self.label = label
        self.calls = calls

    @property
    def name(self) -> str:
        return self.label

    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        self.calls.append(f"{self.label}:in")
        result = await handler(request)
        self.calls.append(f"{self.label}:out")
        return result


class _CommandMiddleware(AgentMiddleware):
    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        await handler(request)
        return Command(update={"claims": {"middleware": "x"}})


class _InterruptMiddleware(AgentMiddleware):
    async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
        interrupt("approve?")
        return await handler(request)


async def test_ptc_middleware_timeout_ends_stalled_tool_call() -> None:
    """A timeout middleware ends a stalled `tools.*` call with its own result."""
    cancelled: list[str] = []
    middleware = CodeInterpreterMiddleware(
        ptc=[_stalled_tool(cancelled)], ptc_middleware=[_TimeoutMiddleware(0.2)]
    )
    code = "await tools.stalled({value: 'x'})"
    result = await _make_agent(code, middleware).ainvoke(_GO)

    _assert_result_contains(_eval_tool_message(result).content, "tool timed out")
    assert cancelled == ["x"]
    assert result["messages"][-1].content == "done"


async def test_ptc_timeout_bounds_the_whole_middleware_chain() -> None:
    """`ptc_timeout` still ends a call when a middleware's own limit is longer."""
    cancelled: list[str] = []
    middleware = CodeInterpreterMiddleware(
        ptc=[_stalled_tool(cancelled)],
        ptc_middleware=[_TimeoutMiddleware(30)],
        ptc_timeout=0.2,
    )
    code = "await tools.stalled({value: 'x'})"
    result = await _make_agent(code, middleware).ainvoke(_GO)

    assert '<error type="PTCCallTimeout">' in _eval_tool_message(result).content
    assert cancelled == ["x"]


@pytest.mark.parametrize(
    "error_middleware",
    [
        _AsyncErrorMiddleware(),
        ToolErrorMiddleware(lambda _exc, _request: "tool failed"),
    ],
    ids=["async-hook", "ToolErrorMiddleware"],
)
async def test_ptc_middleware_turns_tool_exception_into_result(
    error_middleware: AgentMiddleware,
) -> None:
    """An error middleware keeps a raising `tools.*` call from crashing the run."""
    middleware = CodeInterpreterMiddleware(
        ptc=[always_fails], ptc_middleware=[error_middleware]
    )
    result = await _make_agent(
        "await tools.alwaysFails({value: 'x'})", middleware
    ).ainvoke(_GO)

    content = _eval_tool_message(result).content
    _assert_result_contains(content, "tool failed")
    assert "boom" not in content
    assert result["messages"][-1].content == "done"


async def test_ptc_middleware_first_is_outermost() -> None:
    calls: list[str] = []
    middleware = CodeInterpreterMiddleware(
        ptc=[list_user_ids],
        ptc_middleware=[
            _RecordingMiddleware("outer", calls),
            _RecordingMiddleware("inner", calls),
        ],
    )
    result = await _make_agent(
        "(await tools.listUserIds({})).join('|')", middleware
    ).ainvoke(_GO)

    # A native JS Array reached the script, not the ToolMessage's JSON text.
    _assert_result_contains(_eval_tool_message(result).content, "user_1|user_2|user_3")
    assert calls == ["outer:in", "inner:in", "inner:out", "outer:out"]


async def test_ptc_middleware_passes_tool_commands_through() -> None:
    """A tool's own `Command` keeps today's state-update handling."""
    calls: list[str] = []
    code = _WRITE_C1 + "await tools.readClaim({claim_id: 'c1'})"
    agent = _claim_agent(code, ptc_middleware=(_RecordingMiddleware("seen", calls),))
    result = await agent.ainvoke(_GO)

    _assert_result_contains(_eval_tool_message(result).content, "v1")
    assert result["claims"] == {"c1": "v1"}
    assert calls == ["seen:in", "seen:out"] * 2


async def test_ptc_middleware_passes_tool_interrupt_through() -> None:
    """A tool's own interrupt still pauses the run and resumes with the answer."""
    calls: list[str] = []
    agent = _claim_agent(
        "await tools.askHuman({})",
        ptc_middleware=(_RecordingMiddleware("seen", calls),),
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "t"}}

    await agent.ainvoke(_GO, config=config)
    result = await agent.ainvoke(Command(resume="yes"), config=config)

    _assert_result_contains(_eval_tool_message(result).content, "yes")
    assert calls[-1] == "seen:out"


@pytest.mark.parametrize(
    ("hook", "expected"),
    [
        (_CommandMiddleware(), "middleware returned Command for tools.readClaim"),
        (_InterruptMiddleware(), "middleware interrupted tools.readClaim"),
    ],
    ids=["command", "interrupt"],
)
async def test_ptc_middleware_command_or_interrupt_is_refused(
    hook: AgentMiddleware, expected: str
) -> None:
    agent = _claim_agent(
        "await tools.readClaim({claim_id: 'c1'})",
        ptc_middleware=(hook,),
        checkpointer=InMemorySaver(),
    )
    result = await agent.ainvoke(_GO, config={"configurable": {"thread_id": "t"}})

    content = _eval_tool_message(result).content
    assert '<error type="UnsupportedCommand">' in content, content
    assert expected in content
    assert "claims" not in result
