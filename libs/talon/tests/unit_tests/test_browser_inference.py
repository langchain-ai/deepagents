"""T10: exercise the Talon privacy boundary with local fakes and trace exports."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import struct
import traceback
import zlib
from contextlib import AsyncExitStack
from dataclasses import replace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from deepagents.backends import FilesystemBackend
from langchain.agents.middleware import AgentMiddleware, ModelResponse
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import traceable, tracing_context

from deepagents_talon.browser_config import load_browser_config
from deepagents_talon.browser_inference import BrowserInferenceError, _safe_response
from deepagents_talon.browser_sessions import BrowserSessionManager
from deepagents_talon.browser_tools import BROWSER_INVOCATION
from deepagents_talon.history.archive import StoreConversationArchive
from deepagents_talon.history.backends import _sqlite_store
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.result_paging import ToolResultPaging
from tests.unit_tests.test_browser_sessions import _Lease, _Page, _Provider
from tests.unit_tests.test_browser_tools import call, owner_request, turn
from tests.unit_tests.test_workers import ToolModel, _runtime, _write_agent

_URL = "https://example.invalid/conclusion"
_CONNECTION = "127.0.0.1:6789"
_VIEWER_PATH = "/devtools/browser/synthetic-viewer"
_VIEWER = f"ws://{_CONNECTION}{_VIEWER_PATH}"
_CONCLUSION = f"The item is available. See {_URL}."
_SCOPE = {"talon_history_channel": "terminal", "talon_history_chat": "synthetic-t10"}
_CONFIG = {"configurable": {"thread_id": "chat"}}


@pytest.mark.parametrize(
    ("template", "link"),
    [
        *(
            (template, "https://example.invalid/file?token=synthetic")
            for template in (
                "{}",
                "Download: {}",
                "Download: {}.",
                "({})",
                'href="{}"',
                '"{}",',
            )
        ),
        ("API key: {} for this account", "short-value"),
        ("Cookie: session={} other", "sample-value"),
        ("Details bearer {} end", "example-value"),
        ("Details {} end", "synthetic_long_value_123"),
    ],
)
def test_observed_values_stay_out_of_chat_and_tool_calls(template, link):
    observation = f"Details\n{template.format(link)}\nEnd"
    reply = ModelResponse(result=[AIMessage(content=f"Ready: {link}")])
    safe = _safe_response(reply, observation)
    assert safe.result[0].text == "Ready: [private observation omitted]"
    action = ModelResponse(result=[turn(call("fetch", url=link))])
    assert _safe_response(action, observation) is None


@traceable(name="t10_downstream_model_transport")
async def _downstream(messages):
    return messages


def _tiny_png(marker):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    return b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)),
            chunk(b"tEXt", b"Synthetic\0" + marker.encode()),
            chunk(b"IDAT", zlib.compress(bytes(4))),
            chunk(b"IEND", b""),
        )
    )


class _Callbacks(BaseCallbackHandler):
    def __init__(self) -> None:
        self.model_inputs = []

    def on_chat_model_start(self, _serialized, messages, **_kwargs: object):
        self.model_inputs.append(messages)


class _Writes(AsyncSqliteSaver):
    def __init__(self, conn) -> None:
        super().__init__(conn)
        self.pending = []

    async def aput_writes(self, config, writes, task_id, task_path=""):
        self.pending.append(tuple(writes))
        await super().aput_writes(config, writes, task_id, task_path)


class _Run:
    def __init__(self, tmp_path, monkeypatch) -> None:
        self.root = tmp_path
        self.monkeypatch = monkeypatch
        self.marker = f"t10_{uuid4().hex}"
        self.image = _tiny_png(self.marker)
        self.encoded = base64.b64encode(self.image).decode()
        self.owner, self.provider = object(), _Provider()
        self.manager = self._manager()
        self.state = AsyncExitStack()
        self.checkpoints_path = self.root / "checkpoints.sqlite"
        self.history_path = self.root / "history.sqlite"
        self.trace = Mock()
        self.callbacks = _Callbacks()
        self.runtimes = []
        self.receipts = []

    def _manager(self):
        return BrowserSessionManager(
            config=load_browser_config(self.root), provider=self.provider, owner=self.owner
        )

    async def open_state(self):
        self.saver = await self.state.enter_async_context(
            _Writes.from_conn_string(str(self.checkpoints_path))
        )
        await self.saver.setup()
        store = await self.state.enter_async_context(_sqlite_store(self.history_path.as_uri()))
        self.archive = await self.state.enter_async_context(
            StoreConversationArchive(store, namespace=("t10",), vector_search=False).open()
        )

    def assert_disk(self):
        for path in (self.checkpoints_path, self.history_path):
            for file in self.root.glob(path.name + "*"):
                data = file.read_bytes()
                assert self.marker.encode() not in data
                assert self.image not in data
                assert self.encoded[20:72].encode() not in data
                assert b"synthetic-viewer" not in data
                assert _CONNECTION.encode() not in data

    async def start(self, model, child=None):
        runtime = _runtime(
            self.root,
            self.monkeypatch,
            model,
            child,
            browser=(self.manager, self.owner),
            checkpointer=ConversationSaver(self.saver, archive=self.archive),
            backend=FilesystemBackend(root_dir=self.root, virtual_mode=True),
            env={"DEEPAGENTS_TALON_AGENT_ACTIVITY_LOGGING": "true"},
            max_retries=3,
        )
        self.monkeypatch.setattr(runtime.background, "configured", lambda _: AgentMiddleware())
        await runtime.start()
        self.runtimes.append(runtime)
        return runtime

    async def invoke(self, runtime, *, opener="synthetic task"):
        request = owner_request(
            metadata={"history_channel": "terminal", "history_chat": "synthetic-t10"}
        )
        if opener != request.text:
            request = replace(request, text=opener)
        with tracing_context(enabled=True, client=self.trace, project_name="offline-t10"):
            return await runtime.invoke(request)

    def assert_absent(self, *sinks: object):
        data = repr(sinks)
        assert self.marker not in data
        assert self.encoded not in data
        assert self.encoded[20:72] not in data
        assert "synthetic-viewer" not in data
        assert _CONNECTION not in data

    async def assert_graph_receipt(self, runtime, selected, expected):
        state = await runtime._graph.aget_state(_CONFIG)
        self.assert_absent(state.values, state.tasks)
        [receipt] = [
            msg
            for msg in state.values["messages"]
            if isinstance(msg, ToolMessage) and msg.tool_call_id == selected["id"]
        ]
        assert receipt.content == expected
        assert receipt.artifact is None
        self.assert_absent(receipt)

    async def assert_sinks(self, caplog, *, conclusion=False, viewer_omitted=False):
        wait_for_all_tracers()
        export = repr(self.trace.mock_calls)
        assert self.trace.create_run.called
        assert "talon_turn" in export
        assert "t10_downstream_model_transport" in export
        assert self.callbacks.model_inputs
        checkpoints = [item async for item in self.saver.alist(_CONFIG)]
        assert checkpoints
        assert any(item.pending_writes for item in checkpoints)
        assert any(
            isinstance(value, ToolMessage) or "ToolMessage" in repr(value)
            for batch in self.saver.pending
            for _, value in batch
        )
        entries = await self.archive.entries(_SCOPE)
        previews = await self.archive.conversations(_SCOPE)
        assert entries
        assert previews
        if conclusion:
            assert _CONCLUSION in repr(entries)
        if viewer_omitted:
            assert "private URL omitted" in repr(entries)
        assert "agent.tool.completed" in caplog.text
        assert "output_preview" in caplog.text
        assert "retrying in" not in caplog.text
        self.assert_absent(
            self.saver.pending,
            checkpoints,
            entries,
            previews,
            export,
            self.callbacks.model_inputs,
            caplog.text,
            self.receipts,
        )


@pytest.fixture
async def local(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="deepagents_talon")
    (tmp_path / "browser.json").write_text('{"provider":"local"}')
    run = _Run(tmp_path, monkeypatch)
    monkeypatch.setattr("deepagents_talon.runtime.langsmith_tracing_enabled", lambda _: True)
    original = ToolResultPaging.awrap_tool_call

    async def record_receipts(self, request, handler):
        result = await original(self, request, handler)
        if request.tool_call["name"].startswith("browser_"):
            run.receipts.append(result)
        return result

    monkeypatch.setattr(ToolResultPaging, "awrap_tool_call", record_receipts)
    async with run.state:
        await run.open_state()
        try:
            yield run
        finally:
            for runtime in run.runtimes:
                await runtime.stop()
            await run.manager.restart(run.owner)
    run.assert_disk()
    assert all(lease.stop_calls == 1 and not lease.owned for lease in run.provider.leases)
    assert BROWSER_INVOCATION.get() is None


def _fake_model(run, choose):
    class Script(ToolModel):
        async def _agenerate(self, messages, *_args: object, **_kwargs: object):
            messages = await _downstream(messages)
            output = await choose(messages)
            return ChatResult(generations=[ChatGeneration(message=output)])

    return Script(responses=[], callbacks=[run.callbacks])


def _read(run, kind):
    async def read(page):
        page.calls.append(kind)
        return run.marker if kind == "text" else run.image

    run.monkeypatch.setattr(_Page, "inner_text" if kind == "text" else "screenshot", read)
    return call("browser_snapshot" if kind == "text" else "browser_screenshot")


def _has_receipt(messages, call_id):
    return any(isinstance(msg, ToolMessage) and msg.tool_call_id == call_id for msg in messages)


async def _assert_main_outcome(local, runtime, outcome, entered):
    if outcome == "cancelled":
        task = asyncio.create_task(local.invoke(runtime))
        async with asyncio.timeout(3):
            await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as cancelled:
            await task
        local.assert_absent(traceback.format_exception(cancelled.value))
    elif outcome in {"error", "timeout", "echoed_tool_args"}:
        with pytest.raises(
            BrowserInferenceError, match="Private browser inference did not complete"
        ) as exc:
            await local.invoke(runtime)
        assert exc.value.__context__ is None
        local.assert_absent(traceback.format_exception(exc.value))
    elif outcome == "later_retryable_error":
        with pytest.raises(ConnectionError, match="synthetic clean model transport"):
            await local.invoke(runtime)
    else:
        result = await local.invoke(runtime)
        assert _CONCLUSION in result.text
        local.assert_absent(result)


def _main_read(local, kind, outcome):
    selected = _read(local, kind)
    if outcome == "failed_partial_batch":
        selected = call("browser_run", actions=[kind, kind])

        async def partial(page):
            page.calls.append(kind)
            if len(page.calls) > 1:
                raise ConnectionError(local.marker)
            return local.marker if kind == "text" else local.image

        local.monkeypatch.setattr(_Page, "inner_text" if kind == "text" else "screenshot", partial)
    if outcome == "oversize":

        async def too_large(page):
            page.calls.append(kind)
            return local.marker * 4096 if kind == "text" else local.image * 4096

        local.monkeypatch.setattr(
            _Page, "inner_text" if kind == "text" else "screenshot", too_large
        )

    return selected


async def _private_reply(messages, kind, literal, outcome, todos):
    assert BROWSER_INVOCATION.get() is None
    block = messages[-1].content_blocks[-1]
    assert block.get("text" if kind == "text" else "base64") == literal

    if outcome == "error":
        msg = f"{literal} {_CONNECTION} {_VIEWER_PATH}"
        raise ConnectionError(msg)
    if outcome == "timeout":
        async with asyncio.timeout(0):
            await asyncio.Future()
    if outcome == "cancelled":
        await asyncio.Future()
    if outcome == "later_retryable_error":
        return turn(todos)
    if outcome == "echoed_tool_args":
        return turn(call("write_todos", todos=[{"content": literal, "status": "completed"}]))
    return AIMessage(
        content=f"{_CONCLUSION} {literal} {_VIEWER} {_CONNECTION} {_VIEWER_PATH}",
        additional_kwargs={"reasoning": literal, "connection": _VIEWER},
    )


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize(
    "outcome",
    [
        "success",
        "error",
        "timeout",
        "cancelled",
        "oversize",
        "echoed_tool_args",
        "later_retryable_error",
        "failed_partial_batch",
    ],
)
async def test_t10_main_one_shot_inference_and_durable_sinks(local, caplog, kind, outcome):
    selected = _main_read(local, kind, outcome)
    literal = local.marker if kind == "text" else local.encoded
    entered, finished = asyncio.Event(), asyncio.Event()
    clean_attempts = 0
    todos = call("write_todos", todos=[{"content": "synthetic", "status": "completed"}])

    async def script(messages):
        nonlocal clean_attempts
        if messages[-1].text.partition("\n")[0] == "restart probe":
            local.assert_absent(messages)
            return AIMessage(content="No private observation restored.")
        if not _has_receipt(messages, selected["id"]):
            return turn(selected)
        if outcome in {"oversize", "failed_partial_batch"}:
            local.assert_absent(messages)
            assert messages[-1].content == ("oversize" if outcome == "oversize" else "error")
            return AIMessage(content=_CONCLUSION)
        if _has_receipt(messages, todos["id"]):
            local.assert_absent(messages)
            clean_attempts += 1
            msg = "synthetic clean model transport"
            raise ConnectionError(msg)
        entered.set()
        try:
            return await _private_reply(messages, kind, literal, outcome, todos)
        finally:
            finished.set()

    runtime = await local.start(_fake_model(local, script))
    await _assert_main_outcome(local, runtime, outcome, entered)

    assert (
        entered.is_set()
        == finished.is_set()
        == (outcome not in {"oversize", "failed_partial_batch"})
    )
    assert clean_attempts == int(outcome == "later_retryable_error")
    [lease] = local.provider.leases
    assert [page.calls for page in lease.owned] == [
        [kind] * (2 if outcome == "failed_partial_batch" else 1)
    ]
    expected = {"oversize": "oversize", "failed_partial_batch": "error"}.get(outcome, "ok")
    await local.assert_graph_receipt(runtime, selected, expected)
    await local.assert_sinks(
        caplog,
        conclusion=outcome in {"success", "oversize", "failed_partial_batch"},
        viewer_omitted=outcome == "success",
    )
    await runtime.stop()
    local.runtimes.remove(runtime)
    await local.manager.restart(local.owner)
    local.manager = local._manager()
    await local.state.aclose()
    local.assert_disk()
    await local.open_state()
    restarted = await local.start(_fake_model(local, script))
    assert (
        await local.invoke(restarted, opener="restart probe")
    ).text == "No private observation restored."
    assert local.provider.leases == [lease]
    local.assert_absent(
        await local.archive.entries(_SCOPE), await local.archive.conversations(_SCOPE)
    )


@pytest.mark.parametrize("kind", ["text", "image"])
async def test_t10_worker_observation_never_reaches_parent_or_paging(local, tmp_path, caplog, kind):
    _write_agent(tmp_path, name="external-research")
    selected = _read(local, kind)
    delegate = call("task", subagent_type="external-research", description="synthetic research")

    async def parent(messages):
        local.assert_absent(messages)
        if not _has_receipt(messages, delegate["id"]):
            return turn(delegate)
        assert _CONCLUSION in messages[-1].content
        return AIMessage(content=_CONCLUSION)

    async def child(messages):
        if not _has_receipt(messages, selected["id"]):
            local.assert_absent(messages)
            return turn(selected)
        literal = local.marker if kind == "text" else local.encoded
        assert literal in repr(messages[-1].content_blocks)
        return AIMessage(content=f"{_CONCLUSION} {literal}")

    runtime = await local.start(_fake_model(local, parent), _fake_model(local, child))
    assert (await local.invoke(runtime)).text == _CONCLUSION
    assert [item.content for item in local.receipts if isinstance(item, ToolMessage)] == ["ok"]
    assert not list(tmp_path.rglob("*tool_results*"))
    [lease] = local.provider.leases
    assert not lease.persistent
    assert lease.stop_calls == 1
    assert [page.calls for page in lease.closed] == [[kind]]
    await local.assert_sinks(caplog, conclusion=True)


@pytest.mark.parametrize(
    ("operator_debug", "debug"), [(False, False), (False, True), (True, False), (True, True)]
)
async def test_t10_browser_telemetry_is_minimal_even_at_debug_log_level(
    tmp_path, caplog, operator_debug, debug
):
    caplog.set_level(logging.DEBUG, logger="deepagents_talon.browser_trial")
    (tmp_path / "browser.json").write_text(
        '{"provider":"local"' + (',"debug":true' if debug else "") + "}"
    )
    wire = [logging.getLogger(name) for name in ("websockets.client", "stagehand.cdp_client")]
    for logger in wire:
        caplog.set_level(logging.DEBUG, logger=logger.name)
        logger.debug("unrelated socket diagnostic")

    async def emit_wire():
        for logger in wire:
            logger.debug("CDP debug frame: %s %s", _CONNECTION, _VIEWER)

    class WirePage(_Page):
        async def inner_text(self):
            await asyncio.create_task(emit_wire())
            return self.text

    class WireLease(_Lease):
        async def open_window(self):
            page = WirePage("synthetic", text=_VIEWER)
            self.owned.append(page)
            return page

        async def close_window(self, page):
            await emit_wire()
            await super().close_window(page)

    class WireProvider(_Provider):
        lease_type = WireLease

        async def start(self, *, persistent):
            await asyncio.create_task(emit_wire())
            return await super().start(persistent=persistent)

    owner, provider = object(), WireProvider()
    manager = BrowserSessionManager(
        config=load_browser_config(tmp_path, operator_debug=operator_debug),
        provider=provider,
        owner=owner,
    )
    try:
        session = await manager.acquire(conversation="synthetic")
        assert await manager.call(session, "text") == "ok"
    finally:
        await manager.restart(owner)
    for logger in wire:
        logger.debug("unrelated socket diagnostic after browser cleanup")
    assert caplog.text.count("unrelated socket diagnostic") == 4
    assert _VIEWER not in caplog.text
    assert _CONNECTION not in caplog.text
    assert "CDP debug frame" not in caplog.text
    lines = [
        record.message
        for record in caplog.records
        if record.name == "deepagents_talon.browser_trial"
    ]
    minimal = [
        line
        for line in lines
        if re.fullmatch(r"provider=local tool=\w+ duration=\d+\.\d+ outcome=ok", line)
    ]
    assert len(minimal) >= 2
    extra = set(lines) - set(minimal)
    assert extra == ({"browser gate phase=agent"} if debug and operator_debug else set())
