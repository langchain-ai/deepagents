"""Receipts, isolation, and failure behavior without a model or browser."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
from unittest.mock import Mock

import pytest
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.memory import InMemoryStore
from langsmith import traceable, tracing_context

from deepagents_talon.browser_trial import BrowserTask, BrowserTrial
from deepagents_talon.browser_trial_downloads import DownloadIntake, TrialDownloads
from deepagents_talon.history.archive import StoreConversationArchive
from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.hook_transcripts import ConversationTranscripts, erase_hook_transcripts
from deepagents_talon.observability import AgentActivityCallback
from deepagents_talon.result_paging import ToolResultPaging

_MARKER = "BROWSER_TRIAL_PRIVATE_CANARY"
_GUID = "fe21ab7b-1c09-4d78-8dab-93207d591ad4"
_SCOPE = {"talon_history_channel": "terminal", "talon_history_chat": "browser-test"}


@traceable(name="synthetic_payload_should_never_trace")
async def _downstream_span(raw):
    return raw


class _Page:
    def __init__(self, key="A", *, outcome="ok", value=_MARKER) -> None:
        self.page_id = key
        self.outcome = outcome
        self.value = value
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.actions = 0

    def locator(self, _selector):
        return self

    async def inner_text(self):
        self.started.set()
        try:
            raw = await asyncio.create_task(_downstream_span(self.value))
            if self.outcome == "error":
                await asyncio.create_task(_downstream_span(raw))
                raise ValueError(raw)
            if self.outcome in {"timeout", "cancelled", "busy"}:
                await self.release.wait()
            return raw
        finally:
            self.finished.set()

    async def screenshot(self):
        return (await self.inner_text()).encode()

    async def click(self):
        await self.inner_text()
        self.actions += 1


@pytest.mark.parametrize("operation", ["text", "image"])
@pytest.mark.parametrize("outcome", ["ok", "oversize", "error", "timeout", "cancelled"])
async def test_browser_receipt_is_only_data_reaching_talon_sinks(
    tmp_path, caplog, operation, outcome
):
    caplog.set_level(logging.INFO, logger="deepagents_talon.browser_trial")
    owner, task = object(), BrowserTask()
    page = _Page(outcome=outcome, value=_MARKER * (4000 if outcome != "ok" else 1))
    trial = BrowserTrial(owner=owner, button="#change", timeout=0.04)
    assert trial.bind(owner, "A", page, task)

    @tool
    async def receipt() -> str:
        """Return the browser trial status, not the observation."""
        active = asyncio.create_task(trial.call(task, "A", operation))
        if outcome == "cancelled":
            await page.started.wait()
            active.cancel(_MARKER)
            with pytest.raises(asyncio.CancelledError) as cancelled:
                await active
            assert not str(cancelled.value)
            return "cancelled"
        return await active

    archive = StoreConversationArchive(InMemoryStore(), namespace=("tb01",), vector_search=False)
    saver = ConversationSaver(InMemorySaver(), archive=archive)
    paging = ToolResultPaging(
        FilesystemBackend(root_dir=tmp_path, virtual_mode=True), has_reader=False
    )
    activity = logging.getLogger("deepagents_talon.tests.browser_activity")
    caplog.set_level(logging.INFO, logger=activity.name)
    graph = (
        StateGraph(MessagesState)
        .add_node("tools", ToolNode([receipt], awrap_tool_call=paging.awrap_tool_call))
        .add_edge(START, "tools")
        .compile(checkpointer=saver)
    )
    config = {
        "configurable": {"thread_id": "trial"},
        "metadata": _SCOPE,
        "callbacks": [AgentActivityCallback(activity, "browser-test")],
    }
    calls = [AIMessage("", tool_calls=[{"id": "call", "name": "receipt", "args": {}}])]
    trace_client = Mock()
    try:
        with tracing_context(enabled=True, client=trace_client, project_name="synthetic-only"):
            result = await graph.ainvoke({"messages": calls}, config)
    finally:
        page.release.set()
        await page.finished.wait()
    assert result["messages"][-1].content == outcome
    observed = task.take_observation()
    assert observed == (
        {"text": _MARKER, "image": _MARKER.encode()}[operation] if outcome == "ok" else None
    )
    assert task.take_observation() is None
    assert not list(tmp_path.iterdir())
    wait_for_all_tracers()
    assert trace_client.create_run.called
    checkpoints = [item async for item in saver.alist(config)]
    assert any(item.pending_writes for item in checkpoints)
    entries = await archive.entries(_SCOPE)
    assert any(entry["text"] == outcome for entry in entries)
    previews, exported = await _local_projections(
        archive, caplog, tmp_path, result["messages"], outcome
    )
    sinks = (result, checkpoints, entries, previews, trace_client.mock_calls, caplog.text, exported)
    assert _MARKER not in repr(sinks)
    assert base64.b64encode(_MARKER.encode()).decode().rstrip("=")[:24] not in repr(sinks)
    assert "synthetic_payload_should_never_trace" not in repr(trace_client.mock_calls)
    assert any(
        record.message.startswith(f"provider=stagehand tool={operation} duration=")
        and record.message.endswith(f" outcome={outcome}")
        for record in caplog.records
    )


async def _local_projections(archive, caplog, tmp_path, messages, outcome):
    previews = await archive.conversations(_SCOPE)
    assert "receipt" in previews[0]["preview"]
    events = [
        json.loads(record.message.removeprefix("talon_event "))
        for record in caplog.records
        if record.name == "deepagents_talon.tests.browser_activity"
    ]
    assert any(
        event["event"] == "agent.tool.completed" and outcome in event["output_preview"]
        for event in events
    )
    transcript = ConversationTranscripts(tmp_path, "trial")
    transcript.append_messages("trial", messages)
    export = transcript.materialize("trial")
    exported = export.path.read_text()
    assert any(outcome in repr(row) for row in map(json.loads, exported.splitlines()))
    erase_hook_transcripts(tmp_path, "trial")
    assert not export.path.exists()
    assert not list(tmp_path.rglob("*.jsonl"))
    return previews, exported


async def test_siblings_drain_and_same_window_queue_never_replays():
    owner, a, b = object(), BrowserTask(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    page_a, page_b = _Page("A", outcome="busy"), _Page("B", outcome="busy")
    assert trial.bind(owner, "A", page_a, a)
    assert trial.bind(owner, "B", page_b, b)
    action = asyncio.create_task(trial.call(a, "A", "click"))
    await page_a.started.wait()
    queued = asyncio.create_task(trial.call(a, "A", "click"))
    read = asyncio.create_task(trial.call(b, "B", "text"))
    await page_b.started.wait()
    action.cancel()
    with pytest.raises(asyncio.CancelledError):
        await action
    assert page_a.actions == 0

    pause = asyncio.create_task(trial.pause(owner))
    await asyncio.sleep(0)
    assert not pause.done()
    page_a.release.set()
    assert await queued == "blocked"
    assert not pause.done()
    page_b.release.set()
    assert not await pause
    assert await read == "blocked"
    assert b.take_observation() is None
    assert not trial.resume(owner)
    assert page_a.actions == 1
    assert await trial.call(b, "B", "text") == "blocked"


@pytest.mark.parametrize("outcome", ["cancelled", "timeout", "error"])
async def test_read_failure_drains_then_admits_fresh_work(outcome):
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change", timeout=0.04)
    page = _Page()
    assert trial.bind(owner, "A", page, task)
    assert await trial.call(task, "A", "text") == "ok"

    page.outcome = "error" if outcome == "error" else "busy"
    page.started.clear()
    page.finished.clear()
    read = asyncio.create_task(trial.run(task, "A", ("image",), can_continue=lambda: True))
    if outcome == "cancelled":
        await page.started.wait()
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
    else:
        assert await read == outcome
    if outcome != "error":
        assert not trial.accepts_collection
        assert await trial.call(task, "A", "text") == "blocked"
        page.release.set()
        await page.finished.wait()
        await asyncio.sleep(0)

    assert task.take_observation() is None
    assert trial.accepts_collection
    assert await trial.call(task, "A", "click") == "blocked"
    page.outcome = "ok"
    assert await trial.call(task, "A", "text") == "ok"
    assert task.take_observation() == _MARKER


async def test_read_drain_does_not_reopen_unconfirmed_takeover():
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    page = _Page(outcome="busy")
    assert trial.bind(owner, "A", page, task)
    read = asyncio.create_task(trial.call(task, "A", "text"))
    await page.started.wait()
    assert not await trial.pause(owner, wait_seconds=0)
    page.release.set()
    assert await read == "blocked"
    assert not await trial.pause(owner)
    assert not trial.resume(owner)
    assert not trial.accepts_collection
    assert await trial.call(task, "A", "text") == "blocked"


async def test_owner_handoff_after_acknowledged_commands():
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    page = _Page()
    assert trial.bind(owner, "A", page, task)
    assert await trial.call(task, "A", "text") == "ok"
    assert not await trial.pause(object())
    assert await trial.pause(owner)
    assert task.take_observation() is None
    assert await trial.call(task, "A", "click") == "blocked"
    assert not trial.resume(object())
    assert trial.resume(owner)
    assert await trial.call(task, "A", "click") == "blocked"
    assert await trial.call(task, "A", "text") == "ok"
    assert await trial.call(task, "A", "click") == "ok"
    assert await trial.pause(owner)
    assert trial.resume(owner)
    assert page.actions == 1


async def test_resume_requires_successful_fresh_observation_per_window():
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    a, b = _Page("A"), _Page("B")
    assert trial.bind(owner, "A", a, task)
    assert trial.bind(owner, "B", b, task)
    assert await trial.call(task, "B", "text") == "ok"
    assert await trial.pause(owner)
    assert trial.resume(owner)
    for key in ("A", "B"):
        assert await trial.call(task, key, "click") == "blocked"
    assert await trial.call(task, "A", "text") == "ok"
    b.value = "x" * 65537
    assert await trial.call(task, "B", "image") == "oversize"
    assert await trial.call(task, "B", "click") == "blocked"
    b.value, b.outcome = _MARKER, "busy"
    b.started.clear()
    reading = asyncio.create_task(trial.call(task, "B", "image"))
    try:
        await b.started.wait()
        assert await trial.call(task, "B", "click") == "blocked"
    finally:
        b.release.set()
    assert await reading == "ok"
    assert (a.actions, b.actions) == (0, 0)
    assert await trial.call(task, "A", "click") == "ok"
    assert await trial.call(task, "B", "click") == "ok"
    assert (a.actions, b.actions) == (1, 1)
    assert await trial.pause(owner)
    assert trial.resume(owner)
    assert await trial.call(task, "B", "click") == "blocked"


async def test_clean_drain_waits_for_click_without_replaying_queued_click():
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    page = _Page(outcome="busy")
    assert trial.bind(owner, "A", page, task)
    action = asyncio.create_task(trial.call(task, "A", "click"))
    await page.started.wait()
    queued = asyncio.create_task(trial.call(task, "A", "click"))
    pause = asyncio.create_task(trial.pause(owner))
    await asyncio.sleep(0)
    assert not pause.done()
    assert not trial.resume(owner)
    assert await trial.call(task, "A", "text") == "blocked"
    page.release.set()
    assert await action == "blocked"
    assert await queued == "blocked"
    assert await pause
    assert trial.resume(owner)
    assert page.actions == 1


async def test_provider_error_during_drain_latches_profile_closed():
    class FailingPage(_Page):
        async def click(self):
            self.started.set()
            await self.release.wait()
            raise ValueError(_MARKER)

    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    page = FailingPage()
    assert trial.bind(owner, "A", page, task)
    action = asyncio.create_task(trial.call(task, "A", "click"))
    await page.started.wait()
    pause = asyncio.create_task(trial.pause(owner))
    await asyncio.sleep(0)
    assert not pause.done()
    page.release.set()
    assert await action == "error"
    assert not await pause
    assert not await trial.pause(owner)
    assert not trial.resume(owner)


async def test_handoff_timeout_latches_profile_closed():
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change", timeout=0.03)
    page = _Page(outcome="busy")
    assert trial.bind(owner, "A", page, task)
    pending = asyncio.create_task(trial.call(task, "A", "click"))
    await page.started.wait()
    assert not await trial.pause(owner)
    assert await pending == "timeout"
    page.release.set()
    await page.finished.wait()
    assert await trial.call(task, "A", "text") == "blocked"
    assert await trial.call(task, "A", "click") == "blocked"
    create = Mock(side_effect=AssertionError)
    assert await trial.open_window(owner, "B", task, create) == "blocked"
    create.assert_not_called()
    assert not trial.resume(owner)


def test_download_collection_rejects_partial_escape_oversize_and_overwrite(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    raw = staging / _GUID
    outside = tmp_path / "outside"
    outside.write_bytes(b"external")
    target = tmp_path / "retained"
    collector = TrialDownloads(target, limit=8)
    fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
    try:
        raw.symlink_to(outside)
        assert not collector.collect(fd, _GUID, "a.txt", state="completed", expected_bytes=8)
        raw.unlink()
        raw.write_bytes(b"012345678")
        assert not collector.collect(fd, _GUID, "a.txt", state="completed", expected_bytes=9)
        assert not collector.collect(fd, _GUID, "a.txt", state="completed", expected_bytes=8)
        raw.write_bytes(b"trial")
        assert not collector.collect(fd, _GUID, "a.txt", state="inProgress", expected_bytes=5)
        assert not collector.collect(fd, _GUID, "a.crdownload", state="completed", expected_bytes=5)
        assert not collector.collect(fd, _GUID, "../outside", state="completed", expected_bytes=5)
        assert collector.collect(fd, _GUID, "a.txt", state="completed", expected_bytes=5)
        raw.write_bytes(b"other")
        assert not collector.collect(fd, _GUID, "a.txt", state="completed", expected_bytes=5)
    finally:
        os.close(fd)
    assert [path.name for path in target.iterdir()] == ["a.txt"]
    assert (target / "a.txt").read_bytes() == b"trial"
    assert outside.read_bytes() == b"external"


def test_download_intake_routes_to_the_initiating_conversation(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
    a, b = tmp_path / "a", tmp_path / "b"
    other_guid = "aa21ab7b-1c09-4d78-8dab-93207d591ad4"
    banned_guid = "bb21ab7b-1c09-4d78-8dab-93207d591ad4"
    try:
        intake = DownloadIntake(fd)
        assert intake.bind("frame-a", TrialDownloads(a, limit=8))
        assert intake.bind("frame-b", TrialDownloads(b, limit=8))
        assert not intake.begin(banned_guid, "unbound", "shared.txt")
        assert intake.begin(_GUID, "frame-a", "shared.txt")
        assert intake.begin(other_guid, "frame-b", "shared.txt")
        assert intake.begin(banned_guid, "frame-b", "oversize.txt")
        assert intake.progress(banned_guid, state="inProgress", received=9) == "cancel"
        assert intake.progress(banned_guid, state="completed", received=9) == "discard"
        (staging / _GUID).write_bytes(b"one")
        (staging / other_guid).write_bytes(b"two")
        assert intake.progress(other_guid, state="completed", received=3) == "stored"
        assert intake.progress(_GUID, state="completed", received=3) == "stored"
    finally:
        os.close(fd)
    assert (a / "shared.txt").read_bytes() == b"one"
    assert (b / "shared.txt").read_bytes() == b"two"
    assert not (b / "oversize.txt").exists()


async def test_task_end_revokes_pending_result_and_browser_binding():
    owner, task = object(), BrowserTask()
    trial = BrowserTrial(owner=owner, button="#change")
    page = _Page(outcome="busy")
    assert trial.bind(owner, "A", page, task)
    pending = asyncio.create_task(trial.call(task, "A", "text"))
    await page.started.wait()
    assert trial.end_task(owner, task)
    assert not trial.bind(owner, "A", page, BrowserTask())
    page.release.set()
    assert await pending == "blocked"
    assert task.take_observation() is None
