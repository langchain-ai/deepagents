"""Tool rows folded into a collapsed group: layout cost and what a reveal shows.

A folded row is `display: none`. Updating it must not relayout the screen, and
it must still look right once something reveals it. The reveal tests run each
scenario twice, once with those savings switched off, and compare what the user
would see.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
from textual.geometry import Region
from textual.widget import Widget

from deepagents_code import _textual_patches
from deepagents_code.app import DeepAgentsApp, _ThreadHistoryPayload
from deepagents_code.tui.widgets import messages as messages_module
from deepagents_code.tui.widgets.message_store import (
    MessageData,
    MessageType,
    ToolStatus,
)
from deepagents_code.tui.widgets.messages import (
    AssistantMessage,
    DiffMessage,
    LazyToolGroupSummary,
    ToolCallMessage,
    ToolGroupSummary,
    UserMessage,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from textual.content import Content
    from textual.pilot import Pilot
    from textual.widgets import Static

    Scenario = Callable[[DeepAgentsApp, Pilot[None]], Awaitable[None]]

_OUTPUT = "\n".join(f"line {n} of some tool output" for n in range(30))
_LONG_LINE = "a long line of shell output that has to wrap in a narrow terminal " * 3
_DIFF = "--- a/new.py\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+import os\n+print(os.getcwd())\n"
_ROW_TYPES = (ToolCallMessage, DiffMessage, ToolGroupSummary, LazyToolGroupSummary)


@asynccontextmanager
async def _running_app(
    size: tuple[int, int] = (100, 40),
) -> AsyncIterator[tuple[DeepAgentsApp, Pilot[None]]]:
    """Run the real app with a live turn ready to receive tool rows."""
    app = DeepAgentsApp(agent=MagicMock())
    # A footer shows the wall-clock minute, which two runs need not share.
    app._message_timestamps_visible = False
    async with app.run_test(size=size) as pilot:
        await pilot.pause()
        # A tool row shortens paths with a `deepagents` import on the UI
        # thread, which can deadlock against the same import in the prewarm
        # worker.
        await app._await_prewarm_imports()
        await app._mount_message(UserMessage("go"))
        yield app, pilot


async def _settle(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    """Wait until every group's 10 Hz timer has seen its finished tools."""
    for _ in range(40):
        await pilot.pause()
        if all(group._timer is None for group in app.query(ToolGroupSummary)):
            break
        await pilot.pause(0.05)
    await pilot.pause()
    await pilot.pause()


async def _start(
    app: DeepAgentsApp, name: str = "read_file", **args: Any
) -> ToolCallMessage:
    """Mount a tool row the way the stream adapter does and start it."""
    tool = ToolCallMessage(name, args or {"file_path": "/repo/a.py"})
    await app._mount_message(tool)
    tool.set_running()
    app._sync_tool_message_state(tool)
    return tool


def _finish(app: DeepAgentsApp, tool: ToolCallMessage, output: str = _OUTPUT) -> None:
    """Deliver a successful result the way the stream adapter does."""
    tool.set_success(output)
    app._sync_tool_message_state(tool)


def _lines(widget: Widget) -> tuple[str, ...]:
    """The text a widget paints, row by row."""
    width, height = widget.size
    strips = widget.render_lines(Region(0, 0, width, height))
    return tuple(strip.text.rstrip() for strip in strips)


def _shown(widget: Widget) -> tuple[object, ...]:
    """Where a displayed widget sits and what it paints, with its children."""
    if not widget.display:
        return (type(widget).__name__, "hidden")
    children = tuple(_shown(child) for child in widget.children)
    return (
        type(widget).__name__,
        tuple(sorted(widget.classes)),
        widget.virtual_region,
        () if children else _lines(widget),
        children,
    )


def _snapshot(app: DeepAgentsApp) -> list[tuple[object, ...]]:
    """Every tool row, diff, and summary in the transcript, top to bottom."""
    rows = [_shown(row) for row in app.query("#messages > *").results(Widget)]
    store = app._message_store
    return [*rows, ("store", store.range_height(0, store.total_count))]


async def _play(scenario: Scenario, size: tuple[int, int]) -> list[tuple[object, ...]]:
    """Run a scenario to rest and describe the transcript."""
    async with _running_app(size) as (app, pilot):
        await scenario(app, pilot)
        await _settle(app, pilot)
        return _snapshot(app)


async def _play_both_ways(
    scenario: Scenario,
    monkeypatch: pytest.MonkeyPatch,
    size: tuple[int, int] = (100, 40),
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    """Run a scenario with the layout savings on, then with them off.

    Returns:
        The transcript with the savings, then the reference transcript.
    """
    # A timed tool shows how long it ran, which two runs need not share.
    monkeypatch.setattr("deepagents_code.tui.widgets.messages.time", lambda: 100.0)
    saved = await _play(scenario, size)

    def always_layout(widget: Static, content: Content) -> None:
        widget.update(content)

    with monkeypatch.context() as stock:
        stock.setattr(
            Widget, "_check_refresh", _textual_patches._original_check_refresh
        )
        stock.setattr(messages_module, "update_full_width", always_layout)
        reference = await _play(scenario, size)
    return saved, reference


async def _expand_live_group(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    first = await _start(app, file_path="/repo/a.py")
    await pilot.pause()
    _finish(app, first)
    await _settle(app, pilot)
    group = app._active_tool_group
    assert group is not None
    assert first.display is False
    group.toggle()
    await pilot.pause()
    # Joins while expanded, finishes after the group is collapsed again.
    second = await _start(app, "execute", command="ls -la")
    await pilot.pause()
    group.toggle()
    await pilot.pause()
    _finish(app, second, "total 0\n" + _LONG_LINE)
    await _settle(app, pilot)
    assert second.display is False
    group.toggle()
    await pilot.pause()
    assert first.display is True
    assert second.display is True


async def _error_unfolds_row(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    ok = await _start(app, file_path="/repo/a.py")
    failed = await _start(app, "execute", command="make test")
    await pilot.pause()
    assert failed.display is False
    _finish(app, ok)
    failed.set_error("exit code 2\n" + _LONG_LINE)
    app._sync_tool_message_state(failed)
    await _settle(app, pilot)
    assert failed.display is True
    assert ok.display is False


async def _resize_while_folded(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    tool = await _start(app, "execute", command="ls -la")
    await pilot.pause()
    _finish(app, tool, _LONG_LINE)
    await _settle(app, pilot)
    assert tool.display is False
    await pilot.resize_terminal(60, 40)
    await pilot.pause()
    group = app._active_tool_group
    assert group is not None
    group.toggle()
    await pilot.pause()
    assert tool.display is True
    assert tool.size.width < 60


async def _approval_reveals_pending_row(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    done = await _start(app, file_path="/repo/a.py")
    _finish(app, done)
    pending = ToolCallMessage("execute", {"command": "rm -rf build"})
    await app._mount_message(pending)
    await pilot.pause()
    assert pending.display is False
    # The approval prompt takes the row out of its group, then hides it while
    # the prompt mirrors the command.
    app._reveal_pending_tool_calls()
    pending.set_awaiting_approval()
    await pilot.pause()
    pending.set_rejected(reason="not that directory")
    pending.clear_awaiting_approval()
    app._sync_tool_message_state(pending)
    await pilot.pause()
    assert pending.display is True


async def _diff_folds_with_its_tool(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    tool = await _start(app, "write_file", file_path="/repo/new.py", content="x")
    await pilot.pause()
    _finish(app, tool, "Wrote /repo/new.py")
    diff = DiffMessage(_DIFF, "/repo/new.py", tool_name="write_file")
    await app._mount_message(diff)
    await _settle(app, pilot)
    assert tool.display is False
    assert diff.display is False
    group = app._active_tool_group
    assert group is not None
    group.toggle()
    await pilot.pause()
    assert tool.display is True
    assert diff.display is True


async def _wrapping_summary(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    calls: list[tuple[str, dict[str, Any]]] = [
        ("read_file", {"file_path": "/repo/a.py"}),
        ("execute", {"command": "ls"}),
        ("grep", {"pattern": "needle"}),
        ("glob", {"pattern": "*.py"}),
        ("ls", {"path": "/repo"}),
    ]
    for name, args in calls:
        tool = await _start(app, name, **args)
        await pilot.pause()
        _finish(app, tool, "ok")
        await _settle(app, pilot)
    summary = app.query_one(ToolGroupSummary)
    assert summary.size.height > 1


async def _compacted_group_expands(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    for index in range(3):
        tool = await _start(app, file_path=f"/repo/{index}.py")
        _finish(app, tool)
    await _settle(app, pilot)
    # A finished group compacts into a lazy row once a later turn mounts.
    await app._mount_message(AssistantMessage("done"))
    await app._mount_message(UserMessage("next"))
    await app._mount_message(AssistantMessage("ok"))
    await _settle(app, pilot)
    lazy = app.query_one(LazyToolGroupSummary)
    await lazy._set_expanded(True)
    assert len(lazy.query(ToolCallMessage)) == 3


async def _thread_switch_restores_rows(app: DeepAgentsApp, pilot: Pilot[None]) -> None:
    tool = await _start(app, file_path="/repo/a.py")
    _finish(app, tool)
    await _settle(app, pilot)
    restored = [
        MessageData(
            type=MessageType.TOOL,
            content="",
            id=f"restored-{index}",
            tool_name="execute",
            tool_args={"command": f"make step-{index}"},
            tool_status=ToolStatus.SUCCESS,
            tool_output=_LONG_LINE,
        )
        for index in range(3)
    ]
    payload = _ThreadHistoryPayload(
        [
            MessageData(type=MessageType.USER, content="earlier", id="restored-user"),
            MessageData(
                type=MessageType.TOOL_GROUP,
                content="",
                id="restored-group",
                tool_group_messages=restored,
            ),
        ],
        0,
        "",
    )
    await app._load_thread_history(thread_id="other", preloaded_payload=payload)
    await _settle(app, pilot)
    lazy = app.query_one(LazyToolGroupSummary)
    await lazy._set_expanded(True)
    assert len(lazy.query(ToolCallMessage)) == 3


class TestFoldedRowLayouts:
    """A tool call inside a collapsed group costs no more than its mount."""

    async def test_tool_call_in_collapsed_group_stays_within_two_layouts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        screen_layouts: list[None],
    ) -> None:
        """Starting a folded tool lays out for its mount; finishing it does not.

        Nothing the user can see changes size when a hidden row starts running
        or receives its result, or when the summary line counts one more call.
        """
        # A slow run must not let the elapsed counter grow a digit mid-test.
        monkeypatch.setattr("deepagents_code.tui.widgets.loading.time", lambda: 100.0)
        async with _running_app() as (app, pilot):
            await app._set_spinner("Thinking")
            first = await _start(app, file_path="/repo/a.py")
            _finish(app, first)
            await _settle(app, pilot)
            screen_layouts.clear()

            tool = await _start(app, file_path="/repo/b.py")
            await _settle(app, pilot)
            started = len(screen_layouts)
            _finish(app, tool)
            await app._set_spinner("Thinking")
            await _settle(app, pilot)

            assert tool.display is False
            assert started <= 2
            assert len(screen_layouts) == started
            summary = app.query_one(ToolGroupSummary)
            assert _lines(summary)[0].endswith("Read 2 files")


class TestFoldedRowReveal:
    """A row updated while folded looks the same as one that never saved a layout."""

    @pytest.mark.parametrize(
        ("scenario", "size"),
        [
            pytest.param(_expand_live_group, (100, 40), id="expand-and-collapse"),
            pytest.param(_error_unfolds_row, (100, 40), id="error-unfolds-row"),
            pytest.param(_resize_while_folded, (100, 40), id="resize-while-folded"),
            pytest.param(
                _approval_reveals_pending_row, (100, 40), id="approval-reveals-row"
            ),
            pytest.param(_diff_folds_with_its_tool, (100, 40), id="diff-row"),
            pytest.param(_wrapping_summary, (40, 40), id="summary-wraps"),
            pytest.param(_compacted_group_expands, (100, 40), id="compacted-group"),
            pytest.param(_thread_switch_restores_rows, (100, 40), id="thread-switch"),
        ],
    )
    async def test_revealed_rows_match_the_reference(
        self,
        scenario: Scenario,
        size: tuple[int, int],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Content, height, and position match a run that always relayouts."""
        saved, reference = await _play_both_ways(scenario, monkeypatch, size)

        assert saved == reference
