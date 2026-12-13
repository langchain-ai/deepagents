"""Tests for persisted goal-state notice reconciliation."""

import logging
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_code.app import DeepAgentsApp
from deepagents_code.goal_state_notice import (
    anchor_summarization_event,
    build_goal_state_notice,
    goal_state_notice_info,
)

if TYPE_CHECKING:
    from collections.abc import Iterator


def _active_state() -> dict[str, object]:
    return {
        "_goal_objective": "ship it",
        "_goal_status": "active",
        "_goal_rubric": "tests pass",
    }


async def test_active_paused_active_persists_three_append_events() -> None:
    """A return to an earlier state does not reuse or replace its first event."""
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    states = [
        {"_goal_objective": "ship it", "_goal_status": "active"},
        {"_goal_objective": "ship it", "_goal_status": "paused"},
        {"_goal_objective": "ship it", "_goal_status": "active"},
    ]

    for state in states:
        notice = build_goal_state_notice(state)
        assert await app._persist_goal_rubric_state(
            notice=notice,
            state_update=state,
        )

    assert updater.aupdate_state.await_count == 3
    notices = [
        awaited.args[1]["messages"][0]
        for awaited in updater.aupdate_state.await_args_list
    ]
    assert len({notice.id for notice in notices}) == 3
    assert (
        notices[0].additional_kwargs["state_fingerprint"]
        == notices[2].additional_kwargs["state_fingerprint"]
    )


async def test_invalid_later_notice_is_superseded_by_current_inactive_state() -> None:
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    inactive = build_goal_state_notice({}, event_id="goal-event-inactive")
    invalid_active = HumanMessage(
        content=(
            "[SYSTEM] Goal/rubric state changed.\n\n"
            "- Goal status: active\n"
            "- Goal actionable: yes\n"
            "- Rubric active: yes"
        ),
    )
    checkpoint = {"messages": [inactive, invalid_active]}

    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()

    current = updater.aupdate_state.await_args.args[1]["messages"][0]
    assert "Goal status: not set" in current.content
    assert goal_state_notice_info(current) is not None


async def test_stale_notice_appends_current_state() -> None:
    """A newer checkpoint state supersedes an older canonical notice."""
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    stale = build_goal_state_notice(
        {"_goal_objective": "ship it", "_goal_status": "paused"},
        event_id="goal-event-paused",
    )
    checkpoint = {**_active_state(), "messages": [stale]}

    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()

    current = updater.aupdate_state.await_args.args[1]["messages"][0]
    assert "Goal status: active" in current.content
    assert current.id != stale.id


async def test_compaction_cutoff_repins_once() -> None:
    """A matching notice before the active cutoff is appended once after it."""
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    state = _active_state()
    old_notice = build_goal_state_notice(state, event_id="goal-event-old")
    user = HumanMessage(content="continue", id="user-1")
    event = {
        "summary_message": HumanMessage(
            content="summary",
            additional_kwargs={"lc_source": "summarization"},
        ),
        "cutoff_index": 1,
    }
    checkpoint = {
        **state,
        "messages": [old_notice, user],
        "_summarization_event": event,
    }

    fetch = AsyncMock(return_value=checkpoint)
    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()
    repinned = updater.aupdate_state.await_args.args[1]["messages"][0]
    assert repinned.id != old_notice.id

    updater.aupdate_state.reset_mock()
    checkpoint["messages"] = [old_notice, user, repinned]
    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()
    updater.aupdate_state.assert_not_awaited()


@pytest.mark.parametrize("cutoff_index", [-1, 99, "1", True, None])
async def test_out_of_range_cutoff_treats_a_matching_notice_as_visible(
    cutoff_index: object,
) -> None:
    """An unusable cutoff must not discount a notice the model can see.

    `_summarization_cutoff` is called with `message_count`, so an out-of-range,
    negative, or non-int cutoff degrades to `0` rather than being trusted.
    Without that, a stale index would mark the tail notice invisible and the
    predicate would rewrite it on every turn. Dropping the `message_count`
    argument breaks nothing else in the suite, so this pins it.
    """
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    state = _active_state()
    notice = build_goal_state_notice(state, event_id="goal-event-current")
    checkpoint = {
        **state,
        "messages": [HumanMessage(content="continue", id="user-1"), notice],
        "_summarization_event": {
            "summary_message": HumanMessage(content="summary"),
            "cutoff_index": cutoff_index,
        },
    }

    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()

    updater.aupdate_state.assert_not_awaited()


async def test_unusable_cutoff_is_logged_by_the_notice_predicate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Degrading the cutoff to 0 changes the outcome, so it must be visible.

    A collapsed cutoff makes the `latest[0] >= cutoff` freshness test trivially
    true, so a stale notice counts as visible and the durable write is skipped.
    The middleware logs the same discard; staying silent here would leave the two
    sides disagreeing for no discoverable reason.
    """
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    state = _active_state()
    notice = build_goal_state_notice(state, event_id="goal-event-current")
    checkpoint = {
        **state,
        "messages": [HumanMessage(content="continue", id="user-1"), notice],
        "_summarization_event": {
            "summary_message": HumanMessage(content="summary"),
            "cutoff_index": "not-an-int",
        },
    }

    with (
        patch.object(
            app,
            "_get_thread_state_values",
            AsyncMock(return_value=checkpoint),
        ),
        caplog.at_level(logging.WARNING, logger="deepagents_code.goal_state_notice"),
    ):
        assert await app._ensure_goal_state_notice()

    assert "Discarding malformed `_summarization_event`" in caplog.text


async def test_usable_cutoff_is_not_logged_as_a_discard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The normal path must stay quiet, or the warning means nothing."""
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    state = _active_state()
    notice = build_goal_state_notice(state, event_id="goal-event-current")
    checkpoint = {
        **state,
        "messages": [HumanMessage(content="continue", id="user-1"), notice],
        "_summarization_event": {
            "summary_message": HumanMessage(content="summary"),
            "cutoff_index": 1,
        },
    }

    with (
        patch.object(
            app,
            "_get_thread_state_values",
            AsyncMock(return_value=checkpoint),
        ),
        caplog.at_level(logging.WARNING, logger="deepagents_code.goal_state_notice"),
    ):
        assert await app._ensure_goal_state_notice()

    assert "Discarding malformed" not in caplog.text


@pytest.mark.parametrize("parallel_calls", [False, True])
async def test_notice_defers_for_incomplete_tool_result_batch(
    parallel_calls: bool,
) -> None:
    """Let recovery middleware repair a tool batch before inserting a notice."""
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    tool_calls = [{"name": "one", "args": {}, "id": "call-1"}]
    if parallel_calls:
        tool_calls.append({"name": "two", "args": {}, "id": "call-2"})
    assistant = AIMessage(content="", tool_calls=tool_calls)
    partial = [assistant, ToolMessage(content="done", tool_call_id="call-1")]
    if not parallel_calls:
        partial = [assistant]
    checkpoint = {**_active_state(), "messages": partial}

    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()
    updater.aupdate_state.assert_not_awaited()

    complete = [assistant, ToolMessage(content="done", tool_call_id="call-1")]
    if parallel_calls:
        complete.append(ToolMessage(content="done", tool_call_id="call-2"))
    checkpoint["messages"] = complete
    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()
    updater.aupdate_state.assert_awaited_once()


def _goal_free_checkpoint() -> dict[str, Any]:
    """Return thread state with no goal-state message, goal, or rubric."""
    return {
        "messages": [
            HumanMessage(content="hello", id="user-1"),
            AIMessage(content="hi", id="ai-1"),
        ]
    }


def _goal_free_app() -> tuple[DeepAgentsApp, AsyncMock]:
    """Return an app on `thread-1` and the mock that records its state writes."""
    updater = SimpleNamespace(aupdate_state=AsyncMock())
    app = DeepAgentsApp(agent=MagicMock())
    app._agent = updater
    app._lc_thread_id = "thread-1"
    return app, updater.aupdate_state


@contextmanager
def _usage_sync_disabled(app: DeepAgentsApp) -> Iterator[None]:
    """Stop the post-turn usage sync.

    With a local agent it reads the whole thread state through the same method
    as the goal-state notice check, so it would hide whether the check read
    the thread.
    """
    with patch.object(
        app, "_sync_session_cost_from_checkpoint", new_callable=AsyncMock
    ):
        yield


async def test_goal_free_thread_is_read_once() -> None:
    """The check does not read a thread again once a read found it goal-free."""
    app, write = _goal_free_app()
    fetch = AsyncMock(return_value=_goal_free_checkpoint())

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()
        assert await app._ensure_goal_state_notice()

    fetch.assert_awaited_once_with("thread-1")
    write.assert_not_awaited()


async def test_goal_changed_on_server_still_appends_notice() -> None:
    """A goal set after a goal-free check brings the per-turn read back.

    The agent's `update_goal` tool changes goal state on the server during a
    turn, so the next check must read the thread to append the current notice.
    """
    app, write = _goal_free_app()
    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=_goal_free_checkpoint()),
    ):
        assert await app._ensure_goal_state_notice()

    app._active_goal = "ship it"
    app._goal_status = "active"
    accepted = app._goal_state_update()
    active_notice = build_goal_state_notice(accepted, event_id="goal-event-active")
    assert await app._persist_goal_rubric_state(
        notice=active_notice,
        state_update=accepted,
    )
    write.reset_mock()
    blocked = {
        **accepted,
        "_goal_status": "blocked",
        "_goal_status_note": "need credentials",
        "messages": [*_goal_free_checkpoint()["messages"], active_notice],
    }
    fetch = AsyncMock(return_value=blocked)

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()

    fetch.assert_awaited_once_with("thread-1")
    assert write.await_args is not None
    current = write.await_args.args[1]["messages"][0]
    assert "Goal status: blocked" in current.content
    assert current.id != active_notice.id


async def test_goal_write_ends_the_goal_free_result() -> None:
    """A cleared goal leaves the client empty but its notice in the thread."""
    app, write = _goal_free_app()
    checkpoint = _goal_free_checkpoint()
    with patch.object(
        app,
        "_get_thread_state_values",
        AsyncMock(return_value=checkpoint),
    ):
        assert await app._ensure_goal_state_notice()

    cleared = app._goal_state_update()
    cleared_notice = build_goal_state_notice(cleared, event_id="goal-event-cleared")
    assert await app._persist_goal_rubric_state(
        notice=cleared_notice,
        state_update=cleared,
    )
    write.reset_mock()
    fetch = AsyncMock(
        return_value={"messages": [*checkpoint["messages"], cleared_notice]}
    )

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()

    fetch.assert_awaited_once_with("thread-1")
    write.assert_not_awaited()


async def test_unsaved_client_rubric_keeps_the_read() -> None:
    """A rubric the thread never received still goes out with the next turn."""
    app, _ = _goal_free_app()
    fetch = AsyncMock(return_value=_goal_free_checkpoint())

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()
        app._active_rubric = "tests pass"
        assert await app._ensure_goal_state_notice()
        assert await app._ensure_goal_state_notice()

    assert fetch.await_count == 3


async def test_caller_snapshot_does_not_mark_thread_goal_free() -> None:
    """A snapshot the caller read earlier can predate a goal write."""
    app, _ = _goal_free_app()
    fetch = AsyncMock(return_value=_goal_free_checkpoint())

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice(state_values=_goal_free_checkpoint())
        fetch.assert_not_awaited()
        assert await app._ensure_goal_state_notice()

    fetch.assert_awaited_once_with("thread-1")


async def test_check_that_sees_goal_history_drops_the_goal_free_result() -> None:
    """The post-turn sync passes its own snapshot, which can show goal history."""
    app, write = _goal_free_app()
    cleared_notice = build_goal_state_notice({}, event_id="goal-event-cleared")
    changed = {"messages": [*_goal_free_checkpoint()["messages"], cleared_notice]}
    fetch = AsyncMock(side_effect=[_goal_free_checkpoint(), changed])

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()
        assert await app._ensure_goal_state_notice(state_values=changed)
        assert await app._ensure_goal_state_notice()

    assert fetch.await_count == 2
    write.assert_not_awaited()


async def test_goal_free_result_does_not_carry_to_another_thread() -> None:
    """A thread the client moves to without a history load is read first."""
    app, _ = _goal_free_app()
    fetch = AsyncMock(return_value=_goal_free_checkpoint())

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()
        app._lc_thread_id = "thread-2"
        assert await app._ensure_goal_state_notice()
        assert await app._ensure_goal_state_notice()

    assert [call.args for call in fetch.await_args_list] == [
        ("thread-1",),
        ("thread-2",),
    ]


async def test_resumed_goal_free_thread_skips_the_first_read() -> None:
    """The history load on resume already shows that the thread is goal-free."""
    app, write = _goal_free_app()
    fetch = AsyncMock(return_value=_goal_free_checkpoint())

    with patch.object(app, "_get_thread_state_values", fetch):
        await app._fetch_thread_history_data("thread-1")
        assert await app._ensure_goal_state_notice()

    fetch.assert_awaited_once_with("thread-1")
    write.assert_not_awaited()


async def test_resumed_thread_with_goal_history_keeps_the_read() -> None:
    """A resume drops a goal-free result when the thread changed elsewhere.

    Another process can add goal history while this client is on a different
    thread, so the history load must not keep the earlier result.
    """
    app, _ = _goal_free_app()
    cleared_notice = build_goal_state_notice({}, event_id="goal-event-cleared")
    changed = {"messages": [*_goal_free_checkpoint()["messages"], cleared_notice]}
    fetch = AsyncMock(side_effect=[_goal_free_checkpoint(), changed, changed])

    with patch.object(app, "_get_thread_state_values", fetch):
        assert await app._ensure_goal_state_notice()
        await app._fetch_thread_history_data("thread-1")
        assert await app._ensure_goal_state_notice()

    assert fetch.await_count == 3


async def test_plain_turns_read_a_goal_free_thread_once() -> None:
    """Plain prompts on a goal-free thread do not repeat the full state read."""
    app = DeepAgentsApp(agent=MagicMock())
    async with app.run_test() as pilot:
        await pilot.pause()
        app._agent = SimpleNamespace(aupdate_state=AsyncMock())
        app._lc_thread_id = "thread-1"
        fetch = AsyncMock(return_value=_goal_free_checkpoint())

        with (
            patch(
                "deepagents_code.tui.textual_adapter.execute_task_textual",
                new_callable=AsyncMock,
            ) as execute,
            _usage_sync_disabled(app),
            patch.object(app, "_get_thread_state_values", fetch),
        ):
            await app._run_agent_task("first prompt")
            await app._run_agent_task("second prompt")

        assert execute.await_count == 2
        fetch.assert_awaited_once_with("thread-1")


@pytest.mark.parametrize(
    ("turn", "client_rubric"),
    [
        pytest.param(
            {"message": "[SYSTEM] Goal/rubric state changed."},
            None,
            id="notice-text",
        ),
        pytest.param(
            {
                "message": "run the skill",
                "message_kwargs": {"additional_kwargs": {"lc_source": "goal_state"}},
            },
            None,
            id="message-metadata",
        ),
        pytest.param(
            {"message": "", "graph_input": {"messages": []}},
            None,
            id="graph-input",
        ),
        pytest.param({"message": "grade this"}, "tests pass", id="rubric-input"),
    ],
)
async def test_turn_that_can_add_goal_state_restores_the_read(
    turn: dict[str, Any],
    client_rubric: str | None,
) -> None:
    """Only a plain prompt keeps a goal-free result for the next turn."""
    app = DeepAgentsApp(agent=MagicMock())
    async with app.run_test() as pilot:
        await pilot.pause()
        app._agent = SimpleNamespace(aupdate_state=AsyncMock())
        app._lc_thread_id = "thread-1"
        fetch = AsyncMock(return_value=_goal_free_checkpoint())

        with (
            patch(
                "deepagents_code.tui.textual_adapter.execute_task_textual",
                new_callable=AsyncMock,
            ),
            _usage_sync_disabled(app),
            patch.object(app, "_get_thread_state_values", fetch),
        ):
            await app._run_agent_task("first prompt")
            app._active_rubric = client_rubric
            await app._run_agent_task(**turn)
            app._active_rubric = None
            reads = fetch.await_count
            await app._run_agent_task("next prompt")

        assert fetch.await_count == reads + 1


def test_anchor_summarization_event_follows_id_after_removal() -> None:
    messages = [
        HumanMessage("a", id="a"),
        HumanMessage("c", id="c"),
        HumanMessage("d", id="d"),
    ]
    event = {"cutoff_index": 3, "cutoff_message_id": "d", "created_at_index": 4}

    anchored = anchor_summarization_event(event, messages)

    assert anchored == {
        "cutoff_index": 2,
        "cutoff_message_id": "d",
        "created_at_index": 3,
    }
    assert event["cutoff_index"] == 3


def test_anchor_summarization_event_reads_serialized_messages() -> None:
    event = {"cutoff_index": 2, "cutoff_message_id": "c"}

    anchored = anchor_summarization_event(event, [{"id": "a"}, {"id": "c"}])

    assert anchored["cutoff_index"] == 1


@pytest.mark.parametrize(
    "event",
    [
        None,
        {"cutoff_index": 1},
        {"cutoff_index": 1, "cutoff_message_id": "gone"},
        {"cutoff_index": 1, "cutoff_message_id": "b"},
        {"cutoff_index": True, "cutoff_message_id": "b"},
    ],
)
def test_anchor_summarization_event_leaves_unresolvable_events(event: object) -> None:
    messages = [HumanMessage("a", id="a"), HumanMessage("b", id="b")]

    assert anchor_summarization_event(event, messages) is event
