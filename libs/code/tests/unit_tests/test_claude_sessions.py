"""Tests for importing local Claude Code sessions."""

import json
import os
import sys
from typing import TYPE_CHECKING

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from deepagents_code import sessions
from deepagents_code.claude_sessions import (
    ClaudeSession,
    ClaudeSessionError,
    import_session,
    list_sessions,
    select_session,
)
from deepagents_code.main import parse_args
from deepagents_code.thread_ownership import OWNER_KEY, ensure_owned
from deepagents_code.tui.claude_thread_source import (
    ClaudeSessionPickerApp,
    build_picker_app,
)
from deepagents_code.tui.widgets.thread_selector import ThreadOption

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig


_SESSION = "69d9800a-6513-4d20-ad28-48738b79130e"


def _write_session(
    root: Path, cwd: Path, *, prompt: str = "Find the failing test"
) -> Path:
    directory = root / "projects" / "project"
    directory.mkdir(parents=True)
    transcript = directory / f"{_SESSION}.jsonl"
    rows = [
        ("cmd", None, "user", "<command-name>/model</command-name>"),
        (
            "output",
            "cmd",
            "user",
            [
                {
                    "type": "text",
                    "text": "<local-command-stdout>Model set</local-command-stdout>",
                }
            ],
        ),
        ("u", "output", "user", prompt),
        ("old", "u", "assistant", "Abandoned answer after rewind"),
        (
            "a",
            "u",
            "assistant",
            [
                {
                    "type": "tool_use",
                    "id": "call_a",
                    "name": "Read",
                    "input": {"file_path": "a.py"},
                },
                {
                    "type": "tool_use",
                    "id": "call_b",
                    "name": "Read",
                    "input": {"file_path": "b.py"},
                },
                {
                    "type": "tool_use",
                    "id": "call_cancelled",
                    "name": "Bash",
                    "input": {},
                },
            ],
        ),
        (
            "r1",
            "a",
            "user",
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_a",
                    "content": "first result",
                }
            ],
        ),
        (
            "r2",
            "a",
            "user",
            [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_b",
                    "content": "second result",
                }
            ],
        ),
        ("meta", "r2", "user", "old harness instruction"),
        ("answer", "meta", "assistant", [{"type": "text", "text": "Found it"}]),
    ]
    transcript.write_text(
        "\n".join(
            json.dumps(
                {
                    "uuid": uid,
                    "parentUuid": parent,
                    "type": role,
                    "cwd": str(cwd),
                    "message": {"content": content},
                    "isMeta": uid == "meta",
                }
            )
            for uid, parent, role, content in rows
        )
        + "\n{",
        encoding="utf-8",
    )
    return transcript


async def test_import_continues_as_dcode_history_without_replaying_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    transcript = _write_session(tmp_path, tmp_path)
    original = transcript.read_bytes()
    session = select_session(_SESSION)
    assert session is not None
    thread_id = await import_session(session, agent_name="agent", cwd=str(tmp_path))
    assert await sessions.get_thread_cwd(thread_id) == str(tmp_path)
    lease = ensure_owned(thread_id)
    try:
        async with sessions.get_checkpointer() as saver:
            graph = create_agent(
                FakeListChatModel(responses=["Continuing"]), checkpointer=saver
            )
            config: RunnableConfig = {
                "configurable": {"thread_id": thread_id, OWNER_KEY: lease.token}
            }
            state = await graph.aget_state(config)
            assert not state.next
            user, call, first, second, answer = state.values["messages"]
            assert isinstance(user, HumanMessage)
            assert user.text == "Find the failing test"
            assert isinstance(call, AIMessage)
            assert [tool["id"] for tool in call.tool_calls] == ["call_a", "call_b"]
            assert isinstance(first, ToolMessage)
            assert first.text == "first result"
            assert isinstance(second, ToolMessage)
            assert second.text == "second result"
            assert isinstance(answer, AIMessage)
            assert answer.text == "Found it"
            await graph.ainvoke({"messages": [HumanMessage("Continue")]}, config)
            assert (
                await import_session(session, agent_name="agent", cwd=str(tmp_path))
                == thread_id
            )
            assert (await graph.aget_state(config)).values["messages"][
                -1
            ].text == "Continuing"
    finally:
        lease.release()
    assert transcript.read_bytes() == original


async def test_picker_finds_older_sessions_and_imports_highlighted_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    for i in range(23):
        prompt = f"Fix [bold] billing {i}" if i < 2 else f"Recent task {i}"
        path = _write_session(tmp_path / str(i), tmp_path, prompt=prompt)
        target = (
            tmp_path / "projects" / str(i) / f"00000000-0000-0000-0000-{i:012d}.jsonl"
        )
        target.parent.mkdir(parents=True)
        path.rename(target)
        os.utime(target, (1 + i, 1 + i))

    launched: list[ClaudeSessionPickerApp] = []

    def _capture(self: ClaudeSessionPickerApp) -> str | None:
        launched.append(self)
        return None

    monkeypatch.setattr(ClaudeSessionPickerApp, "run", _capture)
    assert select_session("") is None
    assert len(launched) == 1

    monkeypatch.chdir(tmp_path)
    app, source = build_picker_app(list_sessions())
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        visible = [w for w in app.screen.query(ThreadOption) if w.display]
        assert len(visible) == 23
        await pilot.press(*"BILLING")
        await pilot.pause()
        visible = [w for w in app.screen.query(ThreadOption) if w.display]
        assert len(visible) == 2
        await pilot.press("down", "enter")
        await pilot.pause()
    assert app.return_value is not None
    chosen = source.session_for(app.return_value)
    assert chosen is not None
    assert chosen.title == "Fix [bold] billing 0"
    with pytest.raises(ClaudeSessionError, match="Expected a Claude Code session UUID"):
        select_session("*")


async def test_picker_and_import_preserve_user_skill_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    _write_session(
        tmp_path,
        tmp_path,
        prompt="<command-message>review</command-message>\n"
        "<command-name>/review</command-name>\n"
        "<command-args>fix the auth bug</command-args>",
    )
    session = select_session(_SESSION)
    assert session is not None
    assert session.title == "/review fix the auth bug"
    thread = await import_session(session, agent_name="agent", cwd=str(tmp_path))
    assert (await sessions.read_thread_messages(thread))[0].text == session.title


async def test_picker_does_not_select_when_search_has_no_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    monkeypatch.chdir(tmp_path)
    session = ClaudeSession(tmp_path / f"{_SESSION}.jsonl", other_dir, "Fix billing")
    app, _source = build_picker_app([(session, 100.0)])
    async with app.run_test(size=(120, 30)) as pilot:
        await pilot.pause()
        visible = [w for w in app.screen.query(ThreadOption) if w.display]
        assert len(visible) == 1
        await pilot.press("z", "z", "z", "enter")
        await pilot.pause()
        visible = [w for w in app.screen.query(ThreadOption) if w.display]
        assert len(visible) == 0
        await pilot.press("escape")
        await pilot.pause()
    assert app.return_value is None


@pytest.mark.parametrize(
    "argv", [["--resume-claude", "--resume"], ["--resume-claude", "-n", "continue"]]
)
def test_rejects_ambiguous_resume_args(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["dcode", *argv])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2


async def test_import_preserves_complete_cost_history_for_dcode_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

    from deepagents_code import cost_tracking
    from deepagents_code.cost_tracking import CostTrackingMiddleware

    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(sessions, "get_db_path", lambda: tmp_path / "sessions.db")
    monkeypatch.setattr(cost_tracking, "estimate_cost", lambda *_args, **_kw: 0.12)
    _write_session(tmp_path, tmp_path)
    session = select_session(_SESSION)
    assert session is not None
    thread_id = await import_session(session, agent_name="agent", cwd=str(tmp_path))

    lease = ensure_owned(thread_id)
    try:
        async with sessions.get_checkpointer() as saver:
            reply = AIMessage(
                content="Continuing",
                usage_metadata={
                    "input_tokens": 120,
                    "output_tokens": 30,
                    "total_tokens": 150,
                },
                response_metadata={
                    "model_name": "claude-sonnet-4-6",
                    "model_provider": "anthropic",
                },
            )
            graph = create_agent(
                GenericFakeChatModel(messages=iter([reply])),
                middleware=[CostTrackingMiddleware()],
                checkpointer=saver,
            )
            config: RunnableConfig = {
                "configurable": {"thread_id": thread_id, OWNER_KEY: lease.token}
            }
            initial = (await graph.aget_state(config)).values
            assert initial["_session_cost_usd"] == pytest.approx(0.0)
            assert initial["_session_cost_breakdown"]["historical_complete"] is True
            assert initial["_session_cost_breakdown"]["imported_from"] == "Claude Code"

            await graph.ainvoke({"messages": [HumanMessage("Continue")]}, config)
            after = (await graph.aget_state(config)).values
            breakdown = after["_session_cost_breakdown"]
            assert after["_session_cost_usd"] == pytest.approx(0.12)
            assert breakdown["request_count"] == 1
            assert breakdown["priced_request_count"] == 1
            assert breakdown["historical_complete"] is True
            assert breakdown["imported_from"] == "Claude Code"
    finally:
        lease.release()
