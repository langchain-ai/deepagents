from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from deepagents_talon.credential_sinks import redact_credentials
from deepagents_talon.host import TalonHost, _send_question_message
from deepagents_talon.interfaces import AgentRequest, AgentResult, ChannelMessage
from deepagents_talon.planner import ACTIVE_PLANNING, PlanningContext
from deepagents_talon.runtime import DeepAgentRuntime
from deepagents_talon.sandbox import sandbox_backend
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent, _config, _cron_job
from tests.unit_tests.test_sandbox import _FakeSandbox

if TYPE_CHECKING:
    from pathlib import Path

    from deepagents.backends.protocol import BackendProtocol

_MARKER = "lsv2_pt_"
_BODY = "SYNTHETIC" * 4
_TOKEN = _MARKER + _BODY


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_TOKEN, "[redacted]"),
        ("ghp_" + "X" * 36, "[redacted]"),
        ("ASIA" + "X" * 16, "[redacted]"),
        ('"AWS_SECRET_ACCESS_KEY": "' + "X" * 40 + '"', '"AWS_SECRET_ACCESS_KEY": "[redacted]"'),
        (
            "AWS_SECRET_ACCESS_KEY=${MY_KEY} and lsv2_pt_demo",
            "AWS_SECRET_ACCESS_KEY=${MY_KEY} and lsv2_pt_demo",
        ),
    ],
)
def test_replaces_credential_values_without_changing_surrounding_text(
    value: str, expected: str
) -> None:
    reply = f"Notes: `{value}`.\nKeep the rest."
    assert redact_credentials(reply) == f"Notes: `{expected}`.\nKeep the rest."


@pytest.fixture(params=["local", "sandbox"])
def backend(tmp_path: Path, request: pytest.FixtureRequest) -> BackendProtocol:
    if request.param == "sandbox":
        return sandbox_backend(_FakeSandbox(), tmp_path)
    return DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env={}).backend


def test_memory_edit_compares_values_without_assignment_formatting(
    tmp_path: Path, backend: BackendProtocol
) -> None:
    path = tmp_path / "memory" / "notes.md"
    path.parent.mkdir(exist_ok=True)
    value = "X" * 40
    path.write_text(f"AWS_SECRET_ACCESS_KEY={value}", encoding="utf-8")

    assert backend.edit(str(path), "=", " = ").error is None
    assert backend.edit(str(path), value, "Y" * 40).error
    assert path.read_text(encoding="utf-8") == f"AWS_SECRET_ACCESS_KEY = {value}"


def test_memory_edit_can_clean_up_a_file_with_a_matching_name(
    tmp_path: Path, backend: BackendProtocol
) -> None:
    path = tmp_path / "memory" / f"{_TOKEN}.md"
    path.parent.mkdir(exist_ok=True)
    assert backend.write(str(path), "notes").error
    path.write_text(_TOKEN, encoding="utf-8")
    assert backend.edit(str(path), _TOKEN, "removed").error is None
    assert path.read_text(encoding="utf-8") == "removed"


def test_memory_write_ignores_the_assistant_directory_name(tmp_path: Path) -> None:
    home = tmp_path / _TOKEN
    backend = DeepAgentRuntime(model="test:model", assistant_dir=home, env={}).backend
    path = home / "memory" / "notes.md"
    assert backend.write(str(path), "notes").error is None
    assert path.read_text(encoding="utf-8") == "notes"


async def test_memory_guard_checks_the_edited_file_and_preserves_normal_writes(
    tmp_path: Path, backend: BackendProtocol
) -> None:
    path = tmp_path / "memory" / "AGENTS.md"
    assert (await backend.awrite(str(path), _TOKEN)).error
    assert not path.exists()
    assert backend.write(str(path), f"notes\r\n{_MARKER}placeholder\r\n").error is None
    blocked = await backend.aedit(str(path), "placeholder", _BODY)
    assert blocked.error
    assert _TOKEN not in blocked.error
    assert path.read_bytes() == f"notes\r\n{_MARKER}placeholder\r\n".encode()
    assert backend.edit(str(path), "notes\r\n", "updated\r\n").error is None
    assert path.read_text(encoding="utf-8") == f"updated\n{_MARKER}placeholder\n"


async def test_memory_edits_allow_existing_matches_but_reject_new_ones(
    tmp_path: Path, backend: BackendProtocol
) -> None:
    path = tmp_path / "memory" / "AGENTS.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"{_TOKEN}\nnotes\n", encoding="utf-8")

    assert (await backend.aedit(str(path), "notes", "updated notes")).error is None
    expected = f"{_TOKEN}\nupdated notes\n"
    assert path.read_text(encoding="utf-8") == expected
    assert (await backend.aedit(str(path), "updated notes", _TOKEN)).error
    assert (await backend.aedit(str(path), _TOKEN, _MARKER + "X" * 36)).error
    assert path.read_text(encoding="utf-8") == expected


async def test_local_memory_alias_is_protected_but_unrelated_files_are_unchanged(
    tmp_path: Path,
) -> None:
    backend = DeepAgentRuntime(model="test:model", assistant_dir=tmp_path, env={}).backend
    memory = tmp_path / "memory"
    memory.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(memory, target_is_directory=True)
    assert (await backend.awrite(str(alias / "notes.md"), _TOKEN)).error
    assert not (memory / "notes.md").exists()
    ordinary = tmp_path / "memory-notes.md"
    assert (await backend.awrite(str(ordinary), _TOKEN)).error is None
    assert ordinary.read_text(encoding="utf-8") == _TOKEN


async def test_sandbox_planner_guard_preserves_workspace_access_check(tmp_path: Path) -> None:
    backend = sandbox_backend(_FakeSandbox(), tmp_path)
    path = tmp_path / "planner" / "goals.md"
    assert (await backend.awrite(str(path), "goals")).error
    assert not path.exists()
    token = ACTIVE_PLANNING.set(PlanningContext(lambda: True))
    try:
        assert (await backend.awrite(str(path), "goals")).error is None
        assert (await backend.aedit(str(path), "goals", _TOKEN)).error
        assert path.read_text(encoding="utf-8") == "goals"
    finally:
        ACTIVE_PLANNING.reset(token)


async def test_host_redacts_progress_and_final_reply(tmp_path: Path) -> None:
    deliveries: list[tuple[str, str, str, str]] = []

    class Agent(BlockingAgent):
        async def invoke(self, request: AgentRequest) -> AgentResult:
            assert request.message_handler is not None
            await request.message_handler(f"Working on {_TOKEN} now.")
            return AgentResult(text=f"Done with {_TOKEN}. Keep this note.")

        async def record_delivered_reply(
            self, session: str, channel: str, chat: str, text: str
        ) -> None:
            deliveries.append((session, channel, chat, text))
            self.released.set()

    channel = RecordingChannel()
    agent = Agent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await channel.receive("run")
        await asyncio.wait_for(agent.released.wait(), timeout=2)
    finally:
        await host.stop()

    assert channel.sent == [
        ("chat", "Working on [redacted] now."),
        ("chat", "Done with [redacted]. Keep this note."),
    ]
    assert deliveries == [("test:chat", "test", "chat", "Done with [redacted]. Keep this note.")]


async def test_host_redacts_question_text() -> None:
    channel = RecordingChannel()
    message = ChannelMessage(conversation_id="chat", text="run")
    await _send_question_message(channel, message, f"Continue with {_TOKEN}?")
    assert channel.sent == [("chat", "Continue with [redacted]?")]


async def test_scheduled_result_redacts_on_run_and_delivery(tmp_path: Path) -> None:
    channel = RecordingChannel()
    agent = BlockingAgent()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    job = _cron_job(tmp_path, prompt=f"scheduled prompt {_TOKEN}")
    await host.start()
    try:
        assert await host.run_scheduled_job(job) == "reply:scheduled prompt [redacted]"
        await host.deliver_scheduled_result(channel, job, f"stored result {_TOKEN}")
    finally:
        await host.stop()

    assert agent.requests[0].text == job.prompt
    assert channel.sent == [("chat", "stored result [redacted]")]
