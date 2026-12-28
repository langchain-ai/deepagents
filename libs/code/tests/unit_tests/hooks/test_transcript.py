"""Unit tests for Hooks v2 transcripts and session runtime."""

from __future__ import annotations

import dataclasses
import gc
import json
import os
import stat
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    ChatMessage,
    HumanMessage,
    ToolMessage,
)

from deepagents_code._constants import LOCAL_CONTEXT_MESSAGE_SOURCE
from deepagents_code.approval_mode import ApprovalMode
from deepagents_code.hooks.models.domain import (
    AgentIdentity,
    HookContext,
    HookEvent,
    HookInvocation,
    SubagentStartEvent,
)
from deepagents_code.hooks.runtime import HooksRuntime
from deepagents_code.hooks.transcript import (
    SUBAGENT_TRANSCRIPT_ID_METADATA_KEY,
    TranscriptRecorder,
    TranscriptStore,
    redact_transcript_value,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from langchain_core.messages import BaseMessage


def test_transcript_store_permissions_atomicity_revision_redaction(
    tmp_path: Path,
) -> None:
    store = TranscriptStore(tmp_path / "transcripts", retention_revisions=2)
    store.append_messages(
        "thread-a",
        [
            HumanMessage(
                content=(
                    "token OPENAI_API_KEY=placeholder "
                    "https://example.com?access_token=opaque"
                )
            ),
            AIMessage(content="done"),
        ],
    )
    handle = store.materialize("thread-a")

    assert handle.path.is_file()
    assert handle.path.is_absolute()
    if os.name != "nt":
        assert stat.S_IMODE(handle.path.stat().st_mode) == 0o600
    lines = handle.path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    assert "placeholder" not in first["content"]
    assert "opaque" not in first["content"]
    assert "[redacted]" in first["content"]
    assert first["sequence"] == 0
    assert handle.revision == store.revision("thread-a")
    assert "tool_calls" not in first

    previous = handle.path.read_text(encoding="utf-8")
    store.append_messages("thread-a", [HumanMessage(content="again")])
    second = store.materialize("thread-a")

    assert second.revision != handle.revision
    assert previous != second.path.read_text(encoding="utf-8")
    backups = list(handle.path.parent.glob(f"{handle.path.name}.bak-*"))
    assert backups
    assert backups[0].read_text(encoding="utf-8") == previous
    assert backups[0].name.endswith(handle.revision)

    agent = store.materialize("thread-a", agent_id="agent-1")
    assert agent.path == store.agent_path("thread-a", "agent-1")
    assert agent.path.is_absolute()
    assert agent.path.is_file()

    redacted = redact_transcript_value({"token": "placeholder"})
    assert redacted == {"token": "[redacted]"}


def test_transcript_paths_are_safe_unique_and_private(tmp_path: Path) -> None:
    root = tmp_path / "permissive"
    root.mkdir(mode=0o777)
    if os.name != "nt":
        root.chmod(0o777)
    store = TranscriptStore(root)

    identifiers = ["../escape", "a/b", "a\\b", "é", "e\u0301", "same"]
    paths = [store.thread_path(identifier) for identifier in identifiers]

    assert len(set(paths)) == len(identifiers)
    assert all(path.parent == store.root for path in paths)
    assert all(".." not in path.name and "/" not in path.name for path in paths)

    agent = store.materialize("../escape", agent_id="../../agent")
    assert agent.path.is_relative_to(store.root)
    assert agent.path.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
        assert stat.S_IMODE(agent.path.parent.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(agent.path.parent.stat().st_mode) == 0o700

    with pytest.raises(ValueError, match="nonnegative"):
        TranscriptStore(tmp_path / "invalid", retention_revisions=-1)


def test_transcript_redaction_covers_tokens_and_urls() -> None:
    bare_token = "sk-" + ("x" * 24)
    bearer = "Bearer " + ("y" * 24)
    url = "https://user:password@example.com/path?access_token=opaque#fragment"
    webhook_secret = "T00000000/B00000000/XXXXXXXXXXXXXXXXXXXXXXXX"
    webhook = f"https://hooks.slack.com/services/{webhook_secret}"
    redacted = redact_transcript_value(f"{bare_token} {bearer} {url} {webhook}")

    assert isinstance(redacted, str)
    assert bare_token not in redacted
    assert bearer not in redacted
    assert "user:password" not in redacted
    assert webhook_secret not in redacted
    assert "opaque" not in redacted
    assert "fragment" not in redacted
    assert redacted.count("[redacted]") >= 2
    assert "%5Bredacted%5D" in redacted
    assert "https://hooks.slack.com/[redacted]" in redacted


def test_transcript_repairs_corrupt_existing_file_permissions(tmp_path: Path) -> None:
    root = tmp_path / "transcripts"
    initial = TranscriptStore(root)
    path = initial.thread_path("thread")
    path.write_text("{invalid json}\n", encoding="utf-8")
    if os.name != "nt":
        path.chmod(0o644)

    reloaded = TranscriptStore(root)
    handle = reloaded.materialize("thread")

    assert handle.path.read_text(encoding="utf-8") == ""
    assert handle.revision == reloaded.revision("thread")
    if os.name != "nt":
        assert stat.S_IMODE(handle.path.stat().st_mode) == 0o600


def test_transcript_revision_is_deterministic_and_thread_safe(tmp_path: Path) -> None:
    messages = [
        HumanMessage(id="user-1", content="first"),
        AIMessage(id="assistant-1", content="second"),
    ]
    first = TranscriptStore(tmp_path / "first")
    second = TranscriptStore(tmp_path / "second")
    first.append_messages("thread", messages)
    second.append_messages("thread", messages)
    first_handle = first.materialize("thread")
    second_handle = second.materialize("thread")

    assert first_handle.revision == second_handle.revision
    assert first_handle.path.read_bytes() == second_handle.path.read_bytes()

    concurrent = TranscriptStore(tmp_path / "concurrent")

    def append(index: int) -> None:
        concurrent.append_messages(
            "thread",
            [HumanMessage(id=f"message-{index}", content=str(index))],
        )
        concurrent.materialize("thread")

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(append, range(40)))

    handle = concurrent.materialize("thread")
    records = [
        json.loads(line)
        for line in handle.path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 40
    assert [record["sequence"] for record in records] == list(range(40))
    assert len({record["message_id"] for record in records}) == 40
    assert handle.revision == concurrent.revision("thread")


def test_materialize_merges_records_written_by_another_store(tmp_path: Path) -> None:
    """Two stores sharing a transcript must not drop each other's records."""
    root = tmp_path / "transcripts"
    first = TranscriptStore(root)
    first.append_messages("thread", [HumanMessage(id="shared-1", content="shared")])
    first.materialize("thread")

    second = TranscriptStore(root)
    second.append_messages("thread", [HumanMessage(id="other-1", content="other")])
    second.materialize("thread")

    first.append_messages("thread", [HumanMessage(id="mine-1", content="mine")])
    handle = first.materialize("thread")

    records = [
        json.loads(line)
        for line in handle.path.read_text(encoding="utf-8").splitlines()
    ]
    assert [record["message_id"] for record in records] == [
        "shared-1",
        "mine-1",
        "other-1",
    ]
    assert [record["sequence"] for record in records] == [0, 1, 2]


def test_checkpoint_append_hides_local_context(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path / "transcripts")
    store.append_messages(
        "thread",
        [
            HumanMessage(
                id="local-context",
                content="hidden context",
                additional_kwargs={"lc_source": LOCAL_CONTEXT_MESSAGE_SOURCE},
            ),
            HumanMessage(id="user", content="visible input"),
        ],
    )

    transcript = store.materialize("thread").path.read_text()

    assert "hidden context" not in transcript
    assert "visible input" in transcript


def test_deferred_messages_materialize_like_an_eager_append(tmp_path: Path) -> None:
    """A reader cannot tell a deferred transcript from an eager one.

    The scenario covers each check that deferral runs early or runs again:
    repeated IDs (in one batch, across batches, across a read), a history that
    is loaded again, messages with no usable ID, and dropped messages (internal
    context, a type with no transcript role) whose IDs later messages reuse.
    """
    eager = TranscriptStore(tmp_path / "eager")
    deferred = TranscriptStore(tmp_path / "deferred")

    def append(messages: list[BaseMessage], agent_id: str | None = None) -> None:
        eager.append_messages("thread", messages, agent_id=agent_id)
        deferred.defer_messages("thread", messages, agent_id=agent_id)

    def read_both(agent_id: str | None = None) -> str:
        assert deferred.revision("thread", agent_id=agent_id) == eager.revision(
            "thread", agent_id=agent_id
        )
        expected = eager.materialize("thread", agent_id=agent_id)
        actual = deferred.materialize("thread", agent_id=agent_id)
        assert actual.revision == expected.revision
        transcript = actual.path.read_text(encoding="utf-8")
        assert transcript == expected.path.read_text(encoding="utf-8")
        return transcript

    history: list[BaseMessage] = [
        HumanMessage(id="user-1", content="token OPENAI_API_KEY=placeholder"),
        AIMessage(id="assistant-1", content=[{"type": "text", "text": "reading"}]),
        ToolMessage(id="tool-1", content="file body", tool_call_id="call-1"),
        AIMessage(id="assistant-1", content="repeats an ID in one batch"),
        HumanMessage(id=None, content="has no ID"),
        AIMessage(id="", content="has an empty ID"),
        ToolMessage(id="", content="has an empty ID too", tool_call_id="call-2"),
        HumanMessage(
            id="context-1",
            content="hidden context",
            additional_kwargs={"lc_source": LOCAL_CONTEXT_MESSAGE_SOURCE},
        ),
        ChatMessage(id="other-1", role="other", content="has no transcript role"),
        HumanMessage(id="context-1", content="reuses the hidden context ID"),
        AIMessage(id="other-1", content="reuses the roleless ID"),
    ]
    append(history)
    resumed = read_both()
    assert "reuses the hidden context ID" in resumed
    assert "reuses the roleless ID" in resumed

    append([HumanMessage(id="user-2", content="next turn")])
    append(
        [
            AIMessage(id="assistant-2", content="streamed"),
            AIMessage(id="assistant-2", content="replayed"),
        ]
    )
    assert "streamed" in read_both()

    append([*history, HumanMessage(id="user-3", content="after a reload")])
    assert "after a reload" in read_both()

    append([AIMessage(id="sub-1", content="subagent")], agent_id="agent-1")
    assert "subagent" in read_both(agent_id="agent-1")


def test_eager_append_after_deferral_keeps_arrival_order(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path / "transcripts")
    store.defer_messages("thread", [HumanMessage(id="first", content="deferred")])
    store.append_messages("thread", [AIMessage(id="second", content="eager")])

    records = [
        json.loads(line)
        for line in store.materialize("thread").path.read_text().splitlines()
    ]

    assert [record["message_id"] for record in records] == ["first", "second"]
    assert [record["sequence"] for record in records] == [0, 1]


def test_deferral_does_not_retain_a_message_it_already_holds(tmp_path: Path) -> None:
    """Loading a thread again must not grow the deferred queue.

    A session with no hooks never projects the queue. A repeated history that
    stayed queued would thus stay in memory until the session ends.
    """
    store = TranscriptStore(tmp_path / "transcripts")
    store.defer_messages("thread", [HumanMessage(id="user-1", content="first load")])

    def load_again() -> weakref.ref[HumanMessage]:
        repeated = HumanMessage(id="user-1", content="loaded again")
        store.defer_messages("thread", [repeated])
        return weakref.ref(repeated)

    queued_twice = load_again()
    gc.collect()
    assert queued_twice() is None

    transcript = store.materialize("thread").path.read_text(encoding="utf-8")
    assert '"content":"first load"' in transcript

    queued_after_read = load_again()
    gc.collect()
    assert queued_after_read() is None


def test_runtime_stores_transcripts_outside_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    config_dir = tmp_path / "config"
    global_dir = tmp_path / "global-deepagents"
    workspace.mkdir()
    monkeypatch.setattr(
        "deepagents_code.hooks.runtime.DEFAULT_CONFIG_DIR",
        global_dir,
    )

    runtime = HooksRuntime.create(cwd=workspace, config_dir=config_dir)

    assert runtime.transcripts.root == (global_dir / "transcripts").resolve()
    assert not (workspace / ".deepagents").exists()
    assert not (config_dir / "transcripts").exists()


def test_hook_reads_the_same_transcript_with_or_without_deferral(
    tmp_path: Path,
) -> None:
    """A hook is handed the same transcript however its projection was timed.

    A runtime with a configured hook projects each message when it is appended.
    A runtime with none defers that work to the first read. Each prepared
    invocation stands for a hook event: the first one after a resume, then one
    that fires while a turn adds messages.
    """
    hooked = _runtime(tmp_path / "hooked", hooks=True)
    plain = _runtime(tmp_path / "plain", hooks=False)
    assert hooked.configured_events()
    assert not plain.configured_events()

    def hook_view(runtime: HooksRuntime) -> tuple[str, str, str, str | None]:
        prepared = runtime.prepare_invocation(_subagent_invocation(runtime))
        assert prepared.agent_transcript_path is not None
        return (
            prepared.transcript_path.read_text(encoding="utf-8"),
            prepared.transcript_revision,
            prepared.agent_transcript_path.read_text(encoding="utf-8"),
            prepared.agent_transcript_revision,
        )

    for runtime in (hooked, plain):
        runtime.append_messages(
            "thread",
            [
                HumanMessage(id="user-1", content="restored prompt"),
                AIMessage(id="assistant-1", content="restored answer"),
            ],
        )
    after_resume = hook_view(hooked)
    assert hook_view(plain) == after_resume
    assert '"content":"restored answer"' in after_resume[0]

    for runtime in (hooked, plain):
        recorder = TranscriptRecorder(runtime, "thread")
        recorder.append([HumanMessage(id="user-2", content="next prompt")])
        recorder.record(AIMessageChunk(id="c1", content="strea"), {}, main_agent=True)
        recorder.record(
            AIMessageChunk(id="c1", content="med", chunk_position="last"),
            {},
            main_agent=True,
        )
        recorder.record(
            AIMessage(id="sub-1", content="subagent answer"),
            {SUBAGENT_TRANSCRIPT_ID_METADATA_KEY: "agent-1"},
            main_agent=False,
        )
    during_turn = hook_view(hooked)
    assert hook_view(plain) == during_turn
    assert '"content":"streamed"' in during_turn[0]
    assert '"content":"subagent answer"' in during_turn[2]


def test_runtime_projects_on_append_only_when_a_hook_is_configured(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No hook means no reader, so an append must not do projection work.

    A message that cannot be serialized is the probe, because projecting it
    raises. With a hook, the append raises as it always did. Without one, the
    append returns, and the first read logs that message and keeps the others.
    """
    messages = [
        HumanMessage(id="first", content="first"),
        HumanMessage(id="bad", content=[{"type": "text", "blob": object()}]),
        HumanMessage(id="last", content="last"),
    ]

    hooked = _runtime(tmp_path / "hooked", hooks=True)
    with pytest.raises(ValueError, match="serialize"):
        hooked.append_messages("thread", messages)

    plain = _runtime(tmp_path / "plain", hooks=False)
    plain.append_messages("thread", messages)
    with caplog.at_level("WARNING"):
        main = _read_main(plain)

    assert "Skipping invalid deferred transcript message" in caplog.text
    assert '"content":"first"' in main
    assert '"content":"last"' in main

    # The skipped message recorded nothing, so its ID is still free.
    plain.append_messages("thread", [HumanMessage(id="bad", content="valid now")])
    assert '"content":"valid now"' in _read_main(plain)


def test_runtime_with_a_hook_records_a_message_as_it_was_appended(
    tmp_path: Path,
) -> None:
    """A later change to a message object must not reach a hook's transcript."""
    runtime = _runtime(tmp_path, hooks=True)
    message = HumanMessage(id="user-1", content="as appended")
    runtime.append_messages("thread", [message])
    message.content = "changed later"

    main = _read_main(runtime)

    assert '"content":"as appended"' in main
    assert "changed later" not in main


def test_runtime_append_reaches_a_store_subclass_without_a_hook(
    tmp_path: Path,
) -> None:
    """A store subclass that refuses an append also refuses it with no hook.

    Another package subclasses the store and overrides `append_messages` to
    refuse writes for an erased conversation. A runtime with no configured hook
    must not write around that check.
    """

    class _GuardedStore(TranscriptStore):
        def append_messages(
            self,
            thread_id: str,
            messages: Sequence[BaseMessage],
            *,
            agent_id: str | None = None,
        ) -> None:
            if thread_id == "erased":
                msg = "conversation has been deleted"
                raise OSError(msg)
            super().append_messages(thread_id, messages, agent_id=agent_id)

    plain = _runtime(tmp_path / "plain", hooks=False)
    runtime = dataclasses.replace(
        plain, transcripts=_GuardedStore(tmp_path / "guarded")
    )
    late = [HumanMessage(id="late", content="late")]

    with pytest.raises(OSError, match="deleted"):
        runtime.append_messages("erased", late)

    runtime.append_messages("kept", late)
    assert (
        '"content":"late"' in runtime.transcripts.materialize("kept").path.read_text()
    )


def test_attempt_discard_cleans_partial_chunks(tmp_path: Path) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.record(AIMessageChunk(id="c1", content="dangling"), {}, main_agent=True)

    assert recorder._chunks

    recorder.discard_attempt(agent_id=None, call_id="call-1", attempt=1)

    assert not recorder._chunks
    assert "dangling" not in _read_main(runtime)

    recorder.record(AIMessage(id="after", content="after"), {}, main_agent=True)
    main = _read_main(runtime)
    assert "dangling" not in main
    assert '"content":"after"' in main


def test_streamed_tool_call_chunks_merge_into_one_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, recorder = _recorder_runtime(tmp_path)
    append = Mock()
    monkeypatch.setattr(HooksRuntime, "append_messages", append)
    for index, args in enumerate(('{"file_path":', '"/x.py"}')):
        recorder.record(
            AIMessageChunk(
                id="c1",
                content="",
                tool_call_chunks=[
                    {
                        "name": "write_file" if index == 0 else None,
                        "id": "call-1" if index == 0 else None,
                        "args": args,
                        "index": 0,
                    }
                ],
                chunk_position="last" if index == 1 else None,
            ),
            {},
            main_agent=True,
        )

    append.assert_called_once()
    (message,) = append.call_args.args[1]
    assert message.tool_calls == [
        {
            "name": "write_file",
            "args": {"file_path": "/x.py"},
            "id": "call-1",
            "type": "tool_call",
        }
    ]


def test_attempt_last_chunk_not_materialized_until_complete(tmp_path: Path) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.record(AIMessageChunk(id="c1", content="hel"), {}, main_agent=True)
    recorder.record(
        AIMessageChunk(id="c1", content="lo", chunk_position="last"),
        {},
        main_agent=True,
    )

    assert not recorder._chunks
    assert "hello" not in _read_main(runtime)

    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=1)
    assert '"content":"hello"' in _read_main(runtime)


def test_attempt_lifecycle_duplicate_and_mismatch_are_idempotent(
    tmp_path: Path,
) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)

    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.discard_attempt(agent_id=None, call_id="call-1", attempt=1)

    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.record(AIMessage(id="m1", content="kept"), {}, main_agent=True)

    recorder.complete_attempt(agent_id=None, call_id="other-call", attempt=1)
    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=2)
    recorder.discard_attempt(agent_id="agent-1", call_id="call-1", attempt=1)
    assert recorder._attempts[None].staged
    assert "kept" not in _read_main(runtime)

    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=1)
    assert '"content":"kept"' in _read_main(runtime)

    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.discard_attempt(agent_id=None, call_id="call-1", attempt=1)
    assert not recorder._attempts


def test_attempt_records_without_lifecycle_keep_direct_append(
    tmp_path: Path,
) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.record(AIMessage(id="direct", content="direct"), {}, main_agent=True)
    recorder.record(
        AIMessage(id="sub-direct", content="sub direct"),
        {SUBAGENT_TRANSCRIPT_ID_METADATA_KEY: "agent-1"},
        main_agent=False,
    )

    assert '"content":"direct"' in _read_main(runtime)
    assert '"content":"sub direct"' in _read_agent(runtime, "agent-1")
    assert not recorder._attempts
    assert not recorder._chunks


def test_attempt_retry_discard_including_last_chunk(tmp_path: Path) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.record(AIMessageChunk(id="c1", content="hel"), {}, main_agent=True)
    recorder.record(
        AIMessageChunk(id="c1", content="lo", chunk_position="last"),
        {},
        main_agent=True,
    )
    recorder.record(AIMessage(id="final-1", content="whole"), {}, main_agent=True)

    recorder.discard_attempt(agent_id=None, call_id="call-1", attempt=1)

    main = _read_main(runtime)
    assert "hello" not in main
    assert "whole" not in main
    assert not recorder._attempts
    assert not recorder._chunks

    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=2)
    recorder.record(AIMessage(id="retry-1", content="retry ok"), {}, main_agent=True)
    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=2)

    assert '"content":"retry ok"' in _read_main(runtime)


def test_attempt_scope_stages_until_complete(tmp_path: Path) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.record(AIMessage(id="staged-1", content="staged one"), {}, main_agent=True)
    recorder.record(AIMessage(id="staged-2", content="staged two"), {}, main_agent=True)

    assert "staged one" not in _read_main(runtime)
    assert "staged two" not in _read_main(runtime)

    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=1)
    main = _read_main(runtime)

    assert '"content":"staged one"' in main
    assert '"content":"staged two"' in main


def test_attempt_scopes_are_isolated_per_agent(tmp_path: Path) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-m", attempt=1)
    recorder.start_attempt(agent_id="agent-1", call_id="call-a", attempt=1)
    recorder.record(AIMessage(id="m1", content="main staged"), {}, main_agent=True)
    recorder.record(
        AIMessage(id="a1", content="agent staged"),
        {SUBAGENT_TRANSCRIPT_ID_METADATA_KEY: "agent-1"},
        main_agent=False,
    )

    recorder.discard_attempt(agent_id="agent-1", call_id="call-a", attempt=1)

    agent = _read_agent(runtime, "agent-1")
    assert "agent staged" not in agent
    assert "main staged" not in _read_main(runtime)

    recorder.complete_attempt(agent_id=None, call_id="call-m", attempt=1)

    assert '"content":"main staged"' in _read_main(runtime)
    assert "agent staged" not in _read_agent(runtime, "agent-1")


def test_destructive_scope_replace_and_drop_are_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Losing staged records must never be silent.

    Both paths make the on-screen conversation and the persisted transcript
    diverge, and neither raises. A count in the log is the only way an operator
    can tell that a lifecycle event went missing.
    """
    _runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=0)
    recorder.record(AIMessage(id="a", content="staged"), {}, main_agent=True)

    with caplog.at_level("WARNING"):
        # A start for a different attempt, with no discard first.
        recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    assert "1 staged record(s)" in caplog.text

    recorder.record(AIMessage(id="b", content="staged too"), {}, main_agent=True)
    caplog.clear()
    with caplog.at_level("WARNING"):
        recorder.drop_uncommitted()
    assert "Dropping 1 staged transcript record(s)" in caplog.text


def test_drop_uncommitted_is_quiet_when_nothing_was_staged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Teardown on a clean run is a no-op, so it must not warn."""
    _runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=0)
    recorder.record(AIMessage(id="a", content="committed"), {}, main_agent=True)
    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=0)

    with caplog.at_level("WARNING"):
        recorder.drop_uncommitted()

    assert "Dropping" not in caplog.text


def test_start_attempt_replaces_scope_and_drop_uncommitted_clears_all(
    tmp_path: Path,
) -> None:
    runtime, recorder = _recorder_runtime(tmp_path)
    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=1)
    recorder.record(AIMessage(id="old", content="old staged"), {}, main_agent=True)
    recorder.record(AIMessageChunk(id="c1", content="old chunk"), {}, main_agent=True)

    recorder.start_attempt(agent_id=None, call_id="call-1", attempt=2)
    assert recorder._attempts[None].attempt == 2

    recorder.complete_attempt(agent_id=None, call_id="call-1", attempt=1)
    assert "old staged" not in _read_main(runtime)

    recorder.record(AIMessage(id="new", content="new staged"), {}, main_agent=True)
    recorder.drop_uncommitted()

    assert not recorder._attempts
    assert not recorder._chunks
    main = _read_main(runtime)
    assert "old staged" not in main
    assert "new staged" not in main

    recorder.record(AIMessage(id="later", content="later"), {}, main_agent=True)
    assert '"content":"later"' in _read_main(runtime)


def _read_agent(runtime: HooksRuntime, agent_id: str) -> str:
    return runtime.transcripts.materialize("thread", agent_id=agent_id).path.read_text()


def _read_main(runtime: HooksRuntime) -> str:
    return runtime.transcripts.materialize("thread").path.read_text()


def _recorder_runtime(tmp_path: Path) -> tuple[HooksRuntime, TranscriptRecorder]:
    runtime = HooksRuntime.create(
        cwd=tmp_path,
        config_dir=tmp_path / "config",
        transcript_root=tmp_path / "transcripts",
    )
    return runtime, TranscriptRecorder(runtime, "thread")


def _runtime(root: Path, *, hooks: bool) -> HooksRuntime:
    """Create a runtime with one configured `Stop` hook, or with no hook."""
    config_dir = root / "config"
    config_dir.mkdir(parents=True)
    if hooks:
        stop_hook = {"hooks": [{"type": "command", "command": "true"}]}
        (config_dir / "hooks.json").write_text(
            json.dumps({"hooks": {"Stop": [stop_hook]}}),
            encoding="utf-8",
        )
    return HooksRuntime.create(
        cwd=root,
        config_dir=config_dir,
        transcript_root=root / "transcripts",
    )


def _subagent_invocation(runtime: HooksRuntime) -> HookInvocation:
    """Build an invocation that needs the thread and one subagent transcript."""
    return HookInvocation(
        context=HookContext(
            thread_id="thread",
            cwd=runtime.cwd,
            approval_mode=ApprovalMode.MANUAL,
        ),
        event=SubagentStartEvent(
            event=HookEvent.SUBAGENT_START,
            agent=AgentIdentity(id="agent-1", name="researcher"),
        ),
    )
