"""Exercise private sessions through the regular graph, SQLite and LangSmith."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import tracing_context

from deepagents_talon.history.checkpoints import ConversationSaver
from deepagents_talon.interfaces import AgentRequest
from tests.archive_helpers import make_runtime
from tests.test_runtime import _RecordingToolModel
from tests.unit_tests.test_history_content import CountingEmbeddings, reopen
from tests.unit_tests.test_history_vectors import SCOPE, settled, vector_store
from tests.unit_tests.test_tool_approval_runtime import ToolModel, call

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path
    from typing import Any

    import pytest
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import BaseMessage
    from langchain_core.outputs import LLMResult

    from deepagents_talon.runtime import DeepAgentRuntime

PRIVATE = "talon-private:chat:1"
HISTORY = {"history_channel": "whatsapp", "history_chat": "one"}


@asynccontextmanager
async def running(
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    model: BaseChatModel,
    embeddings: CountingEmbeddings | None = None,
) -> AsyncGenerator[tuple[DeepAgentRuntime, ConversationSaver]]:
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", Mock(return_value=model)
    )
    async with (
        AsyncSqliteSaver.from_conn_string(str(home / "checkpoints.sqlite")) as checkpoints,
        vector_store("sqlite", home / "vectors.sqlite", embeddings) as store,
        reopen(home / "archive.sqlite", store) as archive,
    ):
        saver = ConversationSaver(checkpoints, archive=archive)
        runtime = make_runtime(saver, home)
        await runtime.start()
        try:
            yield runtime, saver
        finally:
            await runtime.stop()


async def test_private_session_reopens_outside_history_until_discarded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _RecordingToolModel(responses=["private-answer", "continued", "public-answer"])
    embeddings = CountingEmbeddings()
    async with running(tmp_path, monkeypatch, model, embeddings) as (runtime, saver):
        result = await runtime.invoke(AgentRequest(PRIVATE, "private-input", HISTORY))
        await runtime.record_delivered_reply(PRIVATE, "whatsapp", "one", result.text)
    async with running(tmp_path, monkeypatch, model, embeddings) as (runtime, saver):
        await runtime.invoke(AgentRequest(PRIVATE, "continue", HISTORY))
        assert "private-input" in str(model.seen[-1])
        assert "private-answer" in str(model.seen[-1])
        await runtime.invoke(AgentRequest("chat", "public-input", HISTORY))
        assert "private-input" not in str(model.seen[-1])
        assert await saver.archive.sessions(SCOPE) == ["chat"]
        await settled(saver.archive)
        assert embeddings.documents == ["public-input"]
        await runtime.discard_private(PRIVATE)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        assert await saver.aget_tuple({"configurable": {"thread_id": PRIVATE}}) is None
        assert await saver.aget_tuple({"configurable": {"thread_id": "chat"}}) is not None


async def test_retry_tool_approval_and_recovery_ignore_ambient_tracing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[BaseMessage] = []

    class RetryOnce(ToolModel):
        failed: bool = False

        async def agenerate(
            self, messages: list[list[BaseMessage]], *args: Any, **kwargs: Any
        ) -> LLMResult:
            if not self.failed:
                self.failed = True
                raise ConnectionError
            seen.extend(messages[0])
            return await super().agenerate(messages, *args, **kwargs)

    model = RetryOnce(
        responses=[
            call("list_conversations"),
            call("send_message", text="private-update"),
            AIMessage("done"),
            AIMessage("public-answer"),
        ]
    )
    client, approve = Mock(), AsyncMock(return_value="reject")
    monkeypatch.setenv("DEEPAGENTS_TALON_VERBOSITY", "3")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "key")
    monkeypatch.setattr("langsmith.run_trees.get_cached_client", lambda: client)
    async with running(tmp_path, monkeypatch, model) as (runtime, _):
        await runtime.record_delivered_reply("earlier", "whatsapp", "one", "ordinary")
        with (
            tracing_context(enabled=True, client=client),
            tracing_v2_enabled(client=client) as tracer,
            var_child_runnable_config.set({"callbacks": [tracer]}),
        ):
            result = await runtime.invoke(
                AgentRequest(PRIVATE, "private-input", HISTORY, approval_handler=approve)
            )
            assert result.text == "done"
            approve.assert_awaited_once()
            listing = next(m.text for m in seen if isinstance(m, ToolMessage))
            assert "earlier" in listing
            assert PRIVATE not in listing
            await runtime.recover_interrupted(PRIVATE)
            await asyncio.to_thread(wait_for_all_tracers)
            assert not client.create_run.called
            await runtime.invoke(AgentRequest("chat", "public-input", HISTORY))
            await asyncio.to_thread(wait_for_all_tracers)
            assert client.create_run.called
