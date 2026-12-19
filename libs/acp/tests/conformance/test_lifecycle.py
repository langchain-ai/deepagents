"""Conformance: `session/list`, `resume`, `close`, and `delete`, and what they allow meanwhile."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.schema import (
    ConfigOptionUpdate,
    SessionMode,
    SessionModeState,
    UserMessageChunk,
)
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from deepagents_acp.server import AgentServerACP, AgentSessionContext
from tests.conformance.harness import (
    Harness,
    RecordingClient,
    call,
    deep_agent,
    echo,
    reply,
    scripted_model,
)

_MODELS = [{"value": "a", "name": "A"}, {"value": "b", "name": "B"}]


class ReleasingServer(AgentServerACP):
    """Records each `session_closed` call."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.released: list[str] = []

    async def session_closed(self, session_id: str) -> None:
        self.released.append(session_id)


def _durable(checkpointer: MemorySaver, **options: Any) -> Harness:
    def build(_context: AgentSessionContext) -> Any:
        return deep_agent(scripted_model("ok", "ok", "ok"), checkpointer=checkpointer)

    return Harness.start(
        build,
        server_class=ReleasingServer,
        load_sessions=True,
        checkpointer=checkpointer,
        **options,
    )


async def _store_tui_thread(checkpointer: MemorySaver) -> None:
    """Write a thread another client made, which the server must not treat as a session."""
    await deep_agent(scripted_model("hi"), checkpointer=checkpointer).ainvoke(
        {"messages": [{"role": "user", "content": "tui"}]},
        {"configurable": {"thread_id": "tui-thread"}},
    )


async def test_list_shows_acp_sessions_for_the_cwd_and_each_one_loads() -> None:
    checkpointer = MemorySaver()
    first = _durable(checkpointer)
    here = await first.new_session(cwd="/repo")
    elsewhere = await first.new_session(cwd="/other")
    await _store_tui_thread(checkpointer)

    restarted = _durable(checkpointer)
    listed = await restarted.server.list_sessions(cwd="/repo/")

    assert [info.session_id for info in listed.sessions] == [here]
    everything = await restarted.server.list_sessions()
    assert {info.session_id for info in everything.sessions} == {here, elsewhere}
    for info in everything.sessions:
        await restarted.load_session(info.session_id, cwd=info.cwd)


async def test_resume_restores_without_replaying() -> None:
    checkpointer = MemorySaver()
    first = _durable(checkpointer)
    session_id = await first.new_session(cwd="/repo")
    await first.prompt(session_id, "Hello")

    restarted = _durable(checkpointer)
    await restarted.server.resume_session(session_id=session_id, cwd="/repo", mcp_servers=[])

    assert restarted.client.session_updates(session_id) == []
    assert (await restarted.prompt(session_id, "Again")).stop_reason == "end_turn"


async def test_delete_removes_acp_sessions_only() -> None:
    checkpointer = MemorySaver()
    harness = _durable(checkpointer)
    session_id = await harness.new_session(cwd="/repo")
    await _store_tui_thread(checkpointer)

    await harness.server.delete_session(session_id=session_id)
    with pytest.raises(RequestError):
        await harness.server.delete_session(session_id="tui-thread")

    assert (await harness.server.list_sessions()).sessions == []
    assert await checkpointer.aget_tuple({"configurable": {"thread_id": "tui-thread"}})


async def test_close_cancels_a_running_turn_and_releases_the_session() -> None:
    started = asyncio.Event()

    async def wait_forever(reason: str) -> str:
        """Block until cancelled."""
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    tool = StructuredTool.from_function(coroutine=wait_forever, name="wait_forever")
    model = scripted_model(reply("", call("wait_forever", {"reason": "test"})))
    checkpointer = MemorySaver()
    graph = deep_agent(model, tools=[tool], checkpointer=checkpointer)
    harness = Harness.start(
        lambda _context: graph,
        server_class=ReleasingServer,
        models=_MODELS,
        load_sessions=True,
        checkpointer=checkpointer,
    )
    server = harness.server
    session_id = await harness.new_session()

    turn = asyncio.create_task(harness.prompt(session_id, "Wait"))
    await asyncio.wait_for(started.wait(), timeout=5)
    await server.set_config_option(config_id="model", session_id=session_id, value="b")
    await server.close_session(session_id=session_id)

    assert (await asyncio.wait_for(turn, timeout=2)).stop_reason == "cancelled"
    assert server.released == [session_id]
    with pytest.raises(RequestError):
        await harness.prompt(session_id, "Again")
    resumed = await server.resume_session(session_id=session_id, cwd="/tmp", mcp_servers=[])
    assert [option.current_value for option in resumed.config_options or []] == ["b"]


async def test_close_lets_a_finished_turn_save_its_held_options() -> None:
    saving = asyncio.Event()
    release = asyncio.Event()

    class GatedSaver(MemorySaver):
        async def aput(self, config: Any, *args: Any, **kwargs: Any) -> Any:
            if config.get("metadata", {}).get("acp_model") == "b":
                saving.set()
                await release.wait()
            return await super().aput(config, *args, **kwargs)

    class SwitchingClient(RecordingClient):
        async def request_permission(self, session_id: str, *args: Any, **kwargs: Any) -> Any:
            await server.set_config_option(config_id="model", session_id=session_id, value="b")
            return await super().request_permission(session_id, *args, **kwargs)

    checkpointer = GatedSaver()
    model = scripted_model(reply("", call("echo", {"text": "hi"})), "Done")
    graph = deep_agent(model, tools=[echo], checkpointer=checkpointer, interrupt_on={"echo": True})
    harness = Harness.start(
        lambda _context: graph,
        client=SwitchingClient(permission_replies=["approve"]),
        models=_MODELS,
        load_sessions=True,
        checkpointer=checkpointer,
    )
    server = harness.server
    session_id = await harness.new_session()

    turn = asyncio.create_task(harness.prompt(session_id, "Echo hi"))
    await asyncio.wait_for(saving.wait(), timeout=5)
    closing = asyncio.create_task(server.close_session(session_id=session_id))
    await asyncio.sleep(0)
    assert not closing.done()
    release.set()
    await closing

    assert (await turn).stop_reason == "end_turn"
    resumed = await server.resume_session(session_id=session_id, cwd="/tmp", mcp_servers=[])
    assert [option.current_value for option in resumed.config_options or []] == ["b"]


async def test_close_waits_for_a_turn_that_ignores_cancel() -> None:
    started = asyncio.Event()
    ignored = asyncio.Event()
    stop = asyncio.Event()

    async def stubborn(reason: str) -> str:
        """Ignore the first cancellation."""
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            ignored.set()
            await stop.wait()
        return "late"

    tool = StructuredTool.from_function(coroutine=stubborn, name="stubborn")
    model = scripted_model(reply("", call("stubborn", {"reason": "x"})), "late reply")
    harness = Harness.start(deep_agent(model, tools=[tool]))
    session_id = await harness.new_session()
    turn = asyncio.create_task(harness.prompt(session_id, "go"))
    await asyncio.wait_for(started.wait(), timeout=5)

    closing = asyncio.create_task(harness.server.close_session(session_id=session_id))
    await asyncio.wait_for(ignored.wait(), timeout=5)
    with pytest.raises(RequestError):
        await harness.prompt(session_id, "hi")
    assert not closing.done()
    stop.set()
    await asyncio.wait_for(closing, timeout=5)

    assert turn.done()


async def test_aclose_closes_every_open_session() -> None:
    harness = _durable(MemorySaver())
    first = await harness.new_session()
    second = await harness.new_session()

    await harness.server.aclose()

    assert sorted(harness.server.released) == sorted([first, second])


async def test_reopening_an_open_session_is_refused_and_leaves_it_running() -> None:
    harness = _durable(MemorySaver())
    session_id = await harness.new_session()

    with pytest.raises(RequestError):
        await harness.server.resume_session(session_id=session_id, cwd="/tmp", mcp_servers=[])
    with pytest.raises(RequestError):
        await harness.load_session(session_id)

    assert (await harness.prompt(session_id, "hi")).stop_reason == "end_turn"
    assert harness.server.released == []


async def test_a_load_closed_mid_replay_fails_and_sends_nothing_more() -> None:
    replaying = asyncio.Event()
    release = asyncio.Event()

    class PausingClient(RecordingClient):
        pause = False

        async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
            if self.pause and isinstance(update, UserMessageChunk):
                self.pause = False
                replaying.set()
                await release.wait()
            await super().session_update(session_id, update, **kwargs)

    client = PausingClient()
    harness = _durable(MemorySaver(), client=client)
    session_id = await harness.new_session()
    await harness.prompt(session_id, "hi")
    await harness.server.close_session(session_id=session_id)
    sent_before = len(client.session_updates(session_id))

    client.pause = True
    load = asyncio.create_task(harness.load_session(session_id))
    await asyncio.wait_for(replaying.wait(), timeout=2)
    await harness.server.close_session(session_id=session_id)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await load

    assert client.session_updates(session_id)[sent_before:] == []
    with pytest.raises(RequestError):
        await harness.prompt(session_id, "hi")


async def test_a_failed_new_session_releases_it_and_leaves_nothing_saved() -> None:
    checkpointer = MemorySaver()

    def build(_context: AgentSessionContext) -> Any:
        msg = "graph construction failed"
        raise RuntimeError(msg)

    harness = Harness.start(
        build, server_class=ReleasingServer, load_sessions=True, checkpointer=checkpointer
    )

    with pytest.raises(RuntimeError):
        await harness.new_session()

    assert len(harness.server.released) == 1
    assert (await harness.server.list_sessions()).sessions == []


async def test_a_failed_load_releases_the_session() -> None:
    class FailingClient(RecordingClient):
        fail = False

        async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
            if self.fail and isinstance(update, UserMessageChunk):
                msg = "client went away mid-replay"
                raise ConnectionError(msg)
            await super().session_update(session_id, update, **kwargs)

    client = FailingClient()
    harness = _durable(MemorySaver(), client=client)
    session_id = await harness.new_session()
    await harness.prompt(session_id, "hi")
    await harness.server.close_session(session_id=session_id)

    client.fail = True
    with pytest.raises(ConnectionError):
        await harness.load_session(session_id)

    assert harness.server.released == [session_id, session_id]
    client.fail = False
    await harness.load_session(session_id)


async def test_a_saved_mode_no_longer_offered_falls_back_to_the_first_mode() -> None:
    checkpointer = MemorySaver()
    everything = SessionModeState(
        current_mode_id="auto",
        available_modes=[
            SessionMode(id="manual", name="Manual"),
            SessionMode(id="auto", name="Auto"),
            SessionMode(id="yolo", name="YOLO"),
        ],
    )
    without_yolo = SessionModeState(
        current_mode_id="auto", available_modes=everything.available_modes[:2]
    )
    first = _durable(checkpointer, modes=everything)
    session_id = await first.new_session()
    await first.server.set_session_mode(mode_id="yolo", session_id=session_id)

    restarted = _durable(checkpointer, modes=without_yolo)
    loaded = await restarted.server.load_session(cwd="/tmp", session_id=session_id, mcp_servers=[])

    assert loaded.modes is not None
    assert loaded.modes.current_mode_id == "manual"


_MODES = SessionModeState(
    current_mode_id="manual",
    available_modes=[SessionMode(id="manual", name="Manual"), SessionMode(id="auto", name="Auto")],
)


async def test_an_option_change_is_announced_to_the_client() -> None:
    harness = _durable(MemorySaver(), modes=_MODES)
    session_id = await harness.new_session()

    await harness.server.set_session_mode(mode_id="auto", session_id=session_id)

    [announced] = [
        update
        for update in harness.client.session_updates(session_id)
        if isinstance(update, ConfigOptionUpdate)
    ]
    [mode] = [option for option in announced.config_options if option.id == "mode"]
    assert mode.current_value == "auto"


async def test_a_slow_old_build_never_replaces_a_newer_choice() -> None:
    checkpointer = MemorySaver()
    auto_started = asyncio.Event()
    release_auto = asyncio.Event()
    built: list[str] = []

    async def build(context: AgentSessionContext) -> Any:
        if context.mode == "auto":
            auto_started.set()
            await release_auto.wait()
        built.append(context.mode)
        return deep_agent(scripted_model("ok"), checkpointer=checkpointer)

    harness = Harness.start(build, modes=_MODES, load_sessions=True, checkpointer=checkpointer)
    session_id = await harness.new_session()

    await harness.server.set_session_mode(mode_id="auto", session_id=session_id)
    turn = asyncio.create_task(harness.prompt(session_id, "hi"))
    await asyncio.wait_for(auto_started.wait(), timeout=2)
    await harness.server.set_session_mode(mode_id="manual", session_id=session_id)
    release_auto.set()
    await turn
    await harness.prompt(session_id, "hi")

    # The auto build finished after the switch, so it served its turn but wasn't kept.
    assert built[-2:] == ["auto", "manual"]


async def test_close_with_a_pending_mode_change_never_builds_the_new_agent() -> None:
    checkpointer = MemorySaver()
    started = asyncio.Event()

    async def wait_forever(reason: str) -> str:
        """Block until cancelled."""
        started.set()
        await asyncio.Event().wait()
        return "unreachable"

    tool = StructuredTool.from_function(coroutine=wait_forever, name="wait_forever")

    async def build(context: AgentSessionContext) -> Any:
        if context.mode == "auto":
            await asyncio.Event().wait()  # building the new mode's agent would hang close
        model = scripted_model(reply("", call("wait_forever", {"reason": "x"})))
        return deep_agent(model, tools=[tool], checkpointer=checkpointer)

    harness = Harness.start(build, modes=_MODES, load_sessions=True, checkpointer=checkpointer)
    session_id = await harness.new_session()
    turn = asyncio.create_task(harness.prompt(session_id, "go"))
    await asyncio.wait_for(started.wait(), timeout=5)
    await harness.server.set_session_mode(mode_id="auto", session_id=session_id)

    await asyncio.wait_for(harness.server.close_session(session_id=session_id), timeout=3)
    assert (await turn).stop_reason == "cancelled"


async def test_a_quick_disconnect_keeps_the_first_line_title() -> None:
    checkpointer = MemorySaver()
    titling = asyncio.Event()

    class Server(AgentServerACP):
        async def session_title(self, context: AgentSessionContext, messages: Any) -> str:
            titling.set()
            await asyncio.Event().wait()
            return "never"

    def build(_context: AgentSessionContext) -> Any:
        return deep_agent(scripted_model("ok"), checkpointer=checkpointer)

    harness = Harness.start(
        build, server_class=Server, load_sessions=True, checkpointer=checkpointer
    )
    session_id = await harness.new_session(cwd="/repo")
    await harness.prompt(session_id, "Rename the loader\nand its tests")
    await asyncio.wait_for(titling.wait(), timeout=2)
    await asyncio.wait_for(harness.server.aclose(), timeout=2)

    listed = await _durable(checkpointer).server.list_sessions(cwd="/repo")
    assert [info.title for info in listed.sessions] == ["Rename the loader"]


async def test_delete_claims_the_thread_like_an_open_does() -> None:
    checkpointer = MemorySaver()
    held_elsewhere: set[str] = set()

    class Server(AgentServerACP):
        def _session_config(self, session_id: str) -> Any:
            if session_id in held_elsewhere:
                raise RequestError.invalid_request({"message": "open elsewhere"})
            return super()._session_config(session_id)

    def build(_context: AgentSessionContext) -> Any:
        return deep_agent(scripted_model("ok"), checkpointer=checkpointer)

    harness = Harness.start(
        build, server_class=Server, load_sessions=True, checkpointer=checkpointer
    )
    session_id = await harness.new_session()
    await harness.server.close_session(session_id=session_id)

    held_elsewhere.add(session_id)
    with pytest.raises(RequestError):
        await harness.server.delete_session(session_id=session_id)

    listed = await harness.server.list_sessions()
    assert [info.session_id for info in listed.sessions] == [session_id]
