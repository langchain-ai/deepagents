"""TB-11: production lease and manager against synthetic headed Chrome windows."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from anyio import Path as AsyncPath
from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import PrivateAttr

from deepagents_talon.browser_config import BrowserConfig
from deepagents_talon.browser_local import LocalBrowserProvider
from deepagents_talon.browser_sessions import BrowserSessionManager
from deepagents_talon.browser_tools import BrowserInvocation, browser_scope, browser_snapshot
from deepagents_talon.channels.base import ChannelExposure, ExposureMode
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentResult, ChannelMessage
from deepagents_talon.questions import Question, QuestionOption
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel
from tests.integration_tests.test_browser_trial_chrome import _fixture, _HeldPage
from tests.unit_tests.test_planner_handoff import _ScriptedChatModel

pytestmark = pytest.mark.skipif(
    not os.environ.get("TB11_CHROME"), reason="needs isolated headed Chrome"
)


async def _assert_sandbox(lease):
    processes = (await lease._command("SystemInfo.getProcessInfo"))["processInfo"]
    renderers = [process["id"] for process in processes if process["type"] == "renderer"]
    assert renderers
    for pid in renderers:
        status = await AsyncPath(f"/proc/{pid}/status").read_text()
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        assert fields["NoNewPrivs"].strip() == "1"
        assert fields["Seccomp"].strip() == "2"


@asynccontextmanager
async def _manager(tmp_path, *, handoff=5, download_volume=None):
    assert os.getuid() != 0
    assert os.environ.get("DISPLAY")
    owner = object()
    provider = LocalBrowserProvider(
        tmp_path, executable=os.environ["TB11_CHROME"], download_volume=download_volume
    )
    leases = []
    start = provider.start

    async def remember(*, persistent):
        lease = await start(persistent=persistent)
        leases.append(lease)
        await _assert_sandbox(lease)
        return lease

    provider.start = remember
    time = [0]
    manager = BrowserSessionManager(
        config=BrowserConfig("local", 900, handoff),
        provider=provider,
        owner=owner,
        clock=lambda: time[0],
    )
    try:
        yield manager, owner, time, leases
    finally:
        assert await manager.restart(owner)
        assert all(lease.process.returncode is not None for lease in leases)
        assert all(not lease.profile.exists() for lease in leases if not lease.persistent)


def _activity(*, main=0, public=0, windows=0, idle="n/a", controller="none"):
    return (
        f"Live instances: Main {main}, Public {public}. Conversation windows: {windows} (Main). "
        f"Remaining idle: {idle}. Pending job handoffs: 0. Main controller: {controller}."
    )


class _HostControls:
    def __init__(self, host, channel) -> None:
        self.host = host
        self.channel = channel

    def binding(self, chat):
        root = self.host._conversation_root(self.channel.provider, chat)
        return f"chat:{self.host._agent_conversation_id(root)}"

    async def send(self, chat, text, *, sender="owner", channel=None, metadata=None):
        channel = self.channel if channel is None else channel
        await self.host.receive_message(
            channel, ChannelMessage(chat, text, sender, metadata=metadata or {})
        )
        assert channel.sent[-1][0] == chat
        return channel.sent[-1][1]

    async def assert_redacted_agent_status(
        self, chat, *redacted: str, public=0, idle="1s", slash_only=False
    ):
        for text in ("/browser status",) if slash_only else ("/browser status", "Browser status."):
            reply = await self.send(chat, text)
            assert reply.endswith(
                _activity(main=1, public=public, windows=1, idle=idle, controller="Talon")
            )
            assert all(value not in reply for value in redacted)


def _channel(provider="test"):
    channel = RecordingChannel(provider)
    channel.config = SimpleNamespace(
        exposure=ChannelExposure(
            mode=ExposureMode.OPEN, operator_ids=frozenset({"owner", "other-operator"})
        )
    )
    return channel


@asynccontextmanager
async def _host(tmp_path, monkeypatch, manager, owner, *, model=None):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    (config.ensure_home() / "browser.json").write_text(json.dumps(asdict(manager._config)))
    scripted = model if model is not None else _ScriptedChatModel(responses=[])
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", Mock(return_value=scripted)
    )
    runtime = DeepAgentRuntime(
        model="synthetic:model",
        assistant_dir=config.home,
        env={},
        include_web_tools=False,
        browser=(manager, owner),
    )
    channel = _channel()
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:
        yield _HostControls(host, channel)
        if model is None:
            assert not scripted.model_messages
    finally:
        await host.stop()


async def _open(manager, name, origin, public_task=None):
    session = await manager.acquire(conversation=name, public_task=public_task)
    assert session is not None
    bound = manager._bindings[session].page
    assert await bound.page.goto(f"{origin}/{name}") is not None
    await bound.page.locator("#change").inner_text()
    return session, bound


async def _snapshot(manager, owner, name):
    access = BrowserInvocation(manager, owner, name, interactive=lambda: True)
    node = StateGraph(MessagesState).add_node("tools", ToolNode([browser_snapshot]))
    graph = node.add_edge(START, "tools").compile()
    async with browser_scope(access):
        result = await graph.ainvoke(
            {
                "messages": [
                    AIMessage(
                        "",
                        tool_calls=[
                            {
                                "name": "browser_snapshot",
                                "id": "sample",
                                "args": {},
                            }
                        ],
                    )
                ]
            }
        )
    return result["messages"][-1].content


async def _x(*args: str) -> str:
    proc = await asyncio.create_subprocess_exec("xdotool", *args, stdout=asyncio.subprocess.PIPE)
    stdout, _ = await asyncio.wait_for(proc.communicate(), 3)
    assert proc.returncode == 0
    return stdout.decode().strip()


async def test_t05_headed_exact_binding_show_focus_input_not_ownership(tmp_path):
    async with _fixture() as (origin, *_), _manager(tmp_path) as (manager, owner, _, leases):
        assert manager.status("A") == _activity()
        assert not leases
        assert not (tmp_path / "browser-profiles").exists()
        a, page_a = await _open(manager, "A", origin)
        await page_a.page.evaluate("document.title = 'TB11 Main'")
        first = await _x("search", "--sync", "--onlyvisible", "--name", "^TB11 Main")
        await _x("windowfocus", "--sync", first)
        b, page_b = await _open(manager, "B", origin)
        main = leases[0]
        assert page_a.window_id != page_b.window_id
        assert await _x("getwindowfocus") == first
        assert "--headless" not in await AsyncPath(f"/proc/{main.process.pid}/cmdline").read_text()
        assert await manager.show(owner, a) == "ok"
        assert manager.status("A") == _activity(main=1, windows=1, idle="900s", controller="Talon")
        assert not await manager.return_verified(owner, a)
        assert await _snapshot(manager, owner, "A") == "ok"
        assert manager.take_observation(a) is None
        assert await manager.suspend(owner, a)
        await page_b.page.evaluate("document.title = 'TB11 sibling'")
        window = await _x("search", "--sync", "--onlyvisible", "--name", "^TB11 sibling")
        await _x("windowfocus", "--sync", window)
        assert await _x("getwindowfocus") == window
        await page_b.page.evaluate("document.querySelector('#change').focus()")
        await _x("key", "Return")
        await page_b.page.wait_for_function("document.querySelector('#state').textContent === 'B'")
        assert manager.status("A") == _activity(
            main=1, windows=1, idle="held (human)", controller="owner"
        )
        assert await manager.show(owner, b) == "blocked"
        assert await manager.call(b, "text") == "blocked"
        assert not await manager.return_verified(owner, b)
        assert await manager.return_verified(owner, a)


async def test_tb06_t05_busy_owner_routes_are_redacted_bound_and_do_not_transfer(
    tmp_path, monkeypatch
):
    async with (
        _fixture() as (origin, *_),
        _manager(tmp_path) as (manager, owner, time, leases),
        _host(tmp_path, monkeypatch, manager, owner) as controls,
    ):
        host, channel = controls.host, controls.channel
        reply = await controls.send("A", "/browser status")
        assert reply.endswith(_activity())
        assert await controls.send("A", "show the browser") == "Main window: not bound."
        assert not leases
        assert not (tmp_path / "browser-profiles").exists()
        await controls.send("A", "/new")
        name = controls.binding("A")
        a, page_a = await _open(manager, name, origin)
        b, page_b = await _open(manager, controls.binding("B"), origin)
        started = asyncio.Event()
        requests = []
        question = Question(
            header="Synthetic choice",
            question="Which sample?",
            options=[QuestionOption(label=label) for label in ("First", "Second")],
        )

        async def invoke(request):
            requests.append(request)
            started.set()
            answers = await request.question_handler([question])
            assert answers[0].selected == ("First",)
            return AgentResult("synthetic complete")

        monkeypatch.setattr(host.agent, "invoke", invoke)
        await host.receive_message(channel, ChannelMessage("A", "working", "owner"))
        await asyncio.wait_for(started.wait(), 2)
        assert requests[0].browser_actor == "owner"
        thread = requests[0].conversation_id
        task = host._tasks[thread]
        pending = host._pending_questions[thread]
        root = host._conversation_root(channel.provider, "A")
        time[0] = 899
        before = manager._bindings[a].touched
        async with host._conversation_lock(root), host._history_lock(host._history_roots[root]):
            async with asyncio.timeout(3):
                await controls.assert_redacted_agent_status(
                    "A", origin, str(tmp_path), page_a.page_id, thread, slash_only=True
                )
                assert manager._bindings[a].touched == before
                assert (
                    await controls.send("A", "/browser show")
                    == "Main window shown; command control unchanged."
                )
        assert await controls.send("B", "close the browser") == "Main window closed."
        targets = (await leases[0]._command("Target.getTargets"))["targetInfos"]
        assert page_b.page_id not in {item["targetId"] for item in targets}
        assert page_a.page_id in {item["targetId"] for item in targets}
        assert await manager.call(b, "text") == "blocked"
        assert (await controls.send("A", "/browser status")).endswith(
            _activity(main=1, windows=1, idle="900s", controller="Talon")
        )
        assert await controls.send("A", "/browser resume") == "Main browser control blocked."
        assert (await controls.send("A", "/browser status", channel=_channel("other"))).endswith(
            _activity(main=1, controller="Talon")
        )
        assert len(requests) == 1
        assert task is host._tasks[thread]
        assert not task.done()
        assert host._pending_questions[thread] is pending
        assert not pending.future.done()
        await host.receive_message(channel, ChannelMessage("A", "1", "owner"))
        await asyncio.wait_for(task, 2)
        assert channel.sent[-1] == ("A", "synthetic complete")


class _HeldModel(_ScriptedChatModel):
    _entered: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _release: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs: object):
        reply = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        self._entered.set()
        await self._release.wait()
        return reply


@asynccontextmanager
async def _busy_model(controls, model):
    host, channel = controls.host, controls.channel
    await host.receive_message(channel, ChannelMessage("A", "synthetic work", "owner"))
    thread = controls.binding("A").removeprefix("chat:")
    task = host._tasks[thread]
    try:
        await asyncio.wait_for(model._entered.wait(), 3)
        yield task
        assert host._tasks[thread] is task
        assert not task.done()
        assert len(model.model_messages) == 1
    finally:
        model._release.set()
        await asyncio.wait_for(task, 3)
    assert channel.sent[-1] == ("A", "synthetic complete")


async def _assert_busy_status(send, *, handoff, idle, controller):
    reply = await send("A", "status", "browser status")
    assert reply == (
        "Browser: local prerequisites found (not launched by status). "
        f"Idle timeout: 900s; handoff timeout: {handoff}s. "
        + _activity(main=1, public=1, windows=1, idle=idle, controller=controller)
    )


async def _assert_drained_return(send, manager, owner, sessions, page_b):
    a, b, public = sessions
    blocked = "Main browser control blocked."
    assert await send("B", "show", "show the browser") == blocked
    assert await send("B", "close", "close the browser") == blocked
    assert (
        await send("A", "resume", "give control back to Talon", sender="other-operator") == blocked
    )
    assert await send("B", "resume", "resume the browser") == blocked
    assert not await manager.return_verified(owner, a, actor="owner")
    assert (await send("A", "status", "browser status")).endswith(
        _activity(main=1, public=1, windows=1, idle="held (human)", controller="owner")
    )
    assert await manager.call(public, "text") == "ok"
    assert await send("A", "resume", "give control back to Talon") == (
        "Talon has control; each Main window needs a fresh observation."
    )
    assert await manager.call(a, "click") == await manager.call(b, "click") == "blocked"
    assert await manager.call(a, "text") == "ok"
    assert await manager.call(b, "click") == "blocked"
    assert await manager.call(b, "text") == "ok"
    assert await manager.call(b, "click") == "ok"
    assert await page_b.page.evaluate("document.body.dataset.clicks ?? null") == "1"
    assert await send("B", "close", "close the browser") == "Main window closed."
    assert await manager.call(b, "text") == "blocked"
    assert (await send("A", "status", "browser status")).endswith(
        _activity(main=1, public=1, windows=1, idle="900s", controller="Talon")
    )


@pytest.mark.parametrize(
    ("slash", "uncertain"),
    [
        pytest.param(True, False, id="slash"),
        pytest.param(False, False, id="natural"),
        pytest.param(False, True, id="unconfirmed"),
    ],
)
async def test_tb06_t05_t06_busy_model_sibling_drain_and_independent_public(
    tmp_path, monkeypatch, slash, uncertain
):
    release_sdk = asyncio.Event()
    handoff = 1 if uncertain else 5
    model = _HeldModel(responses=[AIMessage(content="synthetic complete")])
    monkeypatch.setattr(
        "deepagents_talon.browser_config._chrome_executable", lambda: os.environ["TB11_CHROME"]
    )
    async with (
        _fixture(release_sdk) as (origin, *_),
        _manager(tmp_path, handoff=handoff) as (manager, owner, time, _),
        _host(tmp_path, monkeypatch, manager, owner, model=model) as controls,
    ):
        a_name, b_name = controls.binding("A"), controls.binding("B")
        a, _ = await _open(manager, a_name, origin)
        b, page_b = await _open(manager, b_name, origin)
        public, _ = await _open(manager, "P", origin, public_task="disposable")
        held = _HeldPage(page_b.page)
        profile = manager._bindings[b].profile
        profile.gate._windows[b_name].page = held

        async def send(chat, action, natural, *, sender="owner"):
            return await controls.send(
                chat, f"/browser {action}" if slash else natural, sender=sender
            )

        async with _busy_model(controls, model) as turn:
            assert await manager.call(a, "text") == "ok"
            batch = asyncio.create_task(
                manager.run(b, ("text", "click"), can_continue=lambda: True)
            )
            await asyncio.wait_for(held.read.wait(), 2)
            time[0] = 883.1
            await _assert_busy_status(send, handoff=handoff, idle="17s", controller="Talon")
            assert manager._bindings[a].touched == 0
            assert (
                await send("A", "show", "show the browser")
                == "Main window shown; command control unchanged."
            )
            assert await send("B", "close", "close the browser") == "Main browser control blocked."
            queued = asyncio.create_task(manager.call(b, "text"))
            await asyncio.sleep(0)
            pause = asyncio.create_task(send("A", "pause", "take over the browser"))
            await asyncio.sleep(0)
            time[0] = 1800
            await _assert_busy_status(
                send, handoff=handoff, idle="held (draining)", controller="draining"
            )
            assert await manager.call(a, "click") == "blocked"
            assert await manager.call(public, "text") == "ok"
            assert manager.take_observation(public).startswith("P\n")
            assert not batch.done()
            assert not turn.done()
            if uncertain:
                assert await pause == "Main takeover not confirmed."
            release_sdk.set()
            assert await batch == await queued == "blocked"
            assert held.read_returned.is_set()
            assert not await page_b.page.evaluate("document.body.dataset.clicks ?? null")
            assert manager.take_observation(a) is manager.take_observation(b) is None
            if uncertain:
                await _assert_busy_status(
                    send, handoff=handoff, idle="held (unconfirmed)", controller="unconfirmed"
                )
                assert (
                    await send("A", "resume", "resume the browser")
                    == "Main browser control blocked."
                )
                assert await controls.send("A", "/browser pause") == "Main takeover not confirmed."
                assert await manager.call(a, "text") == "blocked"
            else:
                assert await pause == "Main Talon commands drained; you have control."
                await _assert_drained_return(send, manager, owner, (a, b, public), page_b)
            assert await manager.call(public, "text") == "ok"


async def test_t07_close_is_sibling_safe_and_lost_handoff_does_not_rebind(tmp_path):
    async with _fixture() as (origin, *_), _manager(tmp_path) as (manager, owner, _, leases):
        a, page_a = await _open(manager, "A", origin)
        b, page_b = await _open(manager, "B", origin)
        main = leases[0]
        assert await manager.release(owner, a)
        assert await manager.call(a, "text") == "blocked"
        assert await manager.call(b, "text") == "ok"
        target_ids = {
            i["targetId"] for i in (await main._command("Target.getTargets"))["targetInfos"]
        }
        assert page_a.page_id not in target_ids
        assert page_b.page_id in target_ids
        assert await manager.suspend(owner, b)
        await page_b.page.close()
        async with asyncio.timeout(3):
            while not manager.window_unavailable(b):  # noqa: ASYNC110
                await asyncio.sleep(0.02)
        assert manager.status("B") == _activity(
            main=1, idle="n/a (window lost or unconfirmed)", controller="owner"
        )
        assert origin not in manager.status("B")
        assert page_b.page_id not in manager.status("B")
        assert not await manager.return_verified(owner, b)
        assert await manager.call(b, "text") == "lost"
        assert await manager.acquire(conversation="B") is None


async def _assert_status_auth_denied(controls, manager, monkeypatch):
    with monkeypatch.context() as mp:
        read_status = Mock(side_effect=AssertionError("Unauthorized status reached the manager"))
        mp.setattr(manager, "status", read_status)
        assert await controls.send("A", "/browser status", sender="visitor") == (
            "Browser controls are available only to the owner."
        )
        read_status.assert_not_called()


async def test_tb06_t13_scripted_status_does_not_delay_idle_stop_or_restore_tabs(
    tmp_path, monkeypatch
):
    async with (
        _fixture() as (origin, *_),
        _manager(tmp_path) as (manager, owner, time, leases),
        _host(tmp_path, monkeypatch, manager, owner) as controls,
    ):
        name = controls.binding("A")
        a, page_a = await _open(manager, name, origin)
        p, page_p = await _open(manager, "P", origin, public_task="one")
        for session in (a, p):
            assert await manager.call(session, "text") == "ok"
            assert await manager.call(session, "click") == "ok"
        main, public = leases
        time[0] = 899
        assert await manager.collect_idle(owner) == 0
        touched = manager._bindings[a].touched
        cdp = Mock(side_effect=AssertionError("status must not query Chrome"))
        with monkeypatch.context() as mp:
            for lease in leases:
                mp.setattr(lease, "_command", cdp)
                mp.setattr(lease, "verify_window", cdp)
            await controls.assert_redacted_agent_status(
                "A", name, origin, page_a.page_id, str(main.profile), public=1
            )
            assert (await controls.send("other", "browser status")).endswith(
                _activity(main=1, public=1, controller="Talon")
            )
            time[0] = 899.75
            await controls.assert_redacted_agent_status("A", public=1)
            time[0] = 900
            await controls.assert_redacted_agent_status("A", public=1, idle="0s")
        cdp.assert_not_called()
        assert manager._bindings[a].touched == touched == 0
        assert await manager.collect_idle(owner) == 2
        assert main.process.returncode is not None
        assert public.process.returncode is not None
        assert main.profile.exists()
        assert not public.profile.exists()
        assert await manager.call(a, "text") == await manager.call(p, "text") == "blocked"
        assert (await controls.send("A", "browser status")).endswith(_activity())
        assert await controls.send("A", "/browser show") == "Main window: not bound."
        assert len(leases) == 2
        assert await manager.acquire(conversation=name) is not None
        a2 = manager.main_binding(owner, name)
        page_a2 = manager._bindings[a2].page
        urls = [i["url"] for i in (await leases[2]._command("Target.getTargets"))["targetInfos"]]
        assert all(not url.startswith(origin) for url in urls)
        await page_a2.page.goto(f"{origin}/A2")
        p2, page_p2 = await _open(manager, "P2", origin, public_task="two")
        assert a2 is not a
        assert p2 is not p
        assert page_a2.page_id != page_a.page_id
        assert page_p2.page_id != page_p.page_id
        assert await page_a2.page.locator("#state").inner_text() == name
        assert await page_p2.page.locator("#state").inner_text() == "empty"
        await controls.send("A", "/new")
        assert controls.binding("A") != name
        assert manager.main_binding(owner, name) is a2
        assert (await controls.send("A", "/browser status")).endswith(
            _activity(main=1, public=1, controller="Talon")
        )
        await _assert_status_auth_denied(controls, manager, monkeypatch)


async def test_tb06_t09_restart_invalidates_a_pending_return_and_stale_controls(
    tmp_path, monkeypatch
):
    async with (
        _fixture() as (origin, *_),
        _manager(tmp_path) as (manager, owner, _, leases),
        _host(tmp_path, monkeypatch, manager, owner) as controls,
    ):
        name = controls.binding("A")
        a, page_a = await _open(manager, name, origin)
        main = leases[0]
        assert (
            await controls.send("A", "/browser pause")
            == "Main Talon commands drained; you have control."
        )
        entered, release = asyncio.Event(), asyncio.Event()
        verify = main.verify_window

        async def hold(page):
            confirmed = await verify(page)
            assert confirmed
            assert page is page_a
            entered.set()
            await release.wait()
            return confirmed

        monkeypatch.setattr(main, "verify_window", hold)
        resume = asyncio.create_task(controls.send("A", "resume the browser"))
        await asyncio.wait_for(entered.wait(), 3)
        restart = asyncio.create_task(manager.restart(owner))
        await asyncio.sleep(0)
        assert not restart.done()
        assert manager.main_binding(owner, name) is None
        release.set()
        assert await resume == "Main browser control blocked."
        assert await restart
        assert main.process.returncode is not None
        assert await manager.call(a, "text") == "blocked"
        for text in ("/browser show", "pause the browser", "/browser resume", "close the browser"):
            assert await controls.send("A", text) == "Main window: not bound."
        assert len(leases) == 1
        a2, _ = await _open(manager, name, origin)
        assert a2 is not a
        assert await controls.send("A", "/browser resume") == "Main browser control blocked."
        assert await manager.call(a2, "text") == "ok"


async def _download_event(lease, page, selector, *, before_cancel=None):
    events = asyncio.Queue()
    seen = lease._download_event

    async def observe(method, info):
        await seen(method, info)
        if method == "Browser.downloadProgress":
            events.put_nowait(info)

    lease._download_event = observe
    try:
        await page.page.locator(selector).click()
        high_water = 0
        async with asyncio.timeout(6):
            while True:
                info = await events.get()
                if info["state"] != "inProgress":
                    return info["state"], high_water
                partial = lease._downloads.incoming / f"{info['guid']}.crdownload"
                try:
                    size = partial.stat().st_size
                except FileNotFoundError:
                    continue
                high_water = max(high_water, size)
                if before_cancel is not None:
                    await before_cancel()
                    await lease._cancel_download(info["guid"])
                    before_cancel = None
    finally:
        lease._download_event = seen


async def test_tb12_partial_disappears_before_stat_but_completion_is_observed(
    tmp_path, monkeypatch
):
    guid = "00000000-0000-0000-0000-000000000001"
    partial = tmp_path / f"{guid}.crdownload"
    await AsyncPath(partial).write_bytes(b"synthetic")
    stat = Path.stat
    removed = False

    def stat_after_rename(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        nonlocal removed
        if path == partial:
            path.rename(path.with_suffix(""))
            removed = True
        return stat(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "stat", stat_after_rename)
    handler = AsyncMock()
    lease = SimpleNamespace(
        _download_event=handler,
        _downloads=SimpleNamespace(incoming=tmp_path),
        _cancel_download=AsyncMock(),
    )

    async def click():
        for state in ("inProgress", "completed"):
            await lease._download_event("Browser.downloadProgress", {"guid": guid, "state": state})

    page = SimpleNamespace(
        page=SimpleNamespace(locator=Mock(return_value=SimpleNamespace(click=click)))
    )
    before_cancel = AsyncMock()
    assert await _download_event(lease, page, "#download", before_cancel=before_cancel) == (
        "completed",
        0,
    )
    assert removed
    assert await AsyncPath(tmp_path / guid).read_bytes() == b"synthetic"
    assert lease._download_event is handler
    before_cancel.assert_not_awaited()
    lease._cancel_download.assert_not_awaited()


@pytest.mark.parametrize("public_task", [None, "public"])
async def test_t11_production_denies_downloads_without_a_volume(tmp_path, public_task):
    requested = asyncio.get_running_loop().create_future()

    async def attachment(reader, writer):
        if requested.done():
            writer.close()
            await writer.wait_closed()
        else:
            requested.set_result((reader, writer))

    async with (
        _fixture() as (origin, *_),
        _manager(tmp_path) as (manager, _, _, _),
        await asyncio.start_server(attachment, "127.0.0.1", 0) as server,
    ):
        _, page = await _open(manager, "chat:download", origin, public_task=public_task)
        port = server.sockets[0].getsockname()[1]
        await page.page.evaluate(
            f"document.querySelector('#download').href = 'http://127.0.0.1:{port}/trial.txt'"
        )
        await page.page.locator("#download").click()
        async with asyncio.timeout(5):
            reader, writer = await requested
            try:
                assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"GET /trial.txt ")
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\n"
                    b"Content-Disposition: attachment; filename=trial.txt\r\n"
                    b"Content-Length: 262144\r\n\r\n" + b"x" * 16384
                )
                await writer.drain()
                assert await reader.read(1) == b""
                assert not list(tmp_path.rglob("trial.txt*"))
            finally:
                writer.close()
                await writer.wait_closed()


async def test_t11_production_downloads_are_bounded_and_scoped(tmp_path, monkeypatch):
    volume = Path(os.environ["TB09_VOLUME"])
    async with (
        _fixture() as (origin, _, _, _),
        _manager(tmp_path, download_volume=volume) as (manager, owner, _, leases),
        _host(tmp_path, monkeypatch, manager, owner) as chat,
    ):
        assert await chat.send("first", "/browser downloads") == "No completed local downloads."
        _, first = await _open(manager, chat.binding("first"), origin)
        second_session, second = await _open(manager, chat.binding("second"), origin)
        lease = leases[0]
        assert (await _download_event(lease, first, "#download"))[0] == "completed"
        assert (await _download_event(lease, first, "#duplicate"))[0] == "completed"
        assert await chat.send("second", "/browser downloads") == "No completed local downloads."
        first_files = tuple(
            map(Path, (await chat.send("first", "/browser downloads")).splitlines())
        )
        assert {path.name: path.read_bytes() for path in first_files} == {
            "trial.txt": b"synthetic-download",
            "trial-1.txt": b"duplicate-content",
        }
        assert await chat.send("first", "/browser downloads", sender="visitor") == (
            "Browser controls are available only to the owner."
        )
        assert (await _download_event(lease, second, "#duplicate"))[0] == "completed"
        second_path = Path(await chat.send("second", "/browser downloads"))
        assert second_path.parent != first_files[0].parent
        assert await AsyncPath(second_path).read_bytes() == b"duplicate-content"

        await _assert_t11_external_tasks_have_no_implicit_transfer(
            manager, owner, leases, chat, origin
        )

        async def assert_t11_partial_path_is_not_reported():
            assert await chat.send("second", "/browser downloads") == str(second_path)

        state, high_water = await _download_event(
            lease, second, "#interrupt", before_cancel=assert_t11_partial_path_is_not_reported
        )
        assert state == "canceled"
        assert high_water > 0
        assert not list(lease._downloads.incoming.iterdir())
        cancel = AsyncMock(wraps=lease._cancel_download)
        lease._cancel_download = cancel
        state, high_water = await _download_event(lease, second, "#quota")
        assert state == "canceled"
        assert 0 < high_water <= 65536
        cancel.assert_not_awaited()
        assert not list(lease._downloads.incoming.iterdir())
        assert await chat.send("second", "/browser downloads") == str(second_path)
        assert (await second.page.url()).startswith(origin)
        assert await manager.release(owner, second_session)
        assert await chat.send("second", "/browser downloads") == str(second_path)
    assert not [item async for item in AsyncPath(volume).glob("lease-*")]


async def _assert_t11_external_tasks_have_no_implicit_transfer(
    manager, owner, leases, chat, origin: str
) -> None:
    main_listing = await chat.send("first", "/browser downloads")
    public_files = []
    for scope, selector, payload in (
        ("pub-one", "#download", b"synthetic-download"),
        ("pub-two", "#duplicate", b"duplicate-content"),
    ):
        session, page = await _open(manager, chat.binding("first"), origin, public_task=scope)
        public = leases[-1]
        assert (await _download_event(public, page, selector))[0] == "completed"
        [result] = public._stage.glob("public/*/*")
        assert result.read_bytes() == payload
        public_files.append((scope, result, payload))
        assert manager.retrieved_downloads(owner, scope) == ()
        assert await manager.call(session, "page_upload") == "denied"
        assert await manager.call(session, "locator_upload") == "denied"
        assert await page.page.evaluate('document.querySelector("#upload").files.length') == 0

    assert len({result.parent for _, result, _ in public_files}) == 2
    assert await chat.send("first", "/browser downloads") == main_listing
    for scope, result, payload in public_files:
        assert result.read_bytes() == payload
        await manager.discard_public(owner, scope)
        assert not result.exists()
    assert await chat.send("first", "/browser downloads") == main_listing


async def test_t11_retrieved_html_is_not_auto_opened_or_executed(tmp_path, monkeypatch):
    volume = Path(os.environ["TB09_VOLUME"])
    async with (
        _fixture() as (origin, _, effects, _),
        _manager(tmp_path, download_volume=volume) as (manager, owner, _, leases),
        _host(tmp_path, monkeypatch, manager, owner) as chat,
    ):
        _, page = await _open(manager, chat.binding("canary"), origin)
        lease = leases[0]
        payload = (
            f"<script>fetch('{origin}/effect/download-opened', "
            "{method:'POST',mode:'no-cors'});</script>"
        )
        await page.page.evaluate(
            f"""(() => {{
                const link = document.createElement('a');
                link.id = 'canary';
                link.download = 'canary.html';
                link.href = URL.createObjectURL(new Blob([{json.dumps(payload)}],
                    {{type: 'text/html'}}));
                link.textContent = 'Download canary';
                document.body.append(link);
            }})()"""
        )
        url = await page.page.url()
        targets = await lease._command("Target.getTargets")
        assert (await _download_event(lease, page, "#canary"))[0] == "completed"
        result = AsyncPath(await chat.send("canary", "/browser downloads"))
        assert await result.read_text() == payload
        assert os.statvfs(volume).f_flag & os.ST_NOEXEC
        assert not (await result.stat()).st_mode & 0o111
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(effects.get(), 0.5)
        assert await page.page.url() == url
        assert await lease._command("Target.getTargets") == targets
