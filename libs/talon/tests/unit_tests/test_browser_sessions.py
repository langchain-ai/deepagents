"""TB-03 lifecycle regressions with a fake provider and clock."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from deepagents_talon.browser_config import BrowserConfig
from deepagents_talon.browser_sessions import (
    BrowserLaunchCleanCancellation,
    BrowserLaunchCleanError,
    BrowserSessionManager,
)
from deepagents_talon.browser_trial import BrowserTrial


@dataclass
class _Clock:
    now: float = 0

    def __call__(self) -> float:
        return self.now


@dataclass(eq=False)
class _Page:
    page_id: str
    text: str = "before"
    started: asyncio.Event = field(default_factory=asyncio.Event)
    held: asyncio.Event | None = None
    calls: list[str] = field(default_factory=list)

    def locator(self, _selector):
        return self

    async def inner_text(self) -> str:
        self.calls.append("read")
        self.started.set()
        if self.held is not None:
            await self.held.wait()
        return self.text

    async def click(self) -> None:
        self.calls.append("click")

    async def screenshot(self) -> bytes:
        return self.text.encode()


@dataclass
class _Lease:
    data: dict[str, str]
    persistent: bool
    owned: list[_Page] = field(default_factory=list)
    shown: list[_Page] = field(default_factory=list)
    closed: list[_Page] = field(default_factory=list)
    lost: set[_Page] = field(default_factory=set)
    foreign: _Page = field(default_factory=lambda: _Page("unowned"))
    stop_calls: int = 0
    live: bool = True
    fail: str | None = None

    async def open_window(self) -> _Page:
        page = _Page(f"window-{len(self.owned) + len(self.closed)}")
        self.owned.append(page)
        return page

    async def show_window(self, page: _Page) -> None:
        assert page in self.owned
        self.shown.append(page)

    def instance_is_live(self) -> bool:
        return self.live

    def window_is_live(self, page: _Page) -> bool:
        return self.live and page in self.owned and page not in self.lost

    async def close_window(self, page: _Page) -> None:
        assert page in self.owned
        self.closed.append(page)
        if self.fail == "close":
            raise OSError
        self.owned.remove(page)

    async def stop(self) -> None:
        self.stop_calls += 1
        assert not self.owned
        if self.fail == "stop":
            raise OSError
        self.live = False
        if not self.persistent:
            self.data.clear()


class _Provider:
    lease_type = _Lease

    def __init__(self) -> None:
        self.main_data: dict[str, str] = {}
        self.leases: list[_Lease] = []
        self.checks = 0
        self.ready = True

    def available(self) -> bool:
        self.checks += 1
        return self.ready

    async def start(self, *, persistent: bool) -> _Lease:
        lease = self.lease_type(self.main_data if persistent else {}, persistent)
        self.leases.append(lease)
        return lease


@pytest.fixture
def sessions():
    provider, clock, owner = _Provider(), _Clock(), object()
    manager = BrowserSessionManager(
        config=BrowserConfig("local"), provider=provider, clock=clock, owner=owner
    )
    return manager, provider, clock, owner


@pytest.mark.parametrize("scope", [None, "public"])
@pytest.mark.parametrize("confirmed", [True, False])
@pytest.mark.parametrize("failure", ["error", "cancellation", "timeout"])
async def test_launch_failure_only_blocks_retry_and_shutdown_if_unconfirmed(
    sessions, monkeypatch, scope, confirmed, failure
):
    manager, provider, _, owner = sessions
    started = asyncio.Event()

    async def fail(*, persistent):
        assert persistent is (scope is None)
        started.set()
        if failure == "error":
            raise (BrowserLaunchCleanError if confirmed else OSError)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            if confirmed:
                raise BrowserLaunchCleanCancellation from exc
            raise

    with monkeypatch.context() as patch:
        patch.setattr(provider, "start", fail)
        if failure == "timeout":
            timeout = asyncio.timeout
            with patch.context() as short:
                short.setattr(asyncio, "timeout", lambda _: timeout(0))
                assert await manager.acquire(conversation="A", public_task=scope) is None
        elif failure == "cancellation":
            task = asyncio.create_task(manager.acquire(conversation="A", public_task=scope))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await manager.acquire(conversation="A", public_task=scope) is None

    assert (await manager.acquire(conversation="A", public_task=scope) is not None) is confirmed
    assert await manager.acquire(conversation="A", public_task="separate") is not None
    assert await manager.restart(owner) is confirmed


async def test_t02_lazy_binding_show_and_independent_window_calls(sessions):
    manager, provider, _, owner = sessions
    assert manager.available()
    provider.ready = False
    assert await manager.acquire(conversation="A") is None
    assert provider.leases == []
    provider.ready = True
    a, b = await asyncio.gather(
        manager.acquire(conversation="A"), manager.acquire(conversation="B")
    )
    assert a is not None
    assert b is not None
    assert a is not b
    assert await manager.acquire(conversation="A") is a
    public_a = await manager.acquire(conversation="A", public_task="one")
    public_b = await manager.acquire(conversation="A", public_task="two")
    assert public_a is not None
    assert public_b is not None
    assert public_a is not public_b
    main, one, two = provider.leases
    page_a, page_b = main.owned
    main.data["synthetic"] = "main-only"
    one.data["synthetic"] = "public-one-only"
    assert two.data == {}
    two.data["synthetic"] = "public-two-only"
    assert one.data == {"synthetic": "public-one-only"}
    assert two.data == {"synthetic": "public-two-only"}
    assert main.data == {"synthetic": "main-only"}
    assert await manager.show(object(), a) == "blocked"
    assert await manager.show(owner, a) == "ok"
    assert main.shown == [page_a]
    assert not manager.return_control(owner, a)
    page_a.held = asyncio.Event()
    reading = asyncio.create_task(manager.call(a, "text"))
    await page_a.started.wait()
    queued = asyncio.create_task(manager.call(a, "click"))
    try:
        assert await manager.call(b, "click") == "ok"
        assert await manager.call(public_a, "click") == "ok"
        assert page_a.calls == ["read"]
        assert not queued.done()
        assert page_b.calls == ["click"]
    finally:
        page_a.held.set()
    assert await reading == await queued == "ok"
    assert page_a.calls == ["read", "click"]
    assert await manager.call(a, "locator_upload") == "denied"
    assert await manager.release(owner, public_a)
    assert one.data == {}
    assert one.stop_calls == 1
    assert two.stop_calls == 0
    assert await manager.restart(owner)


async def test_t07_idle_boundary_and_profile_control_protect_live_work(sessions):
    manager, provider, clock, owner = sessions
    a = await manager.acquire(conversation="A")
    b = await manager.acquire(conversation="B")
    main = provider.leases[0]
    page_a, page_b = main.owned
    clock.now = 899
    assert await manager.collect_idle(owner) == 0
    page_a.held = asyncio.Event()
    reading = asyncio.create_task(manager.call(a, "text"))
    await page_a.started.wait()
    clock.now = 900
    assert await manager.collect_idle(owner) == 1
    assert main.closed == [page_b]
    assert main.stop_calls == 0
    assert await manager.call(b, "text") == "blocked"
    queued = asyncio.create_task(manager.call(a, "click"))
    await asyncio.sleep(0)
    handoff = asyncio.create_task(manager.suspend(owner, a))
    await asyncio.sleep(0)
    try:
        clock.now = 1800
        assert not handoff.done()
        assert await manager.collect_idle(owner) == 0
        assert await manager.acquire(conversation="C") is None
    finally:
        page_a.held.set()
    assert await handoff
    assert await queued == await reading == "blocked"
    assert manager.take_observation(a) is None
    assert page_a.calls == ["read"]
    clock.now = 2700
    assert await manager.collect_idle(owner) == 0
    assert not await manager.release(owner, a)
    assert not manager.return_control(object(), a)
    assert manager.return_control(owner, a)
    assert await manager.call(a, "click") == "blocked"
    page_a.text = "owner changed state"
    assert await manager.call(a, "text") == "ok"
    assert manager.take_observation(a) == "owner changed state"
    assert await manager.call(a, "click") == "ok"
    assert page_a.calls == ["read", "read", "click"]
    clock.now = 3599
    assert await manager.collect_idle(owner) == 0
    clock.now = 3600
    assert await manager.collect_idle(owner) == 1
    assert main.stop_calls == 1
    assert main.owned == []
    assert await manager.restart(owner)
    assert main.stop_calls == 1


async def test_t07_explicit_return_requires_fresh_observation_in_each_main_window(sessions):
    manager, provider, clock, owner = sessions
    a = await manager.acquire(conversation="A")
    b = await manager.acquire(conversation="B")
    page_a, page_b = provider.leases[0].owned
    assert await manager.call(a, "text") == await manager.call(b, "text") == "ok"
    page_a.started.clear()
    page_a.held = asyncio.Event()
    reading = asyncio.create_task(manager.call(a, "text"))
    await page_a.started.wait()
    handoff = asyncio.create_task(manager.suspend(owner, a))
    await asyncio.sleep(0)
    try:
        clock.now = 900
        assert not handoff.done()
        assert await manager.collect_idle(owner) == 0
        assert not await manager.release(owner, b)
        assert await manager.call(b, "text") == "blocked"
    finally:
        page_a.held.set()
    assert await reading == "blocked"
    assert await handoff
    assert manager.take_observation(a) is manager.take_observation(b) is None
    assert await manager.collect_idle(owner) == 0
    assert manager.return_control(owner, a)
    assert await manager.call(a, "click") == await manager.call(b, "click") == "blocked"
    assert await manager.call(a, "text") == await manager.call(a, "click") == "ok"
    assert await manager.call(b, "click") == "blocked"
    assert page_b.calls == ["read"]
    assert await manager.call(b, "text") == await manager.call(b, "click") == "ok"
    assert page_a.calls == ["read", "read", "read", "click"]
    assert page_b.calls == ["read", "read", "click"]
    assert await manager.release(owner, a)
    assert provider.leases[0].owned == [page_b]
    assert await manager.restart(owner)


async def test_t09_restart_during_takeover_preserves_main_data_not_tabs(sessions):
    manager, provider, _, owner = sessions
    a = await manager.acquire(conversation="A")
    b = await manager.acquire(conversation="B")
    public = await manager.acquire(conversation="A", public_task="task")
    main, temporary = provider.leases
    old_pages = main.owned.copy()
    main.data["synthetic"] = "persistent"
    temporary.data["synthetic"] = "disposable"
    assert await manager.suspend(owner, a)
    assert await manager.call(b, "click") == "blocked"
    assert await manager.call(public, "click") == "ok"
    page_public = temporary.owned[0]
    assert await manager.restart(owner)
    assert await manager.restart(owner)
    assert main.closed == old_pages
    assert temporary.closed == [page_public]
    assert main.foreign not in main.closed
    assert temporary.foreign not in temporary.closed
    assert main.stop_calls == temporary.stop_calls == 1
    assert temporary.data == {}
    assert not manager.return_control(owner, a)
    assert not await manager.suspend(owner, a)
    assert await manager.show(owner, a) == "blocked"
    assert not await manager.release(owner, a)
    fresh = await manager.acquire(conversation="A")
    reopened = provider.leases[-1]
    assert fresh is not None
    assert fresh is not a
    assert reopened.data == {"synthetic": "persistent"}
    assert len(reopened.owned) == 1
    assert reopened.owned[0] not in old_pages
    assert await manager.call(a, "click") == await manager.call(b, "text") == "blocked"
    assert await manager.call(public, "text") == "blocked"
    assert reopened.owned[0].calls == []
    fresh_public = await manager.acquire(conversation="A", public_task="task")
    assert fresh_public is not None
    assert fresh_public is not public
    assert provider.leases[-1].data == {}
    assert await manager.restart(owner)


async def test_t09_restart_fences_queued_work_before_draining(sessions):
    manager, provider, _, owner = sessions
    a = await manager.acquire(conversation="A")
    main = provider.leases[0]
    page = main.owned[0]
    page.held = asyncio.Event()
    active = asyncio.create_task(manager.call(a, "text"))
    await page.started.wait()
    queued = asyncio.create_task(manager.call(a, "click"))
    pending_handoff = asyncio.create_task(manager.suspend(owner, a))
    await asyncio.sleep(0)
    restart = asyncio.create_task(manager.restart(owner))
    await asyncio.sleep(0)
    try:
        assert not restart.done()
        assert not pending_handoff.done()
        assert main.closed == []
        assert await manager.call(a, "click") == "blocked"
        assert await manager.acquire(conversation="A") is None
    finally:
        page.held.set()
    assert await active == await queued == "blocked"
    assert not await pending_handoff
    assert await restart
    assert page.calls == ["read"]
    assert main.closed == [page]
    assert manager.take_observation(a) is None


@pytest.mark.parametrize("failure", ["close", "stop"])
async def test_t09_uncertain_cleanup_quarantines_only_affected_profile(sessions, failure):
    manager, provider, _, owner = sessions
    a = await manager.acquire(conversation="A")
    main = provider.leases[0]
    main.fail = failure
    assert not await manager.restart(owner)
    assert await manager.call(a, "text") == "blocked"
    assert await manager.acquire(conversation="A") is None
    assert await manager.acquire(conversation="B") is None
    assert await manager.acquire(conversation="A", public_task="new") is not None
    assert not await manager.restart(owner)
    assert len(main.closed) == 1
    assert main.stop_calls == (failure == "stop")
    assert len(provider.leases) == 2
    assert provider.leases[1].stop_calls == 1


async def test_t07_idle_reopen_preserves_only_main_marker(sessions):
    manager, provider, clock, owner = sessions
    a = await manager.acquire(conversation="A")
    public = await manager.acquire(conversation="A", public_task="task")
    main, temporary = provider.leases
    main.data["marker"] = "keep"
    temporary.data["marker"] = "discard"
    clock.now = 899
    assert await manager.collect_idle(owner) == 0
    clock.now = 900
    assert await manager.collect_idle(owner) == 2
    assert main.stop_calls == temporary.stop_calls == 1
    reopened_a = await manager.acquire(conversation="A")
    reopened_public = await manager.acquire(conversation="A", public_task="task")
    assert reopened_a is not a
    assert reopened_public is not public
    new_main, new_public = provider.leases[2:]
    assert new_main.data == {"marker": "keep"}
    assert new_public.data == temporary.data == {}
    assert await manager.release(owner, reopened_a)
    assert await manager.release(owner, reopened_public)


async def test_run2_availability_reason_and_owner_scoped_collect(sessions):
    manager, provider, _, owner = sessions
    provider.ready = False
    assert manager.unavailable_reason() == "Local browser prerequisites unavailable."
    assert provider.leases == []
    assert await manager.acquire(conversation="A") is None
    provider.ready = True
    assert manager.unavailable_reason() is None
    assert provider.leases == []
    a = await manager.acquire(conversation="A")
    b = await manager.acquire(conversation="B")
    main = provider.leases[0]
    page_a, page_b = main.owned
    assert not await manager.release(object(), a)
    assert await manager.release(owner, a)
    assert main.closed == [page_a]
    assert main.owned == [page_b]
    assert main.stop_calls == 0
    assert await manager.release(owner, b)


async def test_ctl3_lost_window_fails_explicit_return_without_switching(sessions):
    manager, provider, _, owner = sessions
    a = await manager.acquire(conversation="A")
    b = await manager.acquire(conversation="B")
    main = provider.leases[0]
    page_a, page_b = main.owned
    assert await manager.suspend(owner, a)
    main.lost.add(page_a)
    assert not manager.return_control(owner, b)
    assert not manager.return_control(owner, a)
    assert not manager.return_control(owner, b)
    assert await manager.call(a, "text") == await manager.call(b, "click") == "blocked"
    assert page_a.calls == page_b.calls == main.foreign.calls == []
    assert await manager.acquire(conversation="A") is None
    assert len(provider.leases) == 1
    assert await manager.restart(owner)


@pytest.mark.parametrize("complete", [True, False])
async def test_ctl1_interactive_hold_is_not_a_pending_job_offer(sessions, complete):
    manager, provider, clock, owner = sessions
    chat = await manager.acquire(conversation="chat:current")
    job = await manager.acquire(conversation="job:private-canary")
    await manager.acquire(conversation="chat:current", public_task="public-canary")
    page = provider.leases[0].owned[1]
    checks = provider.checks
    clock.now = 883.1
    assert manager.status("chat:current") == (
        "Live instances: Main 1, Public 1. Conversation windows: 1 (Main). "
        "Remaining idle: 17s. Pending job handoffs: 0. Main controller: Talon."
    )
    page.held = asyncio.Event()
    active = asyncio.create_task(manager.call(job, "text"))
    await page.started.wait()
    assert "Remaining idle: held (active command)." in manager.status("job:private-canary")
    pause = asyncio.create_task(manager.suspend(owner, job, actor="operator-canary", direct=True))
    await asyncio.sleep(0)
    try:
        assert not await manager.suspend(owner, chat)
        clock.now = 1800
        assert manager.status("chat:current") == (
            "Live instances: Main 1, Public 1. Conversation windows: 1 (Main). "
            "Remaining idle: held (draining). Pending job handoffs: 0. Main controller: draining."
        )
        assert await manager.collect_idle(owner) == 1
        if not complete:
            pause.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pause
            assert manager.status("chat:current").endswith(
                "Remaining idle: held (unconfirmed). Pending job handoffs: 0. "
                "Main controller: unconfirmed."
            )
    finally:
        page.held.set()
    assert await active == "blocked"
    if complete:
        assert await pause
        assert manager.status("chat:current").endswith(
            "Remaining idle: held (human). Pending job handoffs: 0. Main controller: owner."
        )
        assert await manager.return_verified(owner, job, actor="operator-canary", direct=True)
        assert manager.status("chat:current").endswith(
            "Remaining idle: 900s. Pending job handoffs: 0. Main controller: Talon."
        )
    assert provider.checks == checks
    provider.leases[0].live = False
    assert manager.status("chat:current") == (
        "Live instances: Main 0, Public 0. Conversation windows: 0 (Main). "
        "Remaining idle: n/a. Pending job handoffs: 0. Main controller: none."
    )
    assert await manager.restart(owner)


@pytest.mark.parametrize("accept_first", [True, False])
async def test_t08_concurrent_claim_and_expiry_have_one_winner(monkeypatch, accept_first):  # noqa: PLR0915
    verified = []

    class VerifiedLease(_Lease):
        async def verify_window(self, page):
            verified.append(page)
            return self.window_is_live(page)

    class VerifiedProvider(_Provider):
        lease_type = VerifiedLease

    provider, clock, owner = VerifiedProvider(), _Clock(), object()
    manager = BrowserSessionManager(
        config=BrowserConfig("local"), provider=provider, clock=clock, owner=owner
    )
    job = await manager.acquire(conversation="job:target")
    sibling = await manager.acquire(conversation="chat:other")
    public = await manager.acquire(conversation="chat:other", public_task="public")
    main, separate = provider.leases
    exact, other = main.owned
    route = ("chat-generation", "owner")
    token, timeout = manager.offer_job_handoff(owner, job, route=route)
    assert timeout == 3600

    async def control(*, accept=True):
        return await manager.control_job_handoff(
            owner, token, route=route, accept=accept, can_continue=lambda: True
        )

    assert await manager.call(job, "text") == "blocked"
    assert await manager.acquire(conversation="job:target") is None
    assert await manager.call(sibling, "text") == "ok"
    assert not await control(accept=False)
    clock.now = 900
    assert await manager.call(sibling, "text") == await manager.call(public, "text") == "ok"
    assert await manager.collect_idle(owner) == 0
    assert "Pending job handoffs: 1 (next expiry: 2700s)" in manager.status("chat:other")
    clock.now = 3599.999
    assert await manager.call(sibling, "text") == await manager.call(public, "text") == "ok"
    assert await manager.collect_idle(owner) == 0
    assert "Pending job handoffs: 1 (next expiry: 1s)" in manager.status("chat:other")
    assert manager.job_overlap("target", lateness=0)
    assert not manager.job_overlap("other", lateness=0)
    assert not await manager.release(owner, job)
    if accept_first:
        drain_entered = asyncio.Event()
        drains = []
        drain = BrowserTrial._drain

        async def signal_drain(gate, wait_seconds):
            drains.append(gate)
            drain_entered.set()
            return await drain(gate, wait_seconds)

        other.held = asyncio.Event()
        other.started.clear()
        with monkeypatch.context() as patch:
            patch.setattr(BrowserTrial, "_drain", signal_drain)
            async with asyncio.TaskGroup() as group:
                reading = group.create_task(manager.call(sibling, "text"))
                try:
                    await asyncio.wait_for(other.started.wait(), timeout=2)
                    acceptance = group.create_task(control())
                    await asyncio.wait_for(drain_entered.wait(), timeout=2)
                    assert not acceptance.done()
                    assert not await control()
                    clock.now = 3600
                    assert "Pending job handoffs: 0. Main controller: draining." in manager.status(
                        "chat:other"
                    )
                    assert await manager.collect_idle(owner) == 0
                    assert main.closed == []
                    assert main.owned == [exact, other]
                    assert not acceptance.done()
                    assert not await control()
                    assert await manager.call(public, "text") == "ok"
                finally:
                    other.held.set()
        assert len(drains) == 1
        assert reading.result() == "blocked"
        assert acceptance.result()
        clock.now = 36000
        assert await manager.call(public, "text") == "ok"
        assert await manager.collect_idle(owner) == 0
        assert await manager.call(sibling, "text") == "blocked"
        assert main.owned == [exact, other]
        assert await control(accept=False)
        assert not await control(accept=False)
        assert not await control()
        assert verified == [exact]
        assert await manager.call(sibling, "click") == "blocked"
        assert await manager.call(sibling, "text") == await manager.call(sibling, "click") == "ok"
    else:
        close_entered, finish_close, second_entered = (asyncio.Event() for _ in range(3))
        attempts = []
        close = _Lease.close_window

        async def hold_close(lease, page):
            if page is exact:
                attempts.append(page)
                close_entered.set()
                await finish_close.wait()
            await close(lease, page)

        async def sweep_again():
            second_entered.set()
            return await manager.collect_idle(owner)

        clock.now = 3600
        assert "Pending job handoffs: 0." in manager.status("chat:other")
        assert not await control()
        with monkeypatch.context() as patch:
            patch.setattr(_Lease, "close_window", hold_close)
            async with asyncio.TaskGroup() as group:
                expiry = group.create_task(manager.collect_idle(owner))
                try:
                    await asyncio.wait_for(close_entered.wait(), timeout=2)
                    assert not expiry.done()
                    assert not await control()
                    assert not await control(accept=False)
                    second_sweep = group.create_task(sweep_again())
                    await asyncio.wait_for(second_entered.wait(), timeout=2)
                    assert not second_sweep.done()
                finally:
                    finish_close.set()
        assert expiry.result() == 1
        assert second_sweep.result() == 0
        assert attempts == [exact]
        assert main.closed == [exact]
        assert main.owned == [other]
        assert not await control()
        assert not await control(accept=False)
        assert verified == []
        assert await manager.call(sibling, "text") == await manager.call(public, "text") == "ok"
    assert not separate.closed
    assert main.shown == []
    assert main.foreign.calls == []
    assert manager.job_overlap("target", lateness=1)
    assert not manager.job_overlap("target", lateness=0)
    assert await manager.restart(owner)
    assert main.closed.count(exact) == 1
    assert main.stop_calls == separate.stop_calls == 1


async def test_t08_pending_status_tracks_configured_nearest_expiry():
    provider, clock, owner = _Provider(), _Clock(), object()
    manager = BrowserSessionManager(
        config=BrowserConfig("local", handoff_timeout_seconds=1200),
        provider=provider,
        clock=clock,
        owner=owner,
    )
    first = await manager.acquire(conversation="job:first")
    route = ("chat-generation", "owner")
    _, first_deadline = manager.offer_job_handoff(owner, first, route=route)
    clock.now = 200
    second = await manager.acquire(conversation="job:second")
    _, second_deadline = manager.offer_job_handoff(owner, second, route=route)
    assert first_deadline == second_deadline == 1200
    [main] = provider.leases
    first_page, second_page = main.owned
    clock.now = 1199
    assert await manager.collect_idle(owner) == 0
    assert "Pending job handoffs: 2 (next expiry: 1s)" in manager.status("chat:current")
    clock.now = 1200
    assert await manager.collect_idle(owner) == 1
    assert main.closed == [first_page]
    assert "Pending job handoffs: 1 (next expiry: 200s)" in manager.status("chat:current")
    clock.now = 1400
    assert await manager.collect_idle(owner) == 1
    assert main.closed == [first_page, second_page]
    assert main.stop_calls == 1
