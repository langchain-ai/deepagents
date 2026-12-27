"""Lazy browser session coordination, with an injected provider and clock."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from math import floor
from time import monotonic
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from uuid import uuid4

from deepagents_talon.browser_config import BrowserActivity
from deepagents_talon.browser_telemetry import browser_provider_scope
from deepagents_talon.browser_trial import BrowserTask, BrowserTrial

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from deepagents_talon.browser_config import BrowserConfig
    from deepagents_talon.browser_trial import BoundPage, Operation, Outcome


class BrowserLease(Protocol):
    """A provider-owned lease; teardown must not touch windows outside it."""

    async def open_window(self) -> BoundPage:
        """Open and track a new owned window, including until failure is resolved."""

    async def show_window(self, page: BoundPage) -> None:
        """Present a bound window without performing a page action."""

    def instance_is_live(self) -> bool:
        """Report whether the owned browser child is known live from cached state."""

    def window_is_live(self, page: BoundPage) -> bool:
        """Confirm the exact target from current lease state without focusing or opening it."""

    async def close_window(self, page: BoundPage) -> None:
        """Confirm this exact owned target is closed, even if it was already lost."""

    async def stop(self) -> None:
        """Confirm cleanup of remaining owned resources; retain only persistent profile data."""


@runtime_checkable
class _VerifiedLease(Protocol):
    async def verify_window(self, page: BoundPage) -> bool: ...


@runtime_checkable
class _DownloadLease(Protocol):
    def bind_downloads(
        self, page: BoundPage, scope: str, epoch: Callable[[], int | None]
    ) -> None: ...


@runtime_checkable
class _DownloadProvider(Protocol):
    def retrieved_downloads(self, conversation: str) -> tuple[Path, ...]: ...


class BrowserLaunchCleanError(RuntimeError):
    """Launch failed before ownership began or after confirmed cleanup."""


class BrowserLaunchCleanCancellation(asyncio.CancelledError):
    """Launch was cancelled, but the provider confirmed cleanup."""


class BrowserProvider(Protocol):
    """Create isolated leases; only explicit clean launch failures allow a retry."""

    def available(self) -> bool:
        """Check prerequisites without allocating or launching anything."""

    async def start(self, *, persistent: bool) -> BrowserLease:
        """Open the recurring Main profile or a new disposable Public profile."""


class WindowSession:
    """An opaque capability for one window in one manager generation."""

    __slots__ = ()


@dataclass(frozen=True, slots=True)
class _Handoff:
    session: WindowSession
    actor: str | None
    direct: bool


@dataclass(slots=True)
class _JobHandoff:
    token: str
    route: tuple[str, str]
    offered_at: float
    timeout: int
    claimed: bool = False

    def remaining(self, now: float) -> int:
        """Return rounded-up seconds to an unclaimed handoff's expiry."""
        return max(0, self.timeout - floor(now - self.offered_at))


@dataclass(eq=False, slots=True)
class _Profile:
    scope: str | None
    lease: BrowserLease
    gate: BrowserTrial
    windows: dict[str, _Window] = field(default_factory=dict)
    closing: bool = False
    handoff: _Handoff | None = None
    draining: WindowSession | None = None


@dataclass(eq=False, slots=True)
class _Window:
    profile: _Profile
    name: str
    touched: float
    handle: WindowSession = field(default_factory=WindowSession)
    task: BrowserTask = field(default_factory=BrowserTask)
    page: BoundPage | None = None
    active: int = 0
    job_handoff: _JobHandoff | None = None


class BrowserSessionManager:
    """Own one Main lease and one disposable lease per Public task."""

    def __init__(
        self,
        *,
        config: BrowserConfig,
        provider: BrowserProvider,
        owner: object,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        """Start without allocating browser resources."""
        self._config = config
        self._provider = provider
        self._owner = owner
        self._clock = clock
        self._profiles: dict[str | None, _Profile] = {}
        self._bindings: dict[WindowSession, _Window] = {}
        self._uncertain: set[str | None] = set()
        self._job_released: dict[str, float] = {}
        self._lifecycle = asyncio.Lock()
        self._generation = 0
        self._resetting = False
        self._timeout = 4.0

    def available(self) -> bool:
        """Report local prerequisite availability without launching or falling back."""
        return self.unavailable_reason() is None

    def unavailable_reason(self) -> str | None:
        """Explain provider unavailability without launching or exposing provider data."""
        if self._config.provider == "disabled":
            return "Browser is disabled."
        if self._config.provider != "local":
            return "Only the local browser provider is supported."
        try:
            ready = self._provider.available()
        except Exception:  # noqa: BLE001 - never expose provider details.
            ready = False
        return None if ready else "Local browser prerequisites unavailable."

    async def acquire(
        self, *, conversation: str, public_task: str | None = None
    ) -> WindowSession | None:
        """Get or lazily create the exact conversation or Public task binding."""
        if self._resetting:
            return None
        generation = self._generation
        async with self._lifecycle:
            if self._resetting or generation != self._generation or public_task in self._uncertain:
                return None
            profile = self._profiles.get(public_task)
            if profile is None:
                profile = await self._start(public_task)
            if profile is None or not profile.gate.accepts_collection:
                return None
            if generation != self._generation:
                profile.gate.revoke()
                return None
            name = conversation if public_task is None else public_task
            if window := profile.windows.get(name):
                return (
                    window.handle if not window.job_handoff and self._bound(window.handle) else None
                )
            return await self._open(profile, name, generation)

    async def _start(self, scope: str | None) -> _Profile | None:
        if not self.available():
            return None
        try:
            with browser_provider_scope():
                async with asyncio.timeout(12):
                    lease = await self._provider.start(persistent=scope is None)
        except BrowserLaunchCleanCancellation:
            raise
        except asyncio.CancelledError:
            self._uncertain.add(scope)
            raise
        except Exception as exc:  # noqa: BLE001 - provider details never cross the boundary.
            clean_timeout = isinstance(exc, TimeoutError) and isinstance(
                exc.__cause__, BrowserLaunchCleanCancellation
            )
            if not isinstance(exc, BrowserLaunchCleanError) and not clean_timeout:
                self._uncertain.add(scope)
            return None
        profile = _Profile(
            scope,
            lease,
            BrowserTrial(
                owner=self._owner, button="#change", provider_name="local", debug=self._config.debug
            ),
        )
        self._profiles[scope] = profile
        return profile

    async def _open(self, profile: _Profile, name: str, generation: int) -> WindowSession | None:
        window = _Window(profile, name, self._clock())
        profile.windows[name] = window

        async def create() -> BoundPage:
            page = await profile.lease.open_window()
            window.page = page
            if isinstance(profile.lease, _DownloadLease) and (
                profile.scope is not None or name.startswith("chat:")
            ):
                profile.lease.bind_downloads(
                    page, name, lambda: self.observation_epoch(window.handle)
                )
            return page

        outcome = await profile.gate.open_window(self._owner, name, window.task, create)
        if outcome != "ok" or generation != self._generation:
            return None
        window.touched = self._clock()
        self._bindings[window.handle] = window
        return window.handle

    def retrieved_downloads(self, owner: object, conversation: str) -> tuple[Path, ...]:
        """Read completed files without acquiring a window or admitting a Public scope."""
        if owner is not self._owner or not isinstance(self._provider, _DownloadProvider):
            return ()
        return self._provider.retrieved_downloads(conversation)

    def main_binding(self, owner: object, conversation: str) -> WindowSession | None:
        """Resolve an existing Main binding for owner controls without acquiring anything."""
        if owner is not self._owner or (profile := self._profiles.get(None)) is None:
            return None
        window = profile.windows.get(conversation)
        return window.handle if window is not None and self._bound(window.handle) else None

    def _bound(self, session: WindowSession) -> _Window | None:
        window = self._bindings.get(session)
        if self._resetting or window is None or window.profile.closing:
            return None
        return window

    def status(self, conversation: str) -> str:
        """Read cached instance totals and the exact Main binding without touching idle time."""
        profile = self._profiles.get(None)
        public = sum(
            item.lease.instance_is_live()
            for scope, item in self._profiles.items()
            if scope is not None
        )
        if profile is None or not profile.lease.instance_is_live():
            return str(BrowserActivity(public=public))

        phase = profile.gate.phase
        controller = {"agent": "Talon", "human": "owner"}.get(phase, phase)
        window = profile.windows.get(conversation)
        windows, idle = 0, "n/a"
        if window is not None and self._bound(window.handle) is window:
            if not self._window_is_live(window):
                idle = "n/a (window lost or unconfirmed)"
            else:
                windows = 1
                if not profile.gate.accepts_collection:
                    idle = f"held ({phase})"
                elif window.active:
                    idle = "held (active command)"
                elif window.job_handoff is not None:
                    idle = "held (scheduled handoff)"
                else:
                    elapsed = floor(self._clock() - window.touched)
                    idle = f"{max(0, self._config.idle_timeout_seconds - elapsed)}s"

        now = self._clock()
        pending = [
            remaining
            for item in profile.windows.values()
            if (offer := item.job_handoff) is not None
            and not offer.claimed
            and (remaining := offer.remaining(now)) > 0
            and self._bindings.get(item.handle) is item
            and self._window_is_live(item)
        ]
        return str(
            BrowserActivity(
                main=1,
                public=public,
                windows=windows,
                idle=idle,
                pending=len(pending),
                next_expiry=min(pending, default=None),
                controller=controller,
            )
        )

    def offer_job_handoff(
        self, owner: object, session: WindowSession, *, route: tuple[str, str]
    ) -> tuple[str, int] | None:
        """Reserve an already bound Main job window, without taking or focusing Main."""
        window = self._bound(session)
        if (
            owner is not self._owner
            or window is None
            or not window.name.startswith("job:")
            or window.profile.scope is not None
            or not window.profile.gate.accepts_collection
            or window.active
            or window.job_handoff is not None
            or not self._window_is_live(window)
        ):
            return None
        offer = _JobHandoff(uuid4().hex, route, self._clock(), self._config.handoff_timeout_seconds)
        window.job_handoff = offer
        window.task.clear()
        return offer.token, offer.timeout

    def job_overlap(self, job_id: str, *, lateness: float | None) -> bool:
        """Skip a reserved job and any due occurrence that fell before its release."""
        profile = self._profiles.get(None)
        name = f"job:{job_id}"
        window = profile.windows.get(name) if profile is not None else None
        if window is not None and window.job_handoff is not None:
            return True
        if lateness is None or (released := self._job_released.get(name)) is None:
            return False
        if self._clock() - max(0, lateness) < released:
            return True
        del self._job_released[name]
        return False

    async def control_job_handoff(
        self,
        owner: object,
        token: str,
        *,
        route: tuple[str, str],
        accept: bool,
        can_continue: Callable[[], bool],
    ) -> bool:
        """Claim before the first await, or return only the same owner's confirmed handoff."""
        profile = self._profiles.get(None)
        if owner is not self._owner or profile is None or not can_continue():
            return False
        for window in profile.windows.values():
            offer = window.job_handoff
            if offer is not None and (offer.token, offer.route) == (token, route):
                break
        else:
            return False
        if self._bound(window.handle) is not window:
            return False
        if accept:
            if (
                offer.claimed
                or not offer.remaining(self._clock())
                or not profile.gate.accepts_collection
                or not self._window_is_live(window)
            ):
                return False
            offer.claimed = True
            return await self.suspend(
                owner, window.handle, actor=route[1], direct=True, can_continue=can_continue
            )
        resumed = offer.claimed and await self.return_verified(
            owner, window.handle, actor=route[1], direct=True, can_continue=can_continue
        )
        if resumed:
            self._finish_job_handoff(window)
        return resumed

    def _finish_job_handoff(self, window: _Window) -> None:
        if window.job_handoff is not None:
            self._job_released[window.name] = self._clock()
            window.job_handoff = None

    def window_unavailable(self, session: WindowSession) -> bool:
        """Report a known loss without a CDP call or an idle refresh."""
        window = self._bound(session)
        return (
            window is not None
            and isinstance(window.profile.lease, _VerifiedLease)
            and not self._window_is_live(window)
        )

    async def call(self, session: WindowSession, operation: Operation) -> Outcome:
        """Dispatch only on the bound window; the gate serializes that window's work."""
        if (window := self._bound(session)) is None or window.job_handoff is not None:
            return "blocked"
        if self.window_unavailable(session):
            return "lost"
        window.active += 1
        try:
            return await window.profile.gate.call(window.task, window.name, operation)
        finally:
            self._finished(window)

    async def run(
        self,
        session: WindowSession,
        actions: tuple[Operation, ...],
        *,
        can_continue: Callable[[], bool],
        observation: BrowserTask | None = None,
    ) -> Outcome:
        """Execute a bounded batch on one bound window."""
        if (window := self._bound(session)) is None or window.job_handoff is not None:
            return "blocked"
        if self.window_unavailable(session):
            return "lost"
        window.active += 1
        try:
            return await window.profile.gate.run(
                window.task,
                window.name,
                actions,
                can_continue=can_continue,
                observation=observation,
            )
        finally:
            self._finished(window)

    async def discard_public(self, owner: object, scope: str) -> None:
        """Retire an exact disposable scope even if window acquisition never completed."""
        if owner is not self._owner:
            return
        async with self._lifecycle:
            if (profile := self._profiles.get(scope)) is None:
                return
            for window in profile.windows.values():
                self._bindings.pop(window.handle, None)
            await self._restart_profile(scope, profile)

    def observation_epoch(self, session: WindowSession) -> int | None:
        """Check whether an observation from the exact window is still admissible."""
        window = self._bound(session)
        if (
            window is None
            or window.job_handoff
            or not window.profile.gate.accepts_collection
            or self.window_unavailable(session)
        ):
            return None
        return window.profile.gate.observation_epoch

    def take_observation(self, session: WindowSession) -> str | bytes | None:
        """Consume a bounded observation without adding it to a tool result."""
        window = self._bound(session)
        return window.task.take_observation() if window is not None else None

    async def show(
        self,
        owner: object,
        session: WindowSession,
        *,
        can_continue: Callable[[], bool] | None = None,
    ) -> Outcome:
        """Present an existing window while leaving Talon in control."""
        if owner is not self._owner or (window := self._bound(session)) is None:
            return "blocked"
        if self.window_unavailable(session):
            return "lost"
        window.active += 1
        try:
            return await window.profile.gate.show_window(
                owner, window.name, window.profile.lease.show_window, can_continue=can_continue
            )
        finally:
            self._finished(window)

    def _finished(self, window: _Window) -> None:
        window.active -= 1
        window.touched = self._clock()

    async def suspend(
        self,
        owner: object,
        session: WindowSession,
        *,
        actor: str | None = None,
        direct: bool = False,
        can_continue: Callable[[], bool] | None = None,
    ) -> bool:
        """Stop admission and drain Talon commands for the entire bound profile."""
        if (
            owner is not self._owner
            or (window := self._bound(session)) is None
            or (can_continue is not None and not can_continue())
        ):
            return False
        profile = window.profile
        if profile.draining is not None:
            return False
        profile.draining = session
        try:
            if not await profile.gate.pause(
                owner, wait_seconds=self._config.handoff_timeout_seconds
            ):
                return False
        finally:
            profile.draining = None
        if self._bound(session) is not window:
            return False
        if (can_continue is not None and not can_continue()) or self.window_unavailable(session):
            profile.gate.revoke()
            return False
        profile.handoff = _Handoff(session, actor, direct)
        return True

    def return_control(self, owner: object, session: WindowSession) -> bool:
        """Return explicitly; every window needs its own fresh observation before acting."""
        if owner is not self._owner or (window := self._bound(session)) is None:
            return False
        profile = window.profile
        if profile.handoff != _Handoff(session, None, direct=False):
            return False
        if isinstance(profile.lease, _VerifiedLease):
            return False
        return self._resume(owner, window, confirmed=self._window_is_live(window))

    async def return_verified(
        self,
        owner: object,
        session: WindowSession,
        *,
        actor: str | None = None,
        direct: bool = False,
        can_continue: Callable[[], bool] | None = None,
    ) -> bool:
        """Verify the exact handoff target and actor before reopening admission."""
        async with self._lifecycle:
            window = self._bound(session)
            if owner is not self._owner or window is None:
                return False
            handoff = window.profile.handoff
            if (
                handoff is None
                or handoff.session is not session
                or handoff.actor != actor
                or (handoff.direct and not direct)
                or (can_continue is not None and not can_continue())
            ):
                return False
            lease = window.profile.lease
            if not isinstance(lease, _VerifiedLease):
                return self._resume(owner, window, confirmed=self._window_is_live(window))
            confirmed = False
            try:
                with browser_provider_scope():
                    async with asyncio.timeout(self._timeout):
                        confirmed = window.page is not None and await lease.verify_window(
                            window.page
                        )
            except asyncio.CancelledError:
                self._resume(owner, window, confirmed=False)
                raise
            except Exception:  # noqa: BLE001 - loss of confirmation must not restore control.
                confirmed = False
            if self._bound(session) is not window:
                return False
            if confirmed and can_continue is not None and not can_continue():
                return False
            return self._resume(owner, window, confirmed=confirmed)

    def _resume(self, owner: object, window: _Window, *, confirmed: bool) -> bool:
        profile = window.profile
        if not confirmed:
            profile.handoff = None
            profile.gate.revoke()
            return False
        if not profile.gate.resume(owner):
            return False
        profile.handoff = None
        for item in profile.windows.values():
            item.touched = self._clock()
        return True

    @staticmethod
    def _window_is_live(window: _Window) -> bool:
        try:
            return window.page is not None and window.profile.lease.window_is_live(window.page)
        except Exception:  # noqa: BLE001 - an unconfirmed target cannot be reused.
            return False

    async def release(
        self,
        owner: object,
        session: WindowSession,
        *,
        can_continue: Callable[[], bool] | None = None,
    ) -> bool:
        """Collect one finished conversation or Public task without waiting for idle expiry."""
        if owner is not self._owner:
            return False
        async with self._lifecycle:
            window = self._bound(session)
            if (
                window is None
                or window.active
                or window.job_handoff is not None
                or not window.profile.gate.accepts_collection
                or (can_continue is not None and not can_continue())
            ):
                return False
            return await self._collect(window.profile.scope, window)

    async def sweep_idle(self, owner: object, stopped: asyncio.Event) -> None:
        """Sweep active leases without allocating one or interrupting cleanup."""
        while not stopped.is_set():
            try:
                async with asyncio.timeout(1):
                    await stopped.wait()
            except TimeoutError:
                await self.collect_idle(owner)

    async def collect_idle(self, owner: object) -> int:
        """Collect only eligible idle windows; stop each lease when its last window closes."""
        if owner is not self._owner:
            return 0
        count = 0
        async with self._lifecycle:
            for scope, profile in tuple(self._profiles.items()):
                for window in tuple(profile.windows.values()):
                    if self._resetting or not profile.gate.accepts_collection:
                        break
                    if window.active:
                        continue
                    now = self._clock()
                    if (offer := window.job_handoff) is not None:
                        if offer.claimed or offer.remaining(now):
                            continue
                    elif now - window.touched < self._config.idle_timeout_seconds:
                        continue
                    count += await self._collect(scope, window)
        return count

    async def _collect(self, scope: str | None, window: _Window) -> bool:
        profile = window.profile
        profile.closing = True
        profile.gate.end_task(self._owner, window.task)
        self._bindings.pop(window.handle, None)
        try:
            if not await self._close(scope, window):
                return False
            return bool(profile.windows) or await self._stop(scope, profile)
        finally:
            profile.closing = False

    async def restart(self, owner: object) -> bool:
        """Fence old requests immediately and tear down all confirmed owned resources."""
        if owner is not self._owner or self._resetting:
            return False
        self._resetting = True
        self._generation += 1
        for profile in self._profiles.values():
            profile.gate.revoke()
        self._bindings.clear()
        try:
            async with self._lifecycle:
                for scope, profile in tuple(self._profiles.items()):
                    await self._restart_profile(scope, profile)
            return not self._uncertain
        finally:
            self._resetting = False

    async def _restart_profile(self, scope: str | None, profile: _Profile) -> None:
        profile.gate.revoke()
        if scope in self._uncertain:
            return
        if not await profile.gate.drain_revoked():
            self._uncertain.add(scope)
            return
        closed = [await self._close(scope, window) for window in tuple(profile.windows.values())]
        if all(closed):
            await self._stop(scope, profile)

    async def _close(self, scope: str | None, window: _Window) -> bool:
        if (page := window.page) is not None and not await self._cleanup(
            scope, lambda: window.profile.lease.close_window(page)
        ):
            return False
        self._finish_job_handoff(window)
        del window.profile.windows[window.name]
        return True

    async def _stop(self, scope: str | None, profile: _Profile) -> bool:
        if not await self._cleanup(scope, profile.lease.stop):
            return False
        del self._profiles[scope]
        return True

    async def _cleanup(self, scope: str | None, dispose: Callable[[], Awaitable[None]]) -> bool:
        try:
            with browser_provider_scope():
                async with asyncio.timeout(self._timeout):
                    await dispose()
        except asyncio.CancelledError:
            self._quarantine(scope)
            raise
        except Exception:  # noqa: BLE001 - unconfirmed cleanup must never permit profile reuse.
            self._quarantine(scope)
            return False
        return True

    def _quarantine(self, scope: str | None) -> None:
        self._uncertain.add(scope)
        profile = self._profiles[scope]
        profile.gate.revoke()
        for window in profile.windows.values():
            self._bindings.pop(window.handle, None)
