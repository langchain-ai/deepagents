"""Unregistered, local-only browser coordination for the TB-01 trial."""

from __future__ import annotations

import asyncio
import logging
from contextvars import Context
from dataclasses import dataclass, field
from time import monotonic
from typing import TYPE_CHECKING, Literal, Protocol

from deepagents_talon.browser_telemetry import browser_provider_scope

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

Operation = Literal["text", "image", "click", "page_upload", "locator_upload"]
Outcome = Literal["ok", "oversize", "blocked", "denied", "error", "timeout", "cancelled", "lost"]
_PAYLOAD_LIMIT = 64 * 1024
MAX_BROWSER_ACTIONS = 8
_READS = frozenset({"text", "image"})
_LOG = logging.getLogger(__name__)


class _Locator(Protocol):
    async def inner_text(self) -> str: ...
    async def click(self) -> None: ...


class BoundPage(Protocol):
    """Only the deterministic SDK operations required by the trial."""

    @property
    def page_id(self) -> str:
        """Identify the explicit SDK target."""

    def locator(self, selector: str) -> _Locator:
        """Resolve a fixed trial selector on this page."""

    async def screenshot(self) -> bytes:
        """Return an in-memory image only."""


class BrowserTask:
    """Opaque task capability; observations never become tool results."""

    __slots__ = ("_ended", "_profile", "_value")

    def __init__(self) -> None:
        """Start with no profile and no observation."""
        self._ended = False
        self._profile: object | None = None
        self._value: str | bytes | None = None

    def claim(self, profile: object) -> bool:
        """Bind the capability to its first profile for its entire lifetime."""
        if self._ended:
            return False
        if self._profile is None:
            self._profile = profile
        return self._profile is profile

    def take_observation(self) -> str | bytes | None:
        """Consume the last observation inside this task, not in a graph tool."""
        value, self._value = self._value, None
        return value

    def record(self, value: str | bytes) -> Outcome:
        """Keep a bounded one-shot observation or discard it completely."""
        if self._ended:
            return "blocked"
        size = len(value)
        if isinstance(value, str) and size <= _PAYLOAD_LIMIT:
            size = len(value.encode())
        self._value = value if size <= _PAYLOAD_LIMIT else None
        return "ok" if size <= _PAYLOAD_LIMIT else "oversize"

    def clear(self) -> None:
        """Discard the volatile observation."""
        self._value = None

    def end(self) -> None:
        """Discard task memory and make the capability permanently unusable."""
        self._ended = True
        self.clear()


@dataclass(repr=False, eq=False, slots=True)
class _Window:
    page: BoundPage
    task: BrowserTask
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    observed_epoch: int = 0


class BrowserTrial:
    """One profile gate with explicit per-window bindings and per-task memory."""

    def __init__(
        self,
        *,
        owner: object,
        button: str,
        timeout: float = 4.0,
        provider_name: str = "stagehand",
        debug: bool = False,
    ) -> None:
        """Start in agent mode with owner-only control and no bound windows."""
        self._owner = owner
        self._identity = object()
        self._button = button
        self._provider_name = provider_name
        self._debug = debug
        self._timeout = timeout
        self._state: Literal["agent", "draining", "unconfirmed", "human", "retired"] = "agent"
        self._epoch = 0
        self._windows: dict[str, _Window] = {}
        self._seen_pages: set[str] = set()
        self._tasks: set[BrowserTask] = set()
        self._pending: set[asyncio.Task[Outcome]] = set()
        self._uncertain = False
        self._opening: set[str] = set()

    def bind(self, owner: object, name: str, page: BoundPage, task: BrowserTask) -> bool:
        """Bind an owner-created window without consulting focus or an active page."""
        if owner is not self._owner or self._state != "agent" or name in self._windows:
            return False
        if page.page_id in self._seen_pages or not task.claim(self._identity):
            return False
        self._seen_pages.add(page.page_id)
        self._windows[name] = _Window(page, task)
        self._tasks.add(task)
        return True

    def end_task(self, owner: object, task: BrowserTask) -> bool:
        """Revoke all this task's bindings and drop any task-memory observation."""
        if owner is not self._owner or task not in self._tasks:
            return False
        task.end()
        self._tasks.remove(task)
        self._windows = {
            name: window for name, window in self._windows.items() if window.task is not task
        }
        return True

    async def open_window(
        self,
        owner: object,
        name: str,
        task: BrowserTask,
        create: Callable[[], Awaitable[BoundPage]],
    ) -> Outcome:
        """Admit new window creation through the same profile gate as reads and actions."""
        if (
            owner is not self._owner
            or self._state != "agent"
            or name in self._windows
            or name in self._opening
        ):
            return "blocked"
        self._opening.add(name)
        return await self._submit("open", self._open(owner, name, task, create))

    async def _open(
        self,
        owner: object,
        name: str,
        task: BrowserTask,
        create: Callable[[], Awaitable[BoundPage]],
    ) -> Outcome:
        try:
            if self._state != "agent" or name in self._windows:
                return "blocked"
            page = await create()
            return "ok" if self.bind(owner, name, page, task) else "blocked"
        finally:
            self._opening.discard(name)

    async def call(self, task: BrowserTask, name: str, operation: Operation) -> Outcome:
        """Return only a status, never page data, paths or provider exceptions."""
        window = self._windows.get(name)
        if self._state != "agent" or window is None or window.task is not task:
            return "blocked"
        if operation not in {"click", *_READS}:
            return "denied"
        if operation == "click" and window.observed_epoch != self._epoch:
            return "blocked"
        return await self._submit(
            operation, self._run(window, operation, self._epoch), read_only=operation in _READS
        )

    async def run(
        self,
        task: BrowserTask,
        name: str,
        actions: tuple[Operation, ...],
        *,
        can_continue: Callable[[], bool],
        observation: BrowserTask | None = None,
    ) -> Outcome:
        """Hold one window lock and epoch for a bounded, prevalidated batch."""
        window = self._windows.get(name)
        if self._state != "agent" or window is None or window.task is not task:
            return "blocked"
        if (
            not 1 <= len(actions) <= MAX_BROWSER_ACTIONS
            or actions.count("click") > 1
            or any(action not in {"click", *_READS} for action in actions)
        ):
            return "denied"
        return await self._submit(
            "run",
            self._run_many(window, actions, self._epoch, can_continue, observation),
            read_only="click" not in actions,
        )

    async def _run_many(
        self,
        window: _Window,
        actions: tuple[Operation, ...],
        epoch: int,
        can_continue: Callable[[], bool],
        observation: BrowserTask | None,
    ) -> Outcome:
        destination = window.task if observation is None else observation
        async with window.lock:
            for action in actions:
                if not can_continue() or not self._is_current(window, epoch):
                    return "blocked"
                if action == "click" and window.observed_epoch != epoch:
                    return "blocked"
                if (value := await self._operate(window.page, action)) is not None:
                    if not can_continue() or not self._is_current(window, epoch):
                        return "blocked"
                    if (outcome := destination.record(value)) != "ok":
                        return outcome
                    window.observed_epoch = epoch
            return "ok" if can_continue() and self._is_current(window, epoch) else "blocked"

    async def _run(self, window: _Window, operation: Operation, epoch: int) -> Outcome:
        async with window.lock:
            if not self._is_current(window, epoch):
                return "blocked"
            value = await self._operate(window.page, operation)
            if not self._is_current(window, epoch):
                return "blocked"
            if value is None:
                return "ok"
            outcome = window.task.record(value)
            if outcome == "ok":
                window.observed_epoch = epoch
            return outcome

    def _is_current(self, window: _Window, epoch: int) -> bool:
        return epoch == self._epoch and self._state == "agent" and window.task in self._tasks

    async def _operate(self, page: BoundPage, operation: Operation) -> str | bytes | None:
        if operation == "text":
            return await page.locator("body").inner_text()
        if operation == "image":
            return await page.screenshot()
        await page.locator(self._button).click()
        return None

    async def _submit(
        self, tool: str, call: Coroutine[None, None, Outcome], *, read_only: bool = False
    ) -> Outcome:
        start = monotonic()
        epoch = self._epoch
        work = asyncio.create_task(self._private(call, read_only=read_only), context=Context())
        self._pending.add(work)
        work.add_done_callback(self._work_finished, context=Context())
        outcome: Outcome = "cancelled"
        try:
            async with asyncio.timeout(self._timeout):
                outcome = await asyncio.shield(work)
                if epoch != self._epoch and outcome in {"ok", "oversize"}:
                    outcome = "blocked"
        except TimeoutError:
            self._block(read_only=read_only)
            outcome = "timeout"
        except asyncio.CancelledError:
            self._block(read_only=read_only)
            raise asyncio.CancelledError from None
        finally:
            _LOG.info(
                "provider=%s tool=%s duration=%.3f outcome=%s",
                self._provider_name,
                tool,
                monotonic() - start,
                outcome,
            )
            if self._debug:
                _LOG.debug("browser gate phase=%s", self._state)
        return outcome

    async def _private(self, call: Coroutine[None, None, Outcome], *, read_only: bool) -> Outcome:
        with browser_provider_scope():
            try:
                return await call
            except asyncio.CancelledError:
                self._block(read_only=read_only)
                return "cancelled"
            except TimeoutError:
                self._block(read_only=read_only)
                return "timeout"
            except Exception:  # noqa: BLE001 - never surface provider data in errors.
                self._block(read_only=read_only)
                return "error"

    def _block(self, *, read_only: bool = False) -> None:
        if self._state in {"human", "retired"}:
            return
        if not read_only or self._state == "draining":
            self._uncertain = True
        if self._state != "draining":
            self._state = "unconfirmed"
        self._invalidate_observations()
        self._recover_read_drain()

    def _work_finished(self, work: asyncio.Task[Outcome]) -> None:
        self._pending.discard(work)
        self._recover_read_drain()

    def _recover_read_drain(self) -> None:
        if self._state == "unconfirmed" and not self._uncertain and not self._pending:
            self._state = "agent"

    def _invalidate_observations(self) -> None:
        self._epoch += 1
        for task in self._tasks:
            task.clear()

    @property
    def observation_epoch(self) -> int:
        """Identify the current command-admission epoch."""
        return self._epoch

    @property
    def phase(self) -> str:
        """Report only the command admission state."""
        return self._state

    @property
    def accepts_collection(self) -> bool:
        """Allow idle collection only while Talon commands are admitted."""
        return self._state == "agent"

    def revoke(self) -> None:
        """Permanently fence commands before closing owned windows."""
        self._state = "retired"
        self._invalidate_observations()
        for task in self._tasks:
            task.end()
        self._tasks.clear()
        self._windows.clear()

    async def drain_revoked(self) -> bool:
        """Wait for already dispatched work after revocation."""
        return self._state == "retired" and await self._drain(self._timeout)

    async def _drain(self, wait_seconds: float) -> bool:
        if not self._pending:
            return True
        _, pending = await asyncio.wait(tuple(self._pending), timeout=wait_seconds)
        return not pending

    async def show_window(
        self,
        owner: object,
        name: str,
        show: Callable[[BoundPage], Awaitable[None]],
        *,
        can_continue: Callable[[], bool] | None = None,
    ) -> Outcome:
        """Show an explicit window without changing command ownership."""
        window = self._windows.get(name)
        if owner is not self._owner or self._state != "agent" or window is None:
            return "blocked"
        return await self._submit("show", self._show(window, self._epoch, show, can_continue))

    async def _show(
        self,
        window: _Window,
        epoch: int,
        show: Callable[[BoundPage], Awaitable[None]],
        can_continue: Callable[[], bool] | None,
    ) -> Outcome:
        async with window.lock:
            if not self._is_current(window, epoch) or (can_continue and not can_continue()):
                return "blocked"
            await show(window.page)
            return "ok" if self._is_current(window, epoch) else "blocked"

    async def pause(self, owner: object, *, wait_seconds: float | None = None) -> bool:
        """Drain Talon commands before handoff, without waiting for page scripts."""
        if owner is not self._owner or self._state not in {"agent", "unconfirmed"}:
            return False
        self._state = "draining"
        self._invalidate_observations()
        try:
            if not await self._drain(self._timeout if wait_seconds is None else wait_seconds):
                self._block()
        except asyncio.CancelledError:
            self._block()
            raise asyncio.CancelledError from None
        finally:
            if self._state == "draining":
                self._state = "unconfirmed"
        if self._state == "retired" or self._uncertain:
            return False
        self._state = "human"
        return True

    def resume(self, owner: object) -> bool:
        """Return on owner request; require a fresh observation before acting on each window."""
        if owner is not self._owner or self._state != "human":
            return False
        self._invalidate_observations()
        self._state = "agent"
        return True
