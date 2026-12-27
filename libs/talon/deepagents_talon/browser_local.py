"""Owned headed Chrome leases and exact-target, local Stagehand pages."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deepagents_talon.browser_config import _chrome_executable, trusted_browser_host
from deepagents_talon.browser_downloads import (
    BrowserDownloads,
    bounded_volume,
    main_downloads,
    main_root,
)
from deepagents_talon.browser_sessions import (
    BrowserLaunchCleanCancellation,
    BrowserLaunchCleanError,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from stagehand import Locator, Page, StagehandBrowser

    from deepagents_talon.browser_trial import BoundPage


_PORT_FILE_LINES = 2
_MAX_PORT = 65535


def _stagehand_origin() -> str:
    from stagehand.extension_assets import extension_directory  # noqa: PLC0415 — optional SDK

    path = extension_directory().resolve(strict=True)
    extension_id = (
        hashlib.sha256(os.fsencode(path))
        .hexdigest()[:32]
        .translate(str.maketrans("0123456789abcdef", "abcdefghijklmnop"))
    )
    return f"chrome-extension://{extension_id}"


class LocalBrowserError(RuntimeError):
    """Chrome did not confirm a local operation."""


def _private_directory(path: Path) -> None:
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        msg = "Browser profile directory is not private."
        raise LocalBrowserError(msg)


@dataclass(eq=False, slots=True)
class _LocalPage:
    page: Page
    window_id: int

    @property
    def page_id(self) -> str:
        return self.page.page_id

    def locator(self, selector: str) -> Locator:
        return self.page.locator(selector)

    async def screenshot(self) -> bytes:
        return await self.page.screenshot()


class LocalBrowserProvider:
    """Launch only dedicated profiles beneath the trusted assistant home."""

    def __init__(
        self, home: Path, *, executable: str | None = None, download_volume: Path | None = None
    ) -> None:
        """Keep only trusted startup settings; do not allocate a profile."""
        self._home = home.absolute()
        self._executable = executable
        self._download_volume = download_volume

    def available(self) -> bool:
        """Check for headed Chrome and the optional SDK without allocating a profile."""
        return (
            trusted_browser_host()
            and sys.platform in {"linux", "darwin"}
            and os.getuid() != 0
            and (sys.platform != "linux" or bool(os.environ.get("DISPLAY")))
            and find_spec("stagehand") is not None
            and find_spec("websockets") is not None
            and bool(self._executable or _chrome_executable())
        )

    def retrieved_downloads(self, conversation: str) -> tuple[Path, ...]:
        """List only completed Main downloads for this conversation."""
        return main_downloads(
            self._download_volume, self._home / "browser-profiles" / "main", conversation
        )

    async def start(self, *, persistent: bool) -> LocalBrowserLease:
        """Start a local child with an ephemeral loopback endpoint and sandbox enabled."""
        try:
            executable, lease = self._prepare_lease(persistent=persistent)
        except Exception as exc:
            msg = "Local Chrome launch could not be prepared."
            raise BrowserLaunchCleanError(msg) from exc
        try:
            await self._start_lease(lease, executable)
        except BaseException as exc:
            try:
                await lease.stop()
            except BaseException as cleanup:
                if isinstance(exc, asyncio.CancelledError):
                    raise exc from cleanup
                raise
            if isinstance(exc, asyncio.CancelledError):
                raise BrowserLaunchCleanCancellation(*exc.args) from exc
            if isinstance(exc, Exception):
                msg = "Local Chrome launch failed and was cleaned up."
                raise BrowserLaunchCleanError(msg) from exc
            raise
        return lease

    def _prepare_lease(self, *, persistent: bool) -> tuple[str, LocalBrowserLease]:
        executable = self._executable or _chrome_executable()
        if not executable or not self.available() or self._home.resolve() != self._home:
            msg = "Local headed browser unavailable."
            raise LocalBrowserError(msg)
        root = self._home / "browser-profiles"
        _private_directory(root)
        profile = (
            root / "main" if persistent else Path(tempfile.mkdtemp(prefix="public-", dir=root))
        )
        return executable, LocalBrowserLease(profile, persistent=persistent)

    async def _start_lease(self, lease: LocalBrowserLease, executable: str) -> None:
        import fcntl  # noqa: PLC0415

        _private_directory(lease.profile)
        if lease.persistent:
            lease.lock = os.open(
                lease.profile.parent / "main.lock",
                os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_RDWR,
                0o600,
            )
            fcntl.flock(lease.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (volume := self._download_volume) is not None and bounded_volume(volume):
            lease.configure_downloads(volume)
        await lease.start(executable)


class LocalBrowserLease:
    """A single owned child, SDK connection, and explicit set of Chrome window targets."""

    def __init__(self, profile: Path, *, persistent: bool) -> None:
        """Track resources owned by this lease, starting with no process."""
        self.profile = profile
        self.persistent = persistent
        self.lock: int | None = None
        self.process: asyncio.subprocess.Process | None = None
        self._spawn_unconfirmed = False
        self._stopping = False
        self.browser: StagehandBrowser | None = None
        self._endpoint = ""
        self._windows: dict[str, _LocalPage] = {}
        self._lost: set[str] = set()
        self._watcher: asyncio.Task[None] | None = None
        self._watch_ready = asyncio.Event()
        self._stage: Path | None = None
        self._downloads: BrowserDownloads | None = None

    def configure_downloads(self, volume: Path) -> None:
        """Place this lease's staging, and any Public output, on the bounded volume."""
        self._stage = Path(tempfile.mkdtemp(prefix="lease-", dir=volume))
        self._downloads = BrowserDownloads(
            self._stage, main_root(volume, self.profile) if self.persistent else None
        )

    def bind_downloads(self, page: BoundPage, scope: str, epoch: Callable[[], int | None]) -> None:
        """Accept downloads only from the exact owned top-level Chrome frame."""
        if self._downloads is not None and self._windows.get(page.page_id) is page:
            self._downloads.bind(page.page_id, scope, epoch)

    async def start(self, executable: str) -> None:
        """Connect Stagehand only to the port file emitted by this child."""
        if not trusted_browser_host():
            msg = "Local Chrome requires a trusted single-user host acknowledgment."
            raise LocalBrowserError(msg)
        from stagehand import Stagehand, local_browser  # noqa: PLC0415

        endpoint_file = self.profile / "DevToolsActivePort"
        endpoint_file.unlink(missing_ok=True)
        self.process = await self._spawn(executable)
        while self.process.returncode is None:
            with contextlib.suppress(FileNotFoundError):
                lines = endpoint_file.read_text().splitlines()
                if (
                    len(lines) == _PORT_FILE_LINES
                    and lines[0].isdigit()
                    and 0 < int(lines[0]) <= _MAX_PORT
                    and re.fullmatch(r"/devtools/browser/[a-f0-9-]+", lines[1])
                ):
                    self._endpoint = f"ws://127.0.0.1:{lines[0]}{lines[1]}"
                    break
            await asyncio.sleep(0.03)
        if not self._endpoint:
            msg = "Owned Chrome exited during launch."
            raise LocalBrowserError(msg)
        self._watcher = asyncio.create_task(self._watch())
        await self._watch_ready.wait()
        if self._watcher.done():
            msg = "Could not watch Chrome target lifetime."
            raise LocalBrowserError(msg)
        self.browser = await local_browser.connect(cdp_url=self._endpoint)
        await Stagehand.create(browser=self.browser, logging={"level": "off"})

    async def _spawn(self, executable: str) -> asyncio.subprocess.Process:
        env = {
            key: os.environ[key]
            for key in ("PATH", "DISPLAY", "XAUTHORITY", "LANG", "LC_ALL")
            if key in os.environ
        }
        env.update(HOME=str(self.profile), XDG_CONFIG_HOME=str(self.profile / "config"))
        origin = _stagehand_origin()
        self._spawn_unconfirmed = True
        try:
            process = await asyncio.create_subprocess_exec(
                executable,
                f"--user-data-dir={self.profile}",
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                "--enable-unsafe-extension-debugging",
                f"--remote-allow-origins={origin}",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-sync",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-session-crashed-bubble",
                "--hide-crash-restore-bubble",
                "--no-startup-window",
                "--password-store=basic",
                "--use-mock-keychain",
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
        except (FileNotFoundError, PermissionError) as exc:
            if exc.filename == executable:
                self._spawn_unconfirmed = False
            raise
        self._spawn_unconfirmed = False
        return process

    async def _command(
        self, method: str, params: dict[str, object] | None = None
    ) -> dict[str, Any]:
        from websockets.asyncio.client import connect  # noqa: PLC0415

        async with connect(self._endpoint, proxy=None, close_timeout=0.2) as socket:
            await socket.send(json.dumps({"id": 1, "method": method, "params": params or {}}))
            async for message in socket:
                reply = json.loads(message)
                if reply.get("id") == 1 and "result" in reply:
                    return reply["result"]
                if reply.get("id") == 1:
                    break
        msg = "Chrome did not confirm the command."
        raise LocalBrowserError(msg)

    async def _watch(self) -> None:
        from websockets.asyncio.client import connect  # noqa: PLC0415

        try:
            async with connect(self._endpoint, proxy=None, close_timeout=0.2) as socket:
                await socket.send(
                    '{"id":1,"method":"Target.setDiscoverTargets","params":{"discover":true}}'
                )
                expected = {1, 2}
                await socket.send(
                    json.dumps(
                        {
                            "id": 2,
                            "method": "Browser.setDownloadBehavior",
                            "params": self._download_policy(),
                        }
                    )
                )
                async for message in socket:
                    reply = json.loads(message)
                    if reply.get("id") in expected:
                        if "result" not in reply:
                            return
                        expected.remove(reply["id"])
                        if not expected:
                            self._watch_ready.set()
                    await self._watch_event(reply)
        except Exception:  # noqa: BLE001 - a lost watcher makes liveness unconfirmed.
            return
        finally:
            self._lost.update(self._windows)
            process = self.process
            if not self._stopping and process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
            self._watch_ready.set()

    def _download_policy(self) -> dict[str, object]:
        if self._downloads is None:
            return {"behavior": "deny"}
        return {
            "behavior": "allowAndName",
            "downloadPath": str(self._downloads.incoming),
            "eventsEnabled": True,
        }

    async def _watch_event(self, reply: dict[str, Any]) -> None:
        method = reply.get("method")
        if method in {"Target.targetDestroyed", "Target.targetCrashed"}:
            target = reply["params"]["targetId"]
            if target in self._windows:
                self._lost.add(target)
        elif method in {"Browser.downloadWillBegin", "Browser.downloadProgress"}:
            await self._download_event(method, reply["params"])

    async def _download_event(self, method: str, info: dict[str, Any]) -> None:
        downloads = self._downloads
        if downloads is None:
            return
        guid = info["guid"]
        if method == "Browser.downloadWillBegin":
            cancel = not downloads.begin(info["frameId"], guid, info["suggestedFilename"])
        else:
            cancel = downloads.progress(
                guid, info["state"], info["receivedBytes"], info["totalBytes"]
            )
        if cancel:
            await self._cancel_download(guid)

    async def _cancel_download(self, guid: str) -> None:
        with contextlib.suppress(LocalBrowserError, TimeoutError):
            async with asyncio.timeout(0.5):
                await self._command("Browser.cancelDownload", {"guid": guid})

    async def open_window(self) -> BoundPage:
        """Create a background window and bind the returned target, never the active tab."""
        if self.browser is None:
            msg = "Chrome is not connected."
            raise LocalBrowserError(msg)
        target = await self._command(
            "Target.createTarget", {"url": "about:blank", "newWindow": True, "background": True}
        )
        target_id = target["targetId"]
        try:
            info = await self._command("Browser.getWindowForTarget", target)
            while True:
                for page in await self.browser.context.pages():
                    if page.page_id == target_id:
                        bound = _LocalPage(page, info["windowId"])
                        self._windows[target_id] = bound
                        return bound
                await asyncio.sleep(0.03)
        except BaseException:
            await self._command("Target.closeTarget", target)
            raise

    def instance_is_live(self) -> bool:
        """Read the owned child's cached exit status without probing Chrome."""
        return self.process is not None and self.process.returncode is None

    def window_is_live(self, page: BoundPage) -> bool:
        """Read cached liveness without sending a command or touching idle state."""
        return (
            self._windows.get(page.page_id) is page
            and page.page_id not in self._lost
            and self._watcher is not None
            and not self._watcher.done()
            and self.instance_is_live()
            and self.browser is not None
            and self.browser.connected
        )

    async def verify_window(self, page: BoundPage) -> bool:
        """Require an exact, current target and its original native window."""
        if not isinstance(page, _LocalPage) or not self.window_is_live(page):
            return False
        if not await self._target_exists(page.page_id):
            self._lost.add(page.page_id)
            return False
        info = await self._command("Browser.getWindowForTarget", {"targetId": page.page_id})
        if info["windowId"] != page.window_id:
            self._lost.add(page.page_id)
            return False
        return self.window_is_live(page)

    async def show_window(self, page: BoundPage) -> None:
        """Activate only this target, without changing the manager's gate."""
        if not await self.verify_window(page):
            msg = "Bound Chrome window unavailable."
            raise LocalBrowserError(msg)
        await self._command("Target.activateTarget", {"targetId": page.page_id})

    async def close_window(self, page: BoundPage) -> None:
        """Close only the owned tab, not unrelated tabs sharing its window."""
        target = page.page_id
        if self._windows.get(target) is not page:
            msg = "Unknown Chrome target."
            raise LocalBrowserError(msg)
        if self._downloads is not None:
            guids = self._downloads.unbind(target)
            await asyncio.gather(*(self._cancel_download(guid) for guid in guids))
        process = self.process
        if process is not None and process.returncode is None:
            try:
                await self._close_target(target)
            except Exception:
                if len(self._windows) != 1:
                    raise
                async with asyncio.timeout(0.5):
                    await process.wait()
        del self._windows[target]
        self._lost.discard(target)

    async def _close_target(self, target: str) -> None:
        if not await self._target_exists(target):
            return
        reply = await self._command("Target.closeTarget", {"targetId": target})
        if not reply.get("success"):
            msg = "Chrome did not close the owned target."
            raise LocalBrowserError(msg)
        while await self._target_exists(target):  # noqa: ASYNC110
            await asyncio.sleep(0.03)

    async def _target_exists(self, target: str) -> bool:
        targets = (await self._command("Target.getTargets"))["targetInfos"]
        return any(info["targetId"] == target for info in targets)

    async def stop(self) -> None:
        """Stop the child before deleting any disposable profile."""
        self._stopping = True
        try:
            try:
                if self.browser is not None:
                    with contextlib.suppress(Exception):
                        async with asyncio.timeout(1):
                            await self.browser.disconnect()
                await self._stop_child()
            finally:
                self._stopping = False
                if self._watcher is not None:
                    self._watcher.cancel()
                    await asyncio.gather(self._watcher, return_exceptions=True)
            if self._spawn_unconfirmed:
                msg = "Chrome process creation could not be confirmed."
                raise LocalBrowserError(msg)
            if self._stage is not None:
                await asyncio.to_thread(shutil.rmtree, self._stage)
            if not self.persistent:
                await asyncio.to_thread(shutil.rmtree, self.profile)
        finally:
            if self.lock is not None:
                os.close(self.lock)
                self.lock = None

    async def _stop_child(self) -> None:
        if (process := self.process) is None or process.returncode is not None:
            return
        try:
            async with asyncio.timeout(1.5):
                if self._endpoint:
                    with contextlib.suppress(Exception):
                        await self._command("Browser.close")
                else:
                    with contextlib.suppress(ProcessLookupError):
                        process.terminate()
                await process.wait()
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
            await process.wait()
