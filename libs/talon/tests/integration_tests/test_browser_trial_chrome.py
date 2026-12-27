"""Opt-in TB-01 tests: offline, unprivileged Chrome with disposable profiles."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pytest
from aiohttp import ClientSession, web
from anyio import Path as AsyncPath
from deepagents.backends import StateBackend
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from deepagents_talon.browser_trial import BrowserTask, BrowserTrial
from deepagents_talon.browser_trial_downloads import DownloadIntake, TrialDownloads
from deepagents_talon.result_paging import ToolResultPaging

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

pytestmark = pytest.mark.skipif(not os.environ.get("TB01_CHROME"), reason="needs isolated Chrome")

_HOOKS = """<!doctype html><body><p>hooks</p><button id=change>Change</button><script>
const root = document.documentElement;
const note = kind => root.dataset.hits = (root.dataset.hits || '') + kind + ',';
const hooked = [[HTMLElement.prototype, 'innerText'], [Node.prototype, 'textContent']];
for (const [proto, name] of hooked) {
    const native = Object.getOwnPropertyDescriptor(proto, name);
    Object.defineProperty(proto, name, {
        configurable: true,
        get() { note(name); return native.get.call(this); },
        set(value) { native.set.call(this, value); },
    });
}
for (const name of ['resize', 'scroll', 'focus', 'blur', 'visibilitychange', 'pagehide']) {
    addEventListener(name, () => note(name), true);
}
new ResizeObserver(() => note('resizeObserver')).observe(document.body);
document.body.innerText;
</script></body>"""

_HTML = """<!doctype html><body>
<p id=label>{label}</p><output id=state></output>
<button id=change>Change</button><input type=file id=upload>
<a id=download href=/file>Download</a><a id=large href=/large>Large</a>
<a id=duplicate href=/file?duplicate>Duplicate</a>
<a id=interrupt href=/large?interrupt>Interrupt</a>
<a id=quota href=/large?quota>Quota</a>
<script>
const key = location.pathname.slice(1);
const paint = () => document.querySelector('#state').textContent = localStorage.shared || 'empty';
addEventListener('storage', paint); paint();
document.querySelector('#change').onclick = () => {{
    document.body.dataset.clicks = Number(document.body.dataset.clicks || 0) + 1;
    const update = () => {{ localStorage.shared = key; paint(); }};
    if (location.search === '?busy') {{
        fetch('/started/' + key, {{method:'POST'}}).then(() => {{
            update(); fetch('/effect/' + key, {{method:'POST'}});
        }});
    }} else update();
}};
</script></body>"""


@asynccontextmanager
async def _fixture(
    release_sdk=None,
) -> AsyncIterator[tuple[str, asyncio.Queue[str], asyncio.Queue[str], asyncio.Event]]:
    probe = await asyncio.create_subprocess_exec(
        "ip", "-j", "link", "show", "up", stdout=asyncio.subprocess.PIPE
    )
    links, _ = await probe.communicate()
    assert probe.returncode == 0
    assert {link["ifname"] for link in json.loads(links) if link} == {"lo"}
    started, effects = asyncio.Queue[str](), asyncio.Queue[str]()
    release_effects = asyncio.Event()

    async def signal(request: web.Request) -> web.Response:
        queue = started if request.match_info["signal"] == "started" else effects
        queue.put_nowait(request.match_info["key"])
        if queue is started:
            await release_effects.wait()
        return web.Response()

    async def sdk_hold(_: web.Request) -> web.Response:
        assert release_sdk is not None
        await release_sdk.wait()
        return web.Response()

    async def hooks(_: web.Request) -> web.Response:
        return web.Response(text=_HOOKS, content_type="text/html")

    async def page(request: web.Request) -> web.Response:
        return web.Response(
            text=_HTML.format(label=request.match_info["key"]),
            content_type="text/html",
            headers={"Cache-Control": "no-store"},
        )

    async def download(request: web.Request) -> web.Response:
        return web.Response(
            body=b"duplicate-content" if request.query else b"synthetic-download",
            headers={"Content-Disposition": "attachment; filename=trial.txt"},
        )

    async def large(request: web.Request) -> web.StreamResponse:
        piece = 1024 if "interrupt" in request.query else 16384
        count = 8 if "interrupt" in request.query else 16
        response = web.StreamResponse(
            headers={
                "Content-Disposition": "attachment; filename=oversize.txt",
                "Content-Length": str(piece * count),
            }
        )
        await response.prepare(request)
        try:
            for _ in range(count):
                await response.write(b"x" * piece)
                await asyncio.sleep(0.15)
        except ConnectionResetError:
            pass
        return response

    app = web.Application()
    app.router.add_get("/sdk-hold", sdk_hold)
    app.router.add_post("/{signal:started|effect}/{key}", signal)
    app.router.add_get("/file", download)
    app.router.add_get("/large", large)
    app.router.add_get("/hooks", hooks)
    app.router.add_get("/{key}", page)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}", started, effects, release_effects
    finally:
        release_effects.set()
        await runner.cleanup()


@asynccontextmanager
async def _chrome(profile: Path):
    assert version("stagehand") == "4.5.0"
    stagehand = import_module("stagehand")
    assert os.getuid() != 0
    assert "CI" not in os.environ
    await AsyncPath(profile).mkdir(exist_ok=True, mode=0o700)
    port_file = AsyncPath(profile / "DevToolsActivePort")
    await port_file.unlink(missing_ok=True)
    process = await asyncio.create_subprocess_exec(
        os.environ["TB01_CHROME"],
        f"--user-data-dir={profile}",
        "--remote-debugging-port=0",
        "--enable-unsafe-extension-debugging",
        "--remote-allow-origins=*",
        "--disable-background-networking",
        "--disable-component-update",
        "--no-first-run",
        *([] if os.environ.get("TB01_HEADED") else ["--headless"]),
        "about:blank",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        async with asyncio.timeout(5):
            while not await port_file.exists():
                assert process.returncode is None
                await asyncio.sleep(0.02)
        port = int((await port_file.read_text()).splitlines()[0])
        browser = await stagehand.local_browser.connect(cdp_url=f"http://127.0.0.1:{port}")
        try:
            client = await stagehand.Stagehand.create(browser=browser, logging={"level": "off"})
            try:
                async with _connect(browser) as cdp:
                    await _cdp(cdp, "Browser.setDownloadBehavior", {"behavior": "deny"})
                yield browser
            finally:
                await client.close()
        finally:
            await browser.close()
        await asyncio.wait_for(process.wait(), 5)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


@asynccontextmanager
async def _connect(browser):
    async with ClientSession() as client:
        async with client.get(browser.cdp_url + "/json/version") as response:
            url = (await response.json(content_type=None))["webSocketDebuggerUrl"]
        async with client.ws_connect(url) as connection:
            yield connection


async def _cdp(connection, method, params=None):
    await connection.send_json({"id": 1, "method": method, "params": params or {}})
    while True:
        event = await connection.receive_json()
        if event.get("id") == 1:
            return event["result"]


async def _assert_renderer_sandbox(browser):
    async with _connect(browser) as cdp:
        processes = (await _cdp(cdp, "SystemInfo.getProcessInfo"))["processInfo"]
    renderers = [process["id"] for process in processes if process["type"] == "renderer"]
    assert renderers
    for pid in renderers:
        status = await AsyncPath(f"/proc/{pid}/status").read_text()
        fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
        assert fields["NoNewPrivs"].strip() == "1"
        assert fields["Seccomp"].strip() == "2"


async def _window(browser, url):
    async with _connect(browser) as cdp:
        target = await _cdp(cdp, "Target.createTarget", {"url": url, "newWindow": True})
        target_id = target["targetId"]
        info = await _cdp(cdp, "Browser.getWindowForTarget", target)
    for _ in range(100):
        for page in await browser.context.pages():
            if page.page_id == target_id:
                await page.locator("#change").inner_text()
                return page, info["windowId"]
        await asyncio.sleep(0.02)
    pytest.fail("Stagehand never registered the Chrome window")


async def _wait_for_rendered_state(page, expected):
    await page.wait_for_function(
        "(expected) => document.querySelector('#state').textContent === expected",
        arg=expected,
        timeout=2000,
    )


async def _read(trial, task, name):
    assert await trial.call(task, name, "text") == "ok"
    return task.take_observation()


async def _through_talon(trial, task, name, operation):
    @tool
    async def browser_receipt() -> str:
        """Return the status of an explicitly bound browser operation."""
        return await trial.call(task, name, operation)

    paging = ToolResultPaging(StateBackend(), has_reader=False)
    graph = (
        StateGraph(MessagesState)
        .add_node("tools", ToolNode([browser_receipt], awrap_tool_call=paging.awrap_tool_call))
        .add_edge(START, "tools")
        .compile()
    )
    result = await graph.ainvoke(
        {
            "messages": [
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": "browser_receipt",
                            "id": f"call-{name}",
                            "args": {},
                        }
                    ],
                )
            ]
        }
    )
    assert result["messages"][-1].content == "ok"
    return task.take_observation()


async def test_explicit_main_windows_and_public_profiles(tmp_path):
    async with _fixture() as (origin, _, _, _):
        async with (
            _chrome(tmp_path / "main") as main,
            _chrome(tmp_path / "first") as first,
            _chrome(tmp_path / "second") as second,
        ):
            owner = object()
            trial = BrowserTrial(owner=owner, button="#change")
            a, b = BrowserTask(), BrowserTask()
            (page_a, window_a), (page_b, window_b) = [
                await _window(main, f"{origin}/{key}") for key in ("A", "B")
            ]
            assert window_a != window_b
            await _assert_renderer_sandbox(main)
            assert trial.bind(owner, "A", page_a, a)
            assert trial.bind(owner, "B", page_b, b)
            await main.context.set_active_page(page_b)
            for _ in range(3):
                explicit = await asyncio.gather(
                    *(page.locator("#label").inner_text() for page in (page_a, page_b))
                )
                assert explicit == ["A", "B"]
                one, two = await asyncio.gather(
                    _through_talon(trial, a, "A", "text"),
                    _through_talon(trial, b, "B", "text"),
                )
                assert one.startswith("A\n")
                assert two.startswith("B\n")
                assert await asyncio.gather(
                    _through_talon(trial, a, "A", "click"), _through_talon(trial, b, "B", "click")
                ) == [None, None]
            assert await trial.call(a, "A", "click") == "ok"
            await _wait_for_rendered_state(page_b, "A")
            assert (await _read(trial, b, "B")).split()[1] == "A"
            public_tasks = []
            for browser, key in ((first, "P1"), (second, "P2")):
                page, _ = await _window(browser, f"{origin}/{key}")
                public, task = BrowserTrial(owner=owner, button="#change"), BrowserTask()
                assert public.bind(owner, key, page, task)
                assert "empty" in await _read(public, task, key)
                assert await trial.call(task, "A", "text") == "blocked"
                public_tasks.append((public, task, key))
            assert await asyncio.gather(
                *(public.call(task, key, "click") for public, task, key in public_tasks)
            ) == ["ok", "ok"]
            for public, task, key in public_tasks:
                assert (await _read(public, task, key)).split()[1] == key
            assert (await _read(trial, a, "A")).split()[1] == "A"
            await main.context.add_cookies(
                [{"name": "tb01", "value": "synthetic", "url": origin, "expires": 2147483647}]
            )
        async with _chrome(tmp_path / "main") as restarted:
            page = await restarted.context.new_page(f"{origin}/A")
            assert await page.locator("#state").inner_text() == "A"
            assert any(
                cookie.name == "tb01" and cookie.value == "synthetic"
                for cookie in await restarted.context.cookies(origin)
            )


async def test_real_chrome_reads_do_not_run_main_world_page_hooks(tmp_path):
    async with _fixture() as (origin, _, _, _), _chrome(tmp_path / "hooks") as browser:
        owner, task = object(), BrowserTask()
        trial = BrowserTrial(owner=owner, button="#change")
        page, _ = await _window(browser, f"{origin}/hooks")
        assert trial.bind(owner, "hooks", page, task)
        frames = "new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
        hits = "document.documentElement.dataset.hits"
        await page.evaluate(frames)
        baseline = await page.evaluate(hits)
        assert baseline.startswith("innerText,")
        assert await trial.call(task, "hooks", "text") == "ok"
        assert task.take_observation().split() == ["hooks", "Change"]
        assert await trial.call(task, "hooks", "image") == "ok"
        assert task.take_observation().startswith(b"\x89PNG")
        await page.evaluate(frames)
        assert await page.evaluate(hits) == baseline
        assert await trial.pause(owner)


async def test_real_chrome_interactive_handoff_after_open_and_click(tmp_path):
    async with (
        _fixture() as (origin, _, _, _),
        _chrome(tmp_path / "main") as main,
        _chrome(tmp_path / "public") as public,
    ):
        owner = object()
        trial = BrowserTrial(owner=owner, button="#change")
        a, b, p = BrowserTask(), BrowserTask(), BrowserTask()

        async def open_a():
            nonlocal opened
            opened = await _window(main, f"{origin}/A")
            return opened[0]

        opened = None
        assert await trial.open_window(owner, "A", a, open_a) == "ok"
        page_a, window_a = opened
        page_b, window_b = await _window(main, f"{origin}/B")
        page_p, _ = await _window(public, f"{origin}/P")
        assert window_a != window_b
        assert trial.bind(owner, "B", page_b, b)
        public_trial = BrowserTrial(owner=owner, button="#change")
        assert public_trial.bind(owner, "P", page_p, p)
        await main.context.set_active_page(page_b)
        reads = [trial.call(a, "A", "text"), trial.call(b, "B", "image")]
        assert await asyncio.gather(*reads) == ["ok", "ok"]
        assert a.take_observation().split()[:2] == ["A", "empty"]
        assert b.take_observation().startswith(b"\x89PNG")
        assert await trial.call(a, "A", "click") == "ok"
        assert await trial.call(b, "B", "text") == "ok"
        assert not await trial.pause(object())
        assert await trial.pause(owner)
        assert b.take_observation() is None
        assert await trial.call(a, "A", "click") == "blocked"
        assert await trial.call(b, "B", "text") == "blocked"
        assert await trial.open_window(owner, "C", a, main.context.new_page) == "blocked"
        assert await public_trial.call(p, "P", "click") == "ok"
        await page_b.goto(f"{origin}/human-B")
        await page_b.locator("#change").click()
        await _wait_for_rendered_state(page_a, "human-B")
        assert not trial.resume(object())
        assert a.take_observation() is None
        assert trial.resume(owner)
        assert await trial.call(a, "A", "click") == "blocked"
        assert await trial.call(b, "B", "click") == "blocked"
        assert (await _read(trial, a, "A")).split()[:2] == ["A", "human-B"]
        assert await trial.call(b, "B", "click") == "blocked"
        assert (await _read(trial, b, "B")).split()[:2] == ["human-B", "human-B"]
        assert (await _read(public_trial, p, "P")).split()[1] == "P"
        for page in (page_a, page_b):
            assert await page.evaluate("document.body.dataset.clicks") == "1"
        assert await trial.call(a, "A", "click") == "ok"
        await _wait_for_rendered_state(page_b, "A")
        assert await trial.call(b, "B", "click") == "ok"
        await _wait_for_rendered_state(page_a, "human-B")
        for page in (page_a, page_b):
            assert await page.evaluate("document.body.dataset.clicks") == "2"


async def test_real_chrome_drains_commands_not_delayed_page_effects(tmp_path):
    release_sdk = asyncio.Event()
    async with (
        _fixture(release_sdk) as (origin, started, effects, release_effects),
        _chrome(tmp_path / "main") as main,
        _chrome(tmp_path / "public") as public,
    ):
        owner = object()
        trial = BrowserTrial(owner=owner, button="#change")
        a, b, p = BrowserTask(), BrowserTask(), BrowserTask()
        page_a, _ = await _window(main, f"{origin}/A?busy")
        page_b, _ = await _window(main, f"{origin}/B")
        page_p, _ = await _window(public, f"{origin}/P")
        held_b = _HeldPage(page_b)
        assert trial.bind(owner, "A", page_a, a)
        assert trial.bind(owner, "B", held_b, b)
        public_trial = BrowserTrial(owner=owner, button="#change")
        assert public_trial.bind(owner, "P", page_p, p)
        try:
            assert await trial.call(a, "A", "click") == "ok"
            assert await asyncio.wait_for(started.get(), 2) == "A"
            read = asyncio.create_task(trial.call(b, "B", "text"))
            await asyncio.wait_for(held_b.read.wait(), 2)
            pause = asyncio.create_task(trial.pause(owner))
            await asyncio.sleep(0)
            assert await trial.call(a, "A", "text") == "blocked"
            assert await trial.open_window(owner, "C", a, main.context.new_page) == "blocked"
            assert await public_trial.call(p, "P", "click") == "ok"
            assert not pause.done()
            release_sdk.set()
            assert await pause
            assert await read == "blocked"
            assert held_b.read_returned.is_set()
            assert b.take_observation() is None
            assert effects.empty()
            release_effects.set()
            assert await asyncio.wait_for(effects.get(), 2) == "A"
            assert not await trial.pause(owner)
            assert await trial.call(b, "B", "text") == "blocked"
            assert trial.resume(owner)
            await _wait_for_rendered_state(page_b, "A")
            assert (await _read(trial, b, "B")).split()[1] == "A"
            assert (await _read(public_trial, p, "P")).split()[1] == "P"
        finally:
            release_sdk.set()


class _HeldPage:
    def __init__(self, page) -> None:
        self.page = page
        self.page_id = page.page_id
        self.read = asyncio.Event()
        self.read_returned = asyncio.Event()

    def locator(self, selector):
        return _HeldLocator(self, self.page.locator(selector))

    async def screenshot(self):
        return await self.page.screenshot()


class _HeldLocator:
    def __init__(self, page, locator) -> None:
        self.page, self.locator = page, locator

    async def inner_text(self):
        value = await self.locator.inner_text()
        self.page.read.set()
        assert await self.page.page.evaluate("fetch('/sdk-hold').then(r => r.ok)")
        self.page.read_returned.set()
        return value

    async def click(self):
        await self.locator.click()
        assert await self.page.page.evaluate("fetch('/sdk-hold').then(r => r.ok)")


@pytest.mark.parametrize("interruption", ["cancel", "timeout"])
async def test_real_chrome_busy_main_and_public_continuation(tmp_path, interruption):
    release_sdk = asyncio.Event()
    async with (
        _fixture(release_sdk) as (origin, started, effects, release_effects),
        _chrome(tmp_path / "main") as main,
        _chrome(tmp_path / "public") as public,
    ):
        owner = object()
        trial = BrowserTrial(owner=owner, button="#change", timeout=2)
        a, b, c, p = BrowserTask(), BrowserTask(), BrowserTask(), BrowserTask()
        page_a, _ = await _window(main, f"{origin}/A?busy")
        page_b, _ = await _window(main, f"{origin}/B?busy")
        page_c, _ = await _window(main, f"{origin}/C")
        page_p, _ = await _window(public, f"{origin}/P")
        held_c = _HeldPage(page_c)
        for key, page, task in (
            ("A", _HeldPage(page_a), a),
            ("B", _HeldPage(page_b), b),
            ("C", held_c, c),
        ):
            assert trial.bind(owner, key, page, task)
        public_trial = BrowserTrial(owner=owner, button="#change")
        assert public_trial.bind(owner, "P", page_p, p)
        await main.context.set_active_page(page_b)
        async with asyncio.TaskGroup() as group:
            try:
                call_a = group.create_task(trial.call(a, "A", "click"))
                assert await asyncio.wait_for(started.get(), 1.5) == "A"
                call_b = group.create_task(trial.call(b, "B", "click"))
                read = group.create_task(trial.call(c, "C", "text"))
                assert await asyncio.wait_for(started.get(), 1.5) == "B"
                await asyncio.wait_for(held_c.read.wait(), 1.5)
                assert not any(call.done() for call in (call_a, call_b, read))
                if interruption == "cancel":
                    call_a.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await call_a
                else:
                    assert await call_a == "timeout"
                release_sdk.set()
                if interruption == "cancel":
                    assert await call_b == "blocked"
                    assert await read == "blocked"
                else:
                    assert await call_b in {"blocked", "timeout"}
                    assert await read in {"blocked", "timeout"}
                await asyncio.wait_for(held_c.read_returned.wait(), 1)
                assert c.take_observation() is None
                assert not await trial.pause(owner)
                assert effects.empty()
                await _assert_main_blocked(trial, owner, main, (a, b, c), page_p)
                assert await public_trial.call(p, "P", "click") == "ok"
                assert (await _read(public_trial, p, "P")).split()[1] == "P"
                release_effects.set()
                assert {await asyncio.wait_for(effects.get(), 2) for _ in range(2)} == {"A", "B"}
                assert not await trial.pause(owner)
                await _assert_main_blocked(trial, owner, main, (a, b, c), page_p)
            finally:
                release_sdk.set()


async def _assert_main_blocked(trial, owner, browser, tasks, unbound_page):
    a, b, c = tasks
    assert not trial.resume(owner)
    assert await trial.open_window(owner, "D", a, browser.context.new_page) == "blocked"
    assert not trial.bind(owner, "D", unbound_page, BrowserTask())
    assert await trial.call(b, "B", "click") == "blocked"
    assert await trial.call(c, "C", "text") == "blocked"


async def _receive_download(browser, cdp, url, intake, staging):
    begin = await cdp.receive_json()
    assert begin["method"] == "Browser.downloadWillBegin"
    info = begin["params"]
    assert info["url"] == url
    guid = info["guid"]
    assert intake.begin(guid, info["frameId"], info["suggestedFilename"])
    reason = None
    high_water = 0
    while True:
        event = await cdp.receive_json()
        assert event["method"] == "Browser.downloadProgress"
        progress = event["params"]
        assert progress["guid"] == guid
        state, received = progress["state"], progress["receivedBytes"]
        result = intake.progress(guid, state=state, received=received)
        partial = staging / f"{guid}.crdownload"
        if state == "inProgress":
            with suppress(FileNotFoundError):
                high_water = max(high_water, partial.stat().st_size)
        if state != "inProgress":
            assert not partial.exists()
            return state, result, reason, high_water
        if (
            reason is None
            and not url.endswith("?quota")
            and (result == "cancel" or (url.endswith("?interrupt") and high_water))
        ):
            reason = "copy-limit" if result == "cancel" else "interrupted"
            async with _connect(browser) as control:
                await _cdp(control, "Browser.cancelDownload", {"guid": guid})


async def test_real_chrome_completed_download_and_upload_denial(tmp_path):
    async with _fixture() as (origin, _, _, _):
        for scope in ("main", "first", "second"):
            with TemporaryDirectory(dir=os.environ["TB01_STAGING"]) as stage:
                async with _chrome(tmp_path / (scope + "-profile")) as browser:
                    await _test_transfers(browser, tmp_path / scope, origin, Path(stage))


async def _test_transfers(browser, root, origin, staging):
    root.mkdir()
    capacity = os.statvfs(staging)
    assert capacity.f_blocks * capacity.f_frsize == 65536
    retained = root / "retained"
    downloads = TrialDownloads(retained, limit=8192)
    owner = object()
    async with _connect(browser) as cdp:
        await _cdp(
            cdp,
            "Browser.setDownloadBehavior",
            {
                "behavior": "allowAndName",
                "downloadPath": str(staging),
                "eventsEnabled": True,
            },
        )
        fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
        try:
            intake = DownloadIntake(fd)
            for name, path in (
                ("download", "/file"),
                ("duplicate", "/file?duplicate"),
                ("interrupt", "/large?interrupt"),
                ("large", "/large"),
                ("quota", "/large?quota"),
            ):
                task = BrowserTask()
                trial = BrowserTrial(owner=owner, button=f"#{name}")
                page, _ = await _window(browser, f"{origin}/transfer")
                assert trial.bind(owner, name, page, task)
                assert intake.bind(page.page_id, downloads)
                if name == "download":
                    selector = 'document.querySelector("#upload").files.length'
                    assert await page.evaluate(selector) == 0
                    assert await trial.call(task, name, "page_upload") == "denied"
                    assert await trial.call(task, name, "locator_upload") == "denied"
                    assert await page.evaluate(selector) == 0
                assert await trial.call(task, name, "click") == "ok"
                state, result, reason, high_water = await _receive_download(
                    browser,
                    cdp,
                    origin + path,
                    intake,
                    staging,
                )
                if name == "download":
                    assert (state, result, reason) == ("completed", "stored", None)
                elif name == "duplicate":
                    assert (state, result, reason) == ("completed", "discard", None)
                elif name == "interrupt":
                    assert (state, result, reason) == ("canceled", "discard", "interrupted")
                    assert 0 < high_water < 8192
                elif name == "large":
                    assert (state, result, reason) == ("canceled", "discard", "copy-limit")
                    assert high_water > 8192
                else:
                    assert (state, result, reason) == ("canceled", "discard", None)
                    assert 8192 < high_water <= 65536
                assert await page.url() == f"{origin}/transfer"
        finally:
            os.close(fd)
    assert [file.name for file in retained.iterdir()] == ["trial.txt"]
    assert (retained / "trial.txt").read_bytes() == b"synthetic-download"


async def test_real_chrome_oversize_observations_never_enter_receipts(tmp_path, caplog):
    async with _fixture() as (origin, _, _, _), _chrome(tmp_path / "privacy") as browser:
        owner, task = object(), BrowserTask()
        trial = BrowserTrial(owner=owner, button="#change")
        page, _ = await _window(browser, f"{origin}/privacy")
        assert trial.bind(owner, "privacy", page, task)
        assert await trial.call(task, "privacy", "image") == "ok"
        assert task.take_observation().startswith(b"\x89PNG")
        await page.evaluate("""(() => {
            document.body.textContent = 'TB01_SYNTHETIC_TEXT'.repeat(5000);
            const c = document.createElement('canvas'); c.width = c.height = 400;
            const ctx = c.getContext('2d'); const im = ctx.createImageData(400, 400);
            for(let i = 0, n = 42; i < im.data.length; i += 4) {
                n = (1664525 * n + 1013904223) >>> 0;
                im.data.set([n >>> 24, n >>> 16 & 255, n >>> 8 & 255, 255], i);
            }
            ctx.putImageData(im, 0, 0); document.body.prepend(c);
        })()""")
        assert await trial.call(task, "privacy", "text") == "oversize"
        assert await trial.call(task, "privacy", "image") == "oversize"
        assert task.take_observation() is None
        assert "TB01_SYNTHETIC_TEXT" not in caplog.text
