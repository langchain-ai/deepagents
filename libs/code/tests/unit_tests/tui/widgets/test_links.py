"""Unit tests for style-link click handling."""

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

import pytest

from deepagents_code._env_vars import SHOW_URL_OPEN_TOAST
from deepagents_code.tui.widgets._links import (
    _is_network_path,
    event_targets_link,
    open_checked_url_async,
    open_style_link,
    open_url_async,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from textual.app import App


def _move_event(
    *, link: str | None = None, meta: dict | None = None
) -> SimpleNamespace:
    """Build a minimal mouse-move-like event for hover tests."""
    return SimpleNamespace(style=SimpleNamespace(link=link, meta=meta or {}))


def _event_with_link(url: str) -> SimpleNamespace:
    """Build a minimal click-like event object for tests."""
    return SimpleNamespace(
        style=SimpleNamespace(link=url),
        app=SimpleNamespace(notify=MagicMock()),
        stop=MagicMock(),
    )


def _event_with_meta(meta: dict[str, str]) -> SimpleNamespace:
    """Build a minimal click event whose URL comes from style metadata."""
    return SimpleNamespace(
        style=SimpleNamespace(link=None, meta=meta),
        app=SimpleNamespace(notify=MagicMock()),
        stop=MagicMock(),
    )


async def test_open_checked_url_async_blocks_suspicious_url() -> None:
    """Async checked opening should block suspicious URLs before the browser."""
    notify = MagicMock()
    app = cast("App[None]", SimpleNamespace(notify=notify))

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        opened = await open_checked_url_async(
            "https://example.com/\u200b[admin]",
            app=app,
            notify_on_success=True,
        )

    assert opened is False
    mock_open.assert_not_called()
    notify.assert_called_once()
    args, kwargs = notify.call_args
    assert "Blocked suspicious URL" in args[0]
    assert "https://example.com/[admin]" in args[0]
    assert kwargs["severity"] == "warning"
    assert kwargs["markup"] is False


@pytest.mark.parametrize("prefix", ["//", "\\\\", "/\\", "\\/"])
def test_network_path_detection_accepts_either_separator(prefix: str) -> None:
    """Network prefixes are rejected regardless of host platform."""
    assert _is_network_path(f"{prefix}server/share")


_UNSUPPORTED_URLS = [
    "mailto:test@example.com",
    "javascript:alert(1)",
    "vscode://file/tmp/x",
    "custom-app://open?payload=1",
    "MAILTO:test@example.com",
    "example.com",
    "file://attacker.example/share/report.html",
    "file:relative/report.html",
    "//attacker.example/share/report.html",
    "#section",
]


@pytest.mark.parametrize("url", _UNSUPPORTED_URLS)
async def test_open_checked_url_async_blocks_unsupported_scheme(url: str) -> None:
    """Links with a scheme other than http or https never reach the browser."""
    notify = MagicMock()
    app = cast("App[None]", SimpleNamespace(notify=notify))

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        opened = await open_checked_url_async(url, app=app, notify_on_success=True)

    assert opened is False
    mock_open.assert_not_called()
    notify.assert_called_once()
    args, kwargs = notify.call_args
    assert "unsupported scheme" in args[0]
    assert kwargs["severity"] == "warning"
    assert kwargs["markup"] is False


@pytest.mark.parametrize("url", _UNSUPPORTED_URLS)
def test_open_style_link_blocks_unsupported_scheme(url: str) -> None:
    """Style links with a scheme other than http or https are not opened."""
    event = _event_with_link(url)

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        open_style_link(event)  # ty: ignore

    mock_open.assert_not_called()
    event.stop.assert_not_called()
    event.app.notify.assert_called_once()
    assert "unsupported scheme" in event.app.notify.call_args.args[0]


@pytest.mark.parametrize(
    "link",
    [
        lambda p: str(p),
        lambda p: p.as_uri(),
        lambda p: str(p).replace(" ", "%20"),
    ],
    ids=["path", "file-url", "percent-encoded"],
)
async def test_open_url_async_opens_local_html_file(
    tmp_path: Path, link: Callable[[Path], str]
) -> None:
    """Links to an existing local HTML file open it as a `file://` URL."""
    report = tmp_path / "pr report.html"
    report.write_text("<p>hi</p>", encoding="utf-8")
    app = cast("App[None]", SimpleNamespace(notify=MagicMock()))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        opened = await open_checked_url_async(link(report), app=app)

    assert opened is True
    mock_open.assert_called_once_with(report.resolve().as_uri())


def test_open_style_link_opens_local_html_file(tmp_path: Path) -> None:
    """Style links to a local HTML file open it as a `file://` URL."""
    report = tmp_path / "report.html"
    report.write_text("<p>hi</p>", encoding="utf-8")
    event = _event_with_link(str(report))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        open_style_link(event)  # ty: ignore

    mock_open.assert_called_once_with(report.resolve().as_uri())
    event.stop.assert_called_once()


@pytest.mark.parametrize(
    "relative_link",
    [
        "deepagents-mcp-login-cancellation/pr-8835-screenshots/after.png",
        "./deepagents-mcp-login-cancellation/pr-8835-screenshots/after.png",
        "nested/../deepagents-mcp-login-cancellation/pr-8835-screenshots/after.png",
        "deepagents-mcp-login-cancellation/pr%208835/after%20shot.png",
    ],
    ids=["bare-relative", "dot-slash", "parent-traversal", "percent-encoded"],
)
async def test_open_checked_url_async_opens_relative_local_image(
    tmp_path: Path, relative_link: str
) -> None:
    """Relative local links resolve against `app._cwd` and open as `file://` URLs."""
    plain = (
        tmp_path
        / "deepagents-mcp-login-cancellation"
        / "pr-8835-screenshots"
        / "after.png"
    )
    plain.parent.mkdir(parents=True, exist_ok=True)
    plain.write_bytes(b"\x89PNG\r\n\x1a\n")
    spaced = (
        tmp_path / "deepagents-mcp-login-cancellation" / "pr 8835" / "after shot.png"
    )
    spaced.parent.mkdir(parents=True, exist_ok=True)
    spaced.write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "nested").mkdir(exist_ok=True)

    expected = spaced if "%20" in relative_link else plain
    app = cast("App[None]", SimpleNamespace(notify=MagicMock(), _cwd=str(tmp_path)))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        opened = await open_checked_url_async(relative_link, app=app)

    assert opened is True
    mock_open.assert_called_once_with(expected.resolve().as_uri())


def test_open_style_link_opens_relative_local_file_from_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative style links fall back to process cwd when `app._cwd` is absent."""
    shot = tmp_path / "screenshots" / "after.png"
    shot.parent.mkdir()
    shot.write_bytes(b"\x89PNG\r\n\x1a\n")
    monkeypatch.chdir(tmp_path)
    event = _event_with_link("screenshots/after.png")

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        open_style_link(event)  # ty: ignore

    mock_open.assert_called_once_with(shot.resolve().as_uri())
    event.stop.assert_called_once()


@pytest.mark.parametrize(
    "link",
    [
        lambda _report: "report.html#failures",
        lambda _report: "./report.html#failures",
        lambda report: f"{report}#failures",
        lambda report: f"{report.as_uri()}#failures",
    ],
    ids=["relative", "dot-slash", "path", "file-url"],
)
async def test_open_checked_url_async_opens_section_of_local_file(
    tmp_path: Path, link: Callable[[Path], str]
) -> None:
    """Links to a section of a local page open the page with the fragment kept."""
    report = tmp_path / "report.html"
    report.write_text('<h2 id="failures">Failures</h2>', encoding="utf-8")
    app = cast("App[None]", SimpleNamespace(notify=MagicMock(), _cwd=str(tmp_path)))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        opened = await open_checked_url_async(link(report), app=app)

    assert opened is True
    mock_open.assert_called_once_with(f"{report.resolve().as_uri()}#failures")


@pytest.mark.parametrize(
    ("link", "name", "fragment"),
    [
        ("notes#1.html", "notes#1.html", ""),
        ("run#2/report.html#failures", "run#2/report.html", "#failures"),
    ],
    ids=["file-name", "directory-name"],
)
async def test_open_url_async_keeps_hash_in_local_file_names(
    tmp_path: Path, link: str, name: str, fragment: str
) -> None:
    """A `#` inside a file or directory name stays part of the path."""
    page = tmp_path / name
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text("<p>hi</p>", encoding="utf-8")
    app = cast("App[None]", SimpleNamespace(notify=MagicMock(), _cwd=str(tmp_path)))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        opened = await open_url_async(link, app=app)

    assert opened is True
    mock_open.assert_called_once_with(page.resolve().as_uri() + fragment)


@pytest.mark.parametrize(
    "relative_link",
    [
        "run.sh",
        "./run.sh",
        "screenshots/missing.png",
        "./missing.html",
        "missing.html#failures",
        "fake.png",
    ],
)
async def test_open_url_async_blocks_unrenderable_relative_local_file(
    tmp_path: Path, relative_link: str
) -> None:
    """Relative links to missing files, scripts, or script symlinks are blocked."""
    script = tmp_path / "run.sh"
    script.write_text("echo hi", encoding="utf-8")
    (tmp_path / "fake.png").symlink_to(script)
    notify = MagicMock()
    app = cast("App[None]", SimpleNamespace(notify=notify, _cwd=str(tmp_path)))

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        opened = await open_url_async(relative_link, app=app)

    assert opened is False
    mock_open.assert_not_called()
    notify.assert_called_once()
    assert "Blocked local file link" in notify.call_args.args[0]
    assert notify.call_args.kwargs["markup"] is False


async def test_open_url_async_blocks_percent_encoded_escape_from_relative_link(
    tmp_path: Path,
) -> None:
    """Percent-encoded leading slashes cannot escape `app._cwd` or smuggle UNC paths."""
    outside = tmp_path / "outside.html"
    outside.write_text("<p>hi</p>", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    app = cast("App[None]", SimpleNamespace(notify=MagicMock(), _cwd=str(workspace)))

    escaped_abs = "%2F" + str(outside).lstrip("/")
    for url in (
        escaped_abs,
        "%2F%2Fattacker.example%2Fshare%2Freport.html",
        "/%2Fattacker.example/share/report.html",
    ):
        with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
            opened = await open_url_async(url, app=app)
        assert opened is False
        mock_open.assert_not_called()


@pytest.mark.parametrize("name", ["run.sh", "missing.html", "notes"])
async def test_open_url_async_blocks_unrenderable_local_file(
    tmp_path: Path, name: str
) -> None:
    """Local links to missing or non-renderable files never reach the browser."""
    for existing in ("run.sh", "notes"):
        (tmp_path / existing).write_text("echo hi", encoding="utf-8")
    notify = MagicMock()
    app = cast("App[None]", SimpleNamespace(notify=notify))

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        opened = await open_url_async((tmp_path / name).as_uri(), app=app)

    assert opened is False
    mock_open.assert_not_called()
    notify.assert_called_once()
    assert "Blocked local file link" in notify.call_args.args[0]
    assert notify.call_args.kwargs["markup"] is False


async def test_open_url_async_blocks_unparseable_url() -> None:
    """A URL whose scheme cannot be parsed is blocked, not opened."""
    app = cast("App[None]", SimpleNamespace(notify=MagicMock()))

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        opened = await open_url_async("http://[::1", app=app)

    assert opened is False
    mock_open.assert_not_called()


@pytest.mark.parametrize("url", ["http://example.com", "HTTPS://example.com"])
async def test_open_checked_url_async_allows_web_schemes(url: str) -> None:
    """Http and https links still open, regardless of scheme case."""
    app = cast("App[None]", SimpleNamespace(notify=MagicMock()))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open", return_value=True
    ) as mock_open:
        opened = await open_checked_url_async(url, app=app)

    assert opened is True
    mock_open.assert_called_once_with(url)


async def test_open_url_async_can_toast_on_success() -> None:
    """Async link opening can opt into the same success toast."""
    notify = MagicMock()
    app = cast("App[None]", SimpleNamespace(notify=notify))

    with (
        patch.dict(os.environ, {SHOW_URL_OPEN_TOAST: "1"}),
        patch("deepagents_code.tui.widgets._links.webbrowser.open", return_value=True),
    ):
        opened = await open_url_async(
            "https://example.com",
            app=app,
            notify_on_success=True,
        )

    assert opened is True
    notify.assert_called_once()
    args, kwargs = notify.call_args
    assert args[0] == "Opening URL in default browser: https://example.com"
    assert kwargs["severity"] == "information"
    assert kwargs["markup"] is False


async def test_open_url_async_warns_on_failure() -> None:
    """Async link opening warns with the URL when the browser declines."""
    notify = MagicMock()
    app = cast("App[None]", SimpleNamespace(notify=notify))

    with patch(
        "deepagents_code.tui.widgets._links.webbrowser.open",
        return_value=False,
    ):
        opened = await open_url_async("https://example.com", app=app)

    assert opened is False
    notify.assert_called_once()
    args, kwargs = notify.call_args
    assert "https://example.com" in args[0]
    assert kwargs["severity"] == "warning"
    assert kwargs["markup"] is False


def test_event_targets_link_detects_markdown_click_action() -> None:
    """Markdown `@click=link(...)` meta actions count as links."""
    event = _move_event(meta={"@click": "link('https://example.com')"})
    assert event_targets_link(event) is True  # ty: ignore


def test_event_targets_link_detects_osc8_link() -> None:
    """A Rich `Style(link=...)` span counts as a link."""
    assert event_targets_link(_move_event(link="https://example.com")) is True  # ty: ignore


def test_event_targets_link_ignores_other_click_actions() -> None:
    """Non-link `@click` actions are not treated as links."""
    assert event_targets_link(_move_event(meta={"@click": "toggle()"})) is False  # ty: ignore


def test_event_targets_link_ignores_plain_text() -> None:
    """Plain hovered text is not a link."""
    assert event_targets_link(_move_event()) is False  # ty: ignore


def test_open_style_link_config_can_suppress_success_toast(tmp_path: Path) -> None:
    """The config file can disable success toasts when env is unset."""
    event = _event_with_link("https://example.com")
    # The resolver's user tier is the `DEFAULT_CONFIG_PATH` file that the
    # `_isolate_state_dir` fixture redirects under `tmp_path`.
    (tmp_path / "config.toml").write_text(
        "[ui]\nshow_url_open_toast = false\n", encoding="utf-8"
    )

    with (
        patch.dict(os.environ, {SHOW_URL_OPEN_TOAST: ""}),
        patch("deepagents_code.tui.widgets._links.webbrowser.open", return_value=True),
    ):
        open_style_link(event)  # ty: ignore

    event.stop.assert_called_once()
    event.app.notify.assert_not_called()


def test_open_style_link_ignores_malformed_markdown_link_action() -> None:
    """Malformed Markdown link metadata should not reach the browser opener."""
    event = _event_with_meta({"@click": "link(https://example.com)"})

    with patch("deepagents_code.tui.widgets._links.webbrowser.open") as mock_open:
        open_style_link(event)  # ty: ignore

    mock_open.assert_not_called()
    event.stop.assert_not_called()
    event.app.notify.assert_not_called()
