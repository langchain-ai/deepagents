"""Unit tests for the cheap `Static` updates."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from textual.app import App, ComposeResult
from textual.containers import Container, Vertical, VerticalScroll
from textual.content import Content
from textual.geometry import Size
from textual.widgets import Static

from deepagents_code.tui.widgets._static_update import MeasuredStatic

if TYPE_CHECKING:
    from textual.geometry import Region
    from textual.pilot import Pilot

_FIRST_SIZE = (40, 16)
_NARROW_SIZE = (28, 16)

_STEPS: tuple[str | tuple[int, int], ...] = (
    "",
    "The parser keeps ",
    "the stable blocks ",
    "and lays out only the last one again. ",
    "x" * 61 + " ",
    "tab\there\t",
    "\n",
    "\n\n",
    "日本語のテキスト ",
    "中文字符很宽 " * 4,
    "😀 👩\u200d👩\u200d👧\u200d👦 🇯🇵 ✔\ufe0f ",
    "[bold]not markup[/bold] ",
    _NARROW_SIZE,
    "after the resize ",
    "a ",
    _FIRST_SIZE,
    "b ",
    "back at the first width " * 2,
    "",
)
"""Text to append, or a terminal size to change to, one step at a time."""


class _TranscriptApp(App[None]):
    """A tree like the transcript: a stream of rows, one row holds the text."""

    CSS = """
    #messages { layout: stream; height: auto; }
    #row { height: auto; }
    .framed { border: round white; padding: 1 2; }
    .squeezed { padding: 0 14; }
    .shrunk { width: auto; }
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(), Container(id="messages"):
            yield Vertical(id="row")
            yield Static("after", id="after")


async def _settle(pilot: Pilot[None]) -> None:
    """Run frames until the layout is stable.

    A layout pass can ask for one more pass, and each frame runs one pass at
    most. A zero delay waits for the widgets and not for an idle process, so
    the many frames of these tests stay fast.
    """
    for _ in range(5):
        await pilot.pause(0)


def _screen(app: App[None], body: Static) -> tuple[Region, Region, Region, str]:
    """Return the places of the text, its row, and the next row, and the screen."""
    return (
        body.region,
        app.query_one("#row").region,
        app.query_one("#after").region,
        app.export_screenshot(),
    )


async def _stream(
    widget_cls: type[Static], variant: str
) -> list[tuple[Region, Region, Region, str]]:
    """Stream `_STEPS` into a `widget_cls` and record the screen after each step."""
    app = _TranscriptApp()
    screens = []
    async with app.run_test(size=_FIRST_SIZE) as pilot:
        body = widget_cls(Content(""), id="body", classes=variant)
        # The widget has no size yet for this update and for the first step.
        text = "before the mount "
        body.update(Content(text))
        await app.query_one("#row").mount(body)
        for step in _STEPS:
            if isinstance(step, str):
                text += step
                body.update(Content(text))
            else:
                await pilot.resize_terminal(*step)
            await _settle(pilot)
            screens.append(_screen(app, body))
    return screens


@pytest.mark.parametrize("variant", ["plain", "framed", "squeezed"])
async def test_measured_static_shows_the_same_screen_as_static(variant: str) -> None:
    """Each step gives the sizes and the screen that `Static.update` gives.

    The `squeezed` padding leaves no width for the text at the narrow size.
    """
    measured = await _stream(MeasuredStatic, variant)
    reference = await _stream(Static, variant)

    for step, got, want in zip(_STEPS, measured, reference, strict=True):
        assert got[:3] == want[:3], f"places differ after {step!r}"
        assert got[3] == want[3], f"screen differs after {step!r}"


async def test_measured_static_lays_out_only_when_the_height_changes() -> None:
    """Text that stays on the last line is painted without a layout."""
    app = _TranscriptApp()
    async with app.run_test(size=_FIRST_SIZE) as pilot:
        body = MeasuredStatic(Content("one"), id="body")
        await app.query_one("#row").mount(body)
        await _settle(pilot)
        layouts: list[object] = []
        app.screen.screen_layout_refresh_signal.subscribe(
            app, layouts.append, immediate=True
        )

        body.update(Content("one two"))
        await _settle(pilot)
        assert layouts == []
        assert "two" in app.export_screenshot()

        body.update(Content("one two" + " word" * 10))
        await _settle(pilot)
        assert layouts
        assert body.region.height == 2

        layouts.clear()
        body.update(Content("one"), layout=False)
        await _settle(pilot)
        assert layouts == []


async def test_measured_static_skips_the_layout_again_after_a_resize() -> None:
    """A resize costs one layout on the next update, and no layout after that."""
    app = _TranscriptApp()
    async with app.run_test(size=_FIRST_SIZE) as pilot:
        body = MeasuredStatic(Content("one"), id="body")
        await app.query_one("#row").mount(body)
        await _settle(pilot)
        await pilot.resize_terminal(*_NARROW_SIZE)
        await _settle(pilot)
        body.update(Content("one two"))
        await _settle(pilot)
        layouts: list[object] = []
        app.screen.screen_layout_refresh_signal.subscribe(
            app, layouts.append, immediate=True
        )

        body.update(Content("one two three"))
        await _settle(pilot)

        assert layouts == []
        assert "three" in app.export_screenshot()


async def test_measured_static_follows_the_content_width() -> None:
    """A `width: auto` widget takes the width of new text with the same height."""
    app = _TranscriptApp()
    async with app.run_test(size=_FIRST_SIZE) as pilot:
        body = MeasuredStatic(Content("a long line"), id="body", classes="shrunk")
        await app.query_one("#row").mount(body)
        await _settle(pilot)
        assert body.region.width == len("a long line")

        body.update(Content("short"))
        await _settle(pilot)

        assert body.region.width == len("short")


_THREE_NARROW_LINES = f"{'a' * 14} {'b' * 14} {'c' * 10}"
"""Text that fills one line of `_FIRST_SIZE` and three lines of 20 cells."""


@pytest.mark.parametrize(
    ("old", "new", "height", "narrow_height"),
    [
        # One line on screen before and after, a second line at the narrow width.
        ("one two three", "one two three four five six", 1, 2),
        # A second line on screen, three lines at the narrow width before and after.
        (_THREE_NARROW_LINES, f"{_THREE_NARROW_LINES} d", 2, 3),
    ],
)
async def test_measured_static_keeps_each_measured_width_correct(
    old: str, new: str, height: int, narrow_height: int
) -> None:
    """New text gets the correct height at each width that Textual measured.

    Textual keeps a size for each width that it measures, also for a width
    that is not on screen.
    """
    app = _TranscriptApp()
    async with app.run_test(size=_FIRST_SIZE) as pilot:
        body = MeasuredStatic(Content(old), id="body")
        row = app.query_one("#row")
        await row.mount(body)
        await _settle(pilot)
        narrow = Size(20, 0)
        row.get_content_height(narrow, app.size, narrow.width)

        body.update(Content(new))
        await _settle(pilot)

        assert body.region.height == height
        measured = row.get_content_height(narrow, app.size, narrow.width)
        assert measured == narrow_height
