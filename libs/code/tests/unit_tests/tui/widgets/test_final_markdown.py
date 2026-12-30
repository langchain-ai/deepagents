"""Tests for the one-widget renderer of assistant replies."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest
from rich.segment import Segment
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.geometry import Offset
from textual.selection import Selection
from textual.widgets import Markdown, Static

from deepagents_code.tui.widgets.final_markdown import FinalMarkdown, _widget
from deepagents_code.tui.widgets.final_markdown._stream import StreamLayout
from deepagents_code.tui.widgets.messages import AssistantMessage

if TYPE_CHECKING:
    from textual.widget import Widget

_CORPUS = {
    "paragraphs": (
        "Hello **bold**, *em*, ~~gone~~, `code`, and a [link](https://e.com/x)"
        " that wraps across a long line.\n\nSecond paragraph\nwith a softbreak  \n"
        "and a hard break."
    ),
    "headings": (
        "# A title long enough to wrap at narrow widths\n\n## Sub\n\n### Three\n\n"
        "text\n\n#### Four\n\n##### Five\n\n###### Six\n\nend"
    ),
    "setext_headings": "Title\n=====\n\ntext\n\nSub title\n---\n\nend",
    "nested_lists": (
        "- a\n- b with a long line of text that needs to wrap at narrow widths\n"
        "  - nested\n    - deeper\n      1. ordered\n      2. again\n\n"
        "1. one\n2. two\n\n   loose paragraph\n\n10. ten\n11. eleven\n\n"
        "-\n- after empty"
    ),
    "fences": (
        "Run:\n\n```python\ndef f(x):\n    return x  # a long trailing comment that"
        " overflows narrow widths for certain\n\n\tindented = 1\n```\n\n"
        "    indented code block\n\nafter"
    ),
    "tables": (
        "| Option | Cost | Notes |\n| --- | --- | --- |\n"
        "| Markdown | 38 nodes | a much longer note that will need to wrap |\n"
        "| Static | 1 node | needs `Content` and [a link](https://x.y) |\n\nafter"
    ),
    "quotes": "> one\n> still one\n>\n> two\n>\n> - item\n>\n> > nested\n\nafter",
    "rules": "above\n\n---\n\nbelow\n\n***",
    "html": "<div>\nhtml block\n</div>\n\ninline <b>bold</b> html\n\nend",
    "reference_links": "See [docs][ref] and ![img](http://i.png).\n\n[ref]: https://e.com",
    "mixed": (
        "- item with fence:\n\n  ```\n  code in list\n  ```\n\n- item with quote\n\n"
        "  > q\n\n# Heading after list\n\n| a |\n|---|\n\n- last"
    ),
    "long_word": "averyveryveryveryveryveryveryveryveryveryverylongword and more",
    "ends_with_fence": "para\n\n```\ncode\n```",
    "ends_with_heading": "para\n\n## End",
    "wide_characters": "中文字符测试 一些宽字符的文本",
}
"""Markdown covering every block type `FinalMarkdown` lays out."""


_TEXTUAL_CSS = """
.textual {
    height: auto;
    padding: 0 1;
    margin: 0 0 1 0;
}
.textual Markdown {
    padding: 0;
    margin: 0;
}
.textual Markdown > MarkdownBlock:last-child {
    margin-bottom: 0;
}
.textual MarkdownFence {
    overflow-x: hidden;
}
.textual MarkdownFence > Label {
    width: 1fr;
    text-wrap: nowrap;
    text-overflow: fold;
}
"""
"""Textual's `Markdown` in a box like a message's, which is the look to copy.

The last block has no bottom margin, and long fence lines fold.
"""


def _textual(source: str, name: str) -> Vertical:
    """Return Textual's `Markdown` of `source` in a box like a message's."""
    markdown = Markdown(source, open_links=False)
    return Vertical(markdown, classes="textual", id=f"textual-{name}")


class _ReplyApp(App[None]):
    CSS = _TEXTUAL_CSS

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            for name, source in _CORPUS.items():
                yield _textual(source, name)
                yield AssistantMessage(id=f"reply-{name}")


def _screen_lines(app: App[None], widget: Widget) -> list[str]:
    region = widget.region
    strips = app.screen._compositor.render_strips()
    return [
        "".join(segment.text for segment in strip)[region.x : region.right].rstrip()
        for strip in strips[region.y : region.bottom]
    ]


@pytest.mark.parametrize("width", [32, 57, 100])
@pytest.mark.parametrize("theme", ["textual-dark", "ansi-dark"])
async def test_reply_matches_textual_markdown(width: int, theme: str) -> None:
    """A reply shows the same rows as Textual's `Markdown`, streamed and finished.

    Equal rows mean equal heights, so the transcript does not jump when a
    reply finishes. Setting the theme after mount also checks that an ANSI
    theme switch re-lays out fences.
    """
    app = _ReplyApp()
    async with app.run_test(size=(width, 2000)) as pilot:
        app.theme = theme
        replies = {
            name: app.query_one(f"#reply-{name}", AssistantMessage) for name in _CORPUS
        }
        for name, reply in replies.items():
            await reply.append_content(_CORPUS[name])
        await pilot.pause()
        textual = {
            name: _screen_lines(app, app.query_one(f"#textual-{name}"))
            for name in _CORPUS
        }
        for name, reply in replies.items():
            assert textual[name], name
            assert _screen_lines(app, reply) == textual[name], name

        for reply in replies.values():
            await reply.stop_stream()
        await pilot.pause()

        for name, reply in replies.items():
            assert _screen_lines(app, reply) == textual[name], name


class _FinalApp(App[None]):
    def __init__(self, source: str) -> None:
        super().__init__()
        self.source = source

    def compose(self) -> ComposeResult:
        yield FinalMarkdown(self.source)


async def test_encoded_link_opens_original_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Clicking a finished link preserves encoded URL delimiters."""
    url = "https://example.com/a%2Fb?q=a%26b%23c&signature=x%3Dy"
    opener = AsyncMock(return_value=True)
    monkeypatch.setattr(
        "deepagents_code.tui.widgets.final_markdown._widget.open_checked_url_async",
        opener,
    )
    app = _FinalApp(f"[Open]({url})")
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.click(FinalMarkdown, offset=(1, 0))
        await pilot.pause()
        opener.assert_awaited_once_with(url, app=app, notify_on_success=True)


async def test_hover_shows_link_destination_then_clears_on_plain_text() -> None:
    """A tooltip follows the hovered link rather than the whole message."""
    first_url = "https://example.com/a%2Fb?q=a%26b"
    second_url = "https://example.org/guide"
    app = _FinalApp(f"[Docs]({first_url}) and [Guide]({second_url})")
    app.TOOLTIP_DELAY = 0.01
    async with app.run_test(tooltips=True) as pilot:
        tooltip = app.screen.query_one("#textual-tooltip", Static)
        assert not tooltip.display

        for x, url in [(1, first_url), (10, second_url)]:
            await pilot.hover(FinalMarkdown, offset=(x, 0))
            await pilot.pause(0.05)
            assert tooltip.display
            assert str(tooltip.render()) == url

        await pilot.hover(FinalMarkdown, offset=(6, 0))
        await pilot.pause(0.05)
        assert not tooltip.display


@pytest.mark.parametrize("width", [6, 12, 17])
@pytest.mark.parametrize("theme", ["textual-dark", "ansi-dark"])
async def test_wide_code_preserves_rendered_and_copied_characters(
    width: int, theme: str
) -> None:
    """Code folds at cell boundaries without losing wide characters."""
    code = "中文字符测试一些宽字符的文本用于测试换行\nprint('中文e\u0301')"
    app = _FinalApp(f"```python\n{code}\n```")
    async with app.run_test(size=(width, 100)) as pilot:
        app.theme = theme
        await pilot.pause()
        widget = app.query_one(FinalMarkdown)
        rows = widget.rows_for(width)
        assert all(row.cell_length <= width for row in rows)
        assert "".join(row.text for row in rows) == code.replace("\n", "")
        assert "".join(line.strip() for line in _screen_lines(app, widget)) == (
            code.replace("\n", "")
        )
        assert widget.get_selection(Selection(None, None)) == (code, "\n")


async def test_copy_rejoins_wrapped_lines_and_drops_padding() -> None:
    """Copied text reads like the reply, not like its wrapped layout."""
    source = (
        "A paragraph that wraps across several rows of this narrow widget.\n\n"
        "- item that also wraps onto a second row\n  - nested\n\n"
        "```\nshort\nabcdefghijklmnopqrstuvwxyz0123456789\n```\n\n## Done"
    )
    app = _FinalApp(source)
    async with app.run_test(size=(24, 40)) as pilot:
        await pilot.pause()
        widget = app.query_one(FinalMarkdown)

        copied = widget.get_selection(Selection(None, None))

    expected = (
        "A paragraph that wraps across several rows of this narrow widget.\n\n"
        "• item that also wraps onto a second row\n▪ nested\n\n"
        "short\nabcdefghijklmnopqrstuvwxyz0123456789\n\nDone"
    )
    assert copied == (expected, "\n")


async def test_partial_selection_copies_only_selected_text() -> None:
    """A drag inside one wrapped paragraph copies just the selected span."""
    app = _FinalApp("alpha beta gamma delta")
    async with app.run_test(size=(12, 10)) as pilot:
        await pilot.pause()
        widget = app.query_one(FinalMarkdown)
        assert widget.selectable_text.splitlines() == ["alpha beta", "gamma delta"]

        copied = widget.get_selection(
            Selection.from_offsets(Offset(6, 0), Offset(5, 1))
        )

    assert copied == ("beta gamma", "\n")


@pytest.mark.parametrize("streaming", [False, True])
async def test_triple_click_selects_one_markdown_block(streaming: bool) -> None:
    paragraph = "A long paragraph that wraps across several rows."
    command = "printf '%s\\n' 'one two three four five' \\\n  'six seven'"
    source = f"{paragraph}\n\n```sh\n{command}\n```\n\nA different paragraph."
    app = _FinalApp("" if streaming else source)
    async with app.run_test(size=(24, 20)) as pilot:
        widget = app.query_one(FinalMarkdown)
        if streaming:
            widget.append(source)
        await pilot.pause()
        await pilot.triple_click(FinalMarkdown, offset=(3, 1))
        assert app.screen.get_selected_text() == paragraph

        last_command_row = next(
            y for y, row in enumerate(widget.rows_for(24)) if "six seven" in row.text
        )
        await pilot.triple_click(FinalMarkdown, offset=(5, last_command_row))
        assert app.screen.get_selected_text() == command


class _OneReplyApp(App[None]):
    CSS = _TEXTUAL_CSS

    def __init__(self, source: str) -> None:
        super().__init__()
        self.source = source

    def compose(self) -> ComposeResult:
        yield _textual(self.source, "reply")
        yield AssistantMessage()


def _backgrounds(app: App[None], widget: Widget) -> list[list[str]]:
    region = widget.content_region
    strips = app.screen._compositor.render_strips()
    rows = []
    for strip in strips[region.y : region.bottom]:
        styles = [
            next(iter(strip.crop(x, x + 1))).style
            for x in range(region.x, region.right)
        ]
        rows.append([str(style.bgcolor if style else None) for style in styles])
    return rows


async def test_light_theme_backgrounds_match_textual_markdown() -> None:
    """Fences and tables keep Textual's light `white 30%` background."""
    source = "```\ncode\n```\n\n| a |\n|---|\n| 1 |\n\nend"
    app = _OneReplyApp(source)
    async with app.run_test(size=(30, 40)) as pilot:
        app.theme = "textual-light"
        reply = app.query_one(AssistantMessage)
        await reply.append_content(source)
        await pilot.pause()
        textual = _backgrounds(app, app.query_one(".textual"))
        assert _backgrounds(app, reply) == textual

        await reply.stop_stream()
        await pilot.pause()

        assert _backgrounds(app, reply) == textual


class _StreamApp(App[None]):
    """A reply that streams, beside a column for a finished reply to match."""

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield FinalMarkdown(id="stream")
            yield Vertical(id="finished")


async def _finished(app: App[None], source: str) -> FinalMarkdown:
    """Mount a new widget of `source`, which never streamed, beside the stream."""
    column = app.query_one("#finished")
    await column.remove_children()
    widget = FinalMarkdown(source)
    await column.mount(widget)
    return widget


def _cells(app: App[None], widget: Widget) -> list[list[Segment]]:
    """Return the text and styles that the screen shows for each row of `widget`."""
    region = widget.region
    strips = app.screen._compositor.render_strips()
    return [
        list(Segment.simplify(strip.crop(region.x, region.right)))
        for strip in strips[region.y : region.bottom]
    ]


class _OffscreenReplyApp(App[None]):
    CSS = "#spacer { height: 60; }"

    def compose(self) -> ComposeResult:
        with VerticalScroll():
            yield Static("above the reply", id="spacer")
            yield FinalMarkdown(_CORPUS["fences"], id="reply")


@pytest.mark.parametrize("change", ["none", "ansi", "resize", "source"])
async def test_offscreen_reply_after_palette_switch(
    change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep old heights offscreen, but draw fresh rows and honor geometry changes."""
    app = _OffscreenReplyApp()
    async with app.run_test(size=(80, 48)) as pilot:
        scroller = app.query_one(VerticalScroll)
        reply = app.query_one("#reply", FinalMarkdown)
        await pilot.pause()
        old_height = reply.size.height
        assert old_height > 0
        assert reply.region.y >= app.size.height
        measure = Mock(wraps=_widget.layout)
        monkeypatch.setattr(_widget, "layout", measure)

        app.theme = "textual-light"
        app.screen.refresh(layout=True)
        await pilot.pause()
        assert reply.size.height == old_height
        measure.assert_not_called()

        if change == "ansi":
            app.theme = "ansi-dark"
        elif change == "resize":
            await pilot.resize_terminal(40, 48)
        elif change == "source":
            reply.update("One line")
        await pilot.pause()

        fresh = FinalMarkdown(reply.source)
        await scroller.mount(fresh)
        await pilot.pause()
        assert reply.size.height == fresh.size.height
        assert (reply.size.height == old_height) == (change == "none")

        scroller.scroll_end(animate=False, immediate=True)
        await pilot.pause()
        assert _cells(app, reply)
        assert _cells(app, reply) == _cells(app, fresh)


_STREAMS = {
    **{name: source for name, source in _CORPUS.items() if name != "reference_links"},
    "crlf_line_ends": _CORPUS["mixed"].replace("\n", "\r\n"),
    "ends_with_html": "# Title\n\npara\n\n<div>\nhtml block\n</div>\n",
    "unused_definition": "para\n\n[unused]: https://e.com\n\nend",
    # The next line changes the colors of `x = '''`, but not its text.
    "restyled_code": "```python\nx = '''\ny\n'''\n```\n",
}
"""Replies to stream line by line.

`reference_links` is not here: a definition that arrives later reaches the
text before it only when the stream ends.
"""


@pytest.mark.parametrize("name", _STREAMS)
async def test_stream_paints_like_a_finished_reply(name: str) -> None:
    """Every line that arrives leaves the screen as a finished reply shows it."""
    app = _StreamApp()
    async with app.run_test(size=(64, 200)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        text = ""
        for line in _STREAMS[name].splitlines(keepends=True):
            text += line
            stream.append(line)
            finished = await _finished(app, text)
            await pilot.pause()
            assert _cells(app, stream) == _cells(app, finished), text

        stream.update(text)
        await pilot.pause()
        assert _cells(app, stream) == _cells(app, finished)


@pytest.mark.parametrize(
    "source",
    ["alpha\n\nBETA\n\ngamma", "alpha\n\nbeta\n\ngamma\n\ndelta", "alpha"],
    ids=["same_height", "taller", "shorter"],
)
async def test_update_repaints_a_finished_reply(source: str) -> None:
    """A finished reply that takes a new source shows it as a new widget does."""
    app = _StreamApp()
    async with app.run_test(size=(64, 20)) as pilot:
        reply = app.query_one("#stream", FinalMarkdown)
        reply.update("alpha\n\nbeta\n\ngamma")
        await pilot.pause()

        reply.update(source)
        finished = await _finished(app, source)
        await pilot.pause()

        assert _cells(app, reply) == _cells(app, finished)


async def test_stream_follows_theme_and_width_changes() -> None:
    """A theme switch or a resize in the middle of a stream draws every row again."""
    names = ("fences", "tables", "nested_lists")
    lines = "\n\n".join(_CORPUS[name] for name in names).splitlines(keepends=True)
    app = _StreamApp()
    async with app.run_test(size=(80, 200)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        text = ""
        for index, line in enumerate(lines):
            if index == len(lines) // 3:
                app.theme = "textual-light"
            if index == 2 * len(lines) // 3:
                await pilot.resize_terminal(50, 200)
            text += line
            stream.append(line)
            finished = await _finished(app, text)
            await pilot.pause()
            assert _cells(app, stream) == _cells(app, finished), text


async def test_component_styles_follow_the_reply_and_theme() -> None:
    """An ancestor selector colors only its own reply, even after a theme switch."""
    from textual.color import Color

    class StyledReplies(App[None]):
        CSS = ".marked FinalMarkdown > .strong { color: $primary; }"

        def compose(self) -> ComposeResult:
            with Vertical(classes="marked"):
                yield FinalMarkdown("**marked**")
            yield FinalMarkdown("**plain**")

    app = StyledReplies()
    async with app.run_test() as pilot:
        marked, plain = app.query(FinalMarkdown)
        for theme in ("textual-dark", "textual-light", "ansi-dark"):
            app.theme = theme
            await pilot.pause()
            styled = _cells(app, marked)[0][0].style
            normal = _cells(app, plain)[0][0].style
            assert styled is not None
            assert styled.bold
            assert normal is not None
            assert normal.bold
            assert (
                styled.color
                == Color.parse(app.get_css_variables()["primary"]).rich_color
            )
            assert normal.color != styled.color


async def test_theme_with_new_accents_repaints_kept_rows() -> None:
    """A theme that changes only accent colors draws the rows again."""
    app = _StreamApp()
    async with app.run_test(size=(64, 40)) as pilot:
        accents = replace(
            app.current_theme,
            name="accents",
            primary="#ff0000",
            secondary="#00ff00",
            warning="#ffff00",
        )
        app.register_theme(accents)
        stream = app.query_one("#stream", FinalMarkdown)
        stream.append(_CORPUS["tables"])
        stream.append("\n\n- item\n\n---\n")
        await pilot.pause()
        before = _cells(app, stream)

        app.theme = "accents"
        finished = await _finished(app, stream.source)
        await pilot.pause()

        assert _cells(app, stream) == _cells(app, finished)
        assert _cells(app, stream) != before


async def test_own_style_change_repaints_kept_rows() -> None:
    """A style set on the widget itself draws the rows again."""
    app = _StreamApp()
    async with app.run_test(size=(64, 20)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        stream.append("alpha\n\nbeta")
        await pilot.pause()

        stream.styles.color = "#ff0000"
        finished = await _finished(app, stream.source)
        finished.styles.color = "#ff0000"
        await pilot.pause()

        assert _cells(app, stream) == _cells(app, finished)


async def test_selection_shows_while_the_reply_streams() -> None:
    """Selected cells are highlighted in a streaming reply, and only while selected."""
    app = _StreamApp()
    async with app.run_test(size=(64, 20)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        stream.append("alpha beta\n\ngamma")
        await pilot.pause()
        plain = _backgrounds(app, stream)[0]
        assert len(set(plain)) == 1

        await pilot.mouse_down(stream, offset=(6, 0))
        await pilot.hover(stream, offset=(10, 0))
        await pilot.mouse_up(stream, offset=(10, 0))
        await pilot.pause()
        selected = _backgrounds(app, stream)[0]
        assert selected[6] != plain[6]
        assert selected == plain[:6] + [selected[6]] * 4 + plain[10:]

        stream.append(" delta")
        await pilot.pause()
        assert _screen_lines(app, stream) == ["alpha beta", "", "gamma delta"]
        assert _backgrounds(app, stream)[0] == selected

        app.screen.clear_selection()
        await pilot.pause()
        assert _backgrounds(app, stream)[0] == plain


async def test_link_drawn_during_a_drag_keeps_its_style() -> None:
    """A link that arrives while the user drags a selection is drawn as a link.

    Textual styles links after a render, but not during a drag. A row drawn
    during a drag keeps its strip, so it must not lose the link style.
    """
    app = _StreamApp()
    async with app.run_test(size=(64, 20)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        stream.append("alpha beta\n\n")
        await pilot.pause()
        await pilot.mouse_down(stream, offset=(0, 0))
        await pilot.hover(stream, offset=(5, 0))
        stream.append("see [docs](https://example.com) now")
        await pilot.pause()
        await pilot.mouse_up(stream, offset=(5, 0))
        app.screen.clear_selection()
        finished = await _finished(app, stream.source)
        await pilot.pause()

        assert _cells(app, stream) == _cells(app, finished)


async def test_link_hover_highlights_in_a_streamed_reply() -> None:
    """Pointing at a link in a streamed reply highlights that link, and only then."""
    app = _StreamApp()
    async with app.run_test(size=(64, 20)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        stream.append("see [docs](https://example.com) now\n\n")
        stream.append("more")
        await pilot.pause()
        idle = _cells(app, stream)

        await pilot.hover(stream, offset=(4, 0))
        await pilot.pause()
        hovered = _cells(app, stream)
        assert [cell.text for cell in hovered[0] if cell not in idle[0]] == ["docs"]
        assert hovered[1:] == idle[1:]

        await pilot.hover(stream, offset=(1, 0))
        await pilot.pause()
        assert _cells(app, stream) == idle


async def test_failed_append_can_be_repeated(monkeypatch: pytest.MonkeyPatch) -> None:
    """An append that fails leaves the reply as it was, so it can be repeated.

    `AssistantMessage` appends the same text again after a failure. The reply
    must then show that text once.
    """
    app = _StreamApp()
    async with app.run_test(size=(64, 20)) as pilot:
        stream = app.query_one("#stream", FinalMarkdown)
        stream.append("alpha\n\n")
        await pilot.pause()
        with monkeypatch.context() as patched:
            failure = Mock(side_effect=RuntimeError("no layout"))
            patched.setattr(StreamLayout, "update", failure)
            with pytest.raises(RuntimeError, match="no layout"):
                stream.append("beta")
        await pilot.pause()
        assert stream.source == "alpha\n\n"
        assert _screen_lines(app, stream) == ["alpha"]

        stream.append("beta")
        await pilot.pause()
        assert stream.source == "alpha\n\nbeta"
        assert _screen_lines(app, stream) == ["alpha", "", "beta"]
