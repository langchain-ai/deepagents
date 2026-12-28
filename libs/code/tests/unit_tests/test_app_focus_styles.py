"""Terminal focus changes restyle only what can depend on them.

Textual restyles every node on the screen when the terminal gains or loses
focus. The app narrows that to the nodes a rule such as `App:blur HeaderTitle`
can target. These tests drive real `AppBlur`/`AppFocus` events and read the
resulting styles, so they hold whichever way the narrowing is implemented.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar
from unittest.mock import AsyncMock

import pytest
from textual import events
from textual.containers import VerticalScroll
from textual.css.stylesheet import Stylesheet
from textual.screen import ModalScreen
from textual.widgets import Input, Static

from deepagents_code import _app_focus_styles
from deepagents_code.app import DeepAgentsApp
from deepagents_code.tui.widgets.messages import (
    AssistantMessage,
    ToolCallMessage,
    UserMessage,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from textual.app import ComposeResult
    from textual.dom import DOMNode
    from textual.pilot import Pilot

_DIMMED = 0.5
"""Text opacity that every fixture rule sets."""

_OPAQUE = 1.0
"""Text opacity of a node that no fixture rule applies to."""


class _Probe(Static):
    """Widget with a component class, for rules that target one."""

    COMPONENT_CLASSES: ClassVar[set[str]] = {"probe--part"}


class _ProbeModal(ModalScreen[None]):
    """Modal with a focusable field and a node for fixture rules to target."""

    def compose(self) -> ComposeResult:
        yield Input(id="probe-field")
        yield Static("probe", classes="probe")


@pytest.fixture
async def session(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[DeepAgentsApp, Pilot[None]]]:
    """A running app with the chat input focused and no startup work pending."""
    app = DeepAgentsApp()
    monkeypatch.setattr(app, "_post_paint_init", AsyncMock())
    async with app.run_test() as pilot:
        await pilot.pause()
        # Tool rows import `deepagents` on the UI thread, which must not race
        # the import prewarm worker.
        await app._await_prewarm_imports()
        assert app._chat_input is not None
        app._chat_input.focus_input()
        await pilot.pause()
        yield app, pilot


@pytest.fixture
def styled(monkeypatch: pytest.MonkeyPatch) -> list[DOMNode]:
    """Every node the stylesheet is applied to, in order."""
    nodes: list[DOMNode] = []
    apply = Stylesheet.apply

    def record(self: Stylesheet, node: DOMNode, **kwargs: Any) -> None:
        nodes.append(node)
        apply(self, node, **kwargs)

    monkeypatch.setattr(Stylesheet, "apply", record)
    return nodes


async def _mount_transcript(app: DeepAgentsApp, pilot: Pilot[None], turns: int) -> None:
    """Mount `turns` turns of a user message, two tool rows and a reply."""
    for turn in range(turns):
        await app._mount_message(UserMessage(f"request {turn}"))
        for index in range(2):
            row = ToolCallMessage("read_file", {"file_path": f"/repo/{turn}_{index}"})
            await app._mount_message(row)
            row.set_running()
            row.set_success("line one\nline two")
        await app._mount_message(AssistantMessage(f"Reply {turn} with `code`."))
    await pilot.pause()


async def _set_terminal_focus(
    app: DeepAgentsApp, pilot: Pilot[None], *, focused: bool
) -> None:
    """Deliver the event a terminal sends when its window gains or loses focus."""
    app.post_message(events.AppFocus() if focused else events.AppBlur())
    await pilot.pause()
    await pilot.pause()


async def _add_rule(app: DeepAgentsApp, pilot: Pilot[None], css: str) -> None:
    """Add user CSS to the running app, as a theme or a new widget would."""
    app.stylesheet.add_source(css, read_from=("test_app_focus_styles", css))
    app.stylesheet.update(app)
    await pilot.pause()


async def test_focus_change_leaves_the_transcript_unstyled(
    session: tuple[DeepAgentsApp, Pilot[None]], styled: list[DOMNode]
) -> None:
    """Losing and regaining focus must not cost more as the transcript grows."""
    app, pilot = session
    await _mount_transcript(app, pilot, turns=25)
    messages = app.query_one("#messages")
    # 100 messages, plus the rows the app adds around them.
    assert len(messages.children) >= 100
    styled.clear()

    await _set_terminal_focus(app, pilot, focused=False)
    await _set_terminal_focus(app, pilot, focused=True)

    in_transcript = [node for node in styled if messages in node.ancestors_with_self]
    assert in_transcript == []
    # A handful of nodes around the chat input change with widget focus. A
    # full restyle applies the stylesheet several times per message.
    assert len(styled) < len(messages.children)


async def test_focus_change_saves_and_restores_the_focused_widget(
    session: tuple[DeepAgentsApp, Pilot[None]],
) -> None:
    app, pilot = session
    assert app._chat_input is not None
    text_area = app._chat_input._text_area
    assert text_area is not None
    assert text_area.has_focus

    await _set_terminal_focus(app, pilot, focused=False)
    assert app.screen.focused is None
    assert not text_area.has_focus

    await _set_terminal_focus(app, pilot, focused=True)
    assert app.screen.focused is text_area
    assert text_area.has_focus


@pytest.mark.parametrize(
    ("selector", "dimmed_when_focused"),
    [
        ("App:blur .probe", False),
        ("App:blur #probe", False),
        ("App:blur _Probe", False),
        ("App:blur > Screen .probe", False),
        ("DeepAgentsApp:blur .probe", False),
        ("DOMNode:blur Screen .probe", False),
        ("App.probe-app:blur .probe", False),
        (".probe-app:blur .probe", False),
        ("App:focus .probe", True),
    ],
)
async def test_rule_on_app_focus_follows_terminal_focus(
    session: tuple[DeepAgentsApp, Pilot[None]],
    selector: str,
    *,
    dimmed_when_focused: bool,
) -> None:
    """A rule that tests the focus of the app applies to the nodes it targets."""
    app, pilot = session
    app.add_class("probe-app")
    probe = _Probe("probe", id="probe", classes="probe")
    await app.screen.mount(probe)
    await _add_rule(app, pilot, f"{selector} {{ text-opacity: 50%; }}")
    focused_opacity, blurred_opacity = (
        (_DIMMED, _OPAQUE) if dimmed_when_focused else (_OPAQUE, _DIMMED)
    )
    assert probe.styles.text_opacity == focused_opacity

    await _set_terminal_focus(app, pilot, focused=False)
    assert probe.styles.text_opacity == blurred_opacity

    await _set_terminal_focus(app, pilot, focused=True)
    assert probe.styles.text_opacity == focused_opacity


async def test_rule_on_app_focus_reaches_a_component_class(
    session: tuple[DeepAgentsApp, Pilot[None]],
) -> None:
    """Component classes are styled through the widget that declares them."""
    app, pilot = session
    probe = _Probe("probe")
    await app.screen.mount(probe)
    await _add_rule(app, pilot, "App:blur .probe--part { text-opacity: 50%; }")
    assert probe.get_component_styles("probe--part").text_opacity == _OPAQUE

    await _set_terminal_focus(app, pilot, focused=False)
    assert probe.get_component_styles("probe--part").text_opacity == _DIMMED

    await _set_terminal_focus(app, pilot, focused=True)
    assert probe.get_component_styles("probe--part").text_opacity == _OPAQUE


async def test_rule_on_app_focus_reaches_a_scrollbar(
    session: tuple[DeepAgentsApp, Pilot[None]],
) -> None:
    """Scrollbars are styled through the widget they belong to."""
    app, pilot = session
    scroller = VerticalScroll(Static("line\n" * 20), id="probe-scroller")
    await app.screen.mount(scroller)
    scroller.styles.height = 3
    await _add_rule(app, pilot, "App:blur ScrollBar { text-opacity: 50%; }")
    assert scroller.show_vertical_scrollbar
    scrollbar = scroller.vertical_scrollbar
    assert scrollbar.styles.text_opacity == _OPAQUE

    await _set_terminal_focus(app, pilot, focused=False)
    assert scrollbar.styles.text_opacity == _DIMMED

    await _set_terminal_focus(app, pilot, focused=True)
    assert scrollbar.styles.text_opacity == _OPAQUE


async def test_rule_on_app_focus_applies_inside_a_modal(
    session: tuple[DeepAgentsApp, Pilot[None]],
) -> None:
    """The active screen is the one restyled, and it gets its focus back."""
    app, pilot = session
    modal = _ProbeModal()
    await app.push_screen(modal)
    await pilot.pause()
    probe = modal.query_one(".probe", Static)
    field = modal.query_one("#probe-field", Input)
    await _add_rule(app, pilot, "App:blur .probe { text-opacity: 50%; }")
    assert field.has_focus

    await _set_terminal_focus(app, pilot, focused=False)
    assert probe.styles.text_opacity == _DIMMED
    assert not field.has_focus

    await _set_terminal_focus(app, pilot, focused=True)
    assert probe.styles.text_opacity == _OPAQUE
    assert field.has_focus


async def test_rule_on_widget_focus_is_not_mistaken_for_app_focus(
    session: tuple[DeepAgentsApp, Pilot[None]], styled: list[DOMNode]
) -> None:
    """`:blur` on a widget reads that widget's focus, which has its own restyle."""
    app, pilot = session
    await _mount_transcript(app, pilot, turns=2)
    messages = app.query_one("#messages")
    await _add_rule(app, pilot, "UserMessage:blur { text-opacity: 50%; }")
    row = messages.query(UserMessage).first()
    assert row.styles.text_opacity == _DIMMED
    styled.clear()

    await _set_terminal_focus(app, pilot, focused=False)
    await _set_terminal_focus(app, pilot, focused=True)

    assert row.styles.text_opacity == _DIMMED
    assert [node for node in styled if messages in node.ancestors_with_self] == []


async def test_rule_for_every_node_gets_the_full_restyle(
    session: tuple[DeepAgentsApp, Pilot[None]],
) -> None:
    """A universal selector cannot be narrowed, so every node is restyled."""
    app, pilot = session
    await _mount_transcript(app, pilot, turns=2)
    await _add_rule(app, pilot, "App:blur * { text-opacity: 50%; }")
    rows = list(app.query_one("#messages").children)
    assert rows
    assert all(row.styles.text_opacity == _OPAQUE for row in rows)

    await _set_terminal_focus(app, pilot, focused=False)
    assert all(row.styles.text_opacity == _DIMMED for row in rows)

    await _set_terminal_focus(app, pilot, focused=True)
    assert all(row.styles.text_opacity == _OPAQUE for row in rows)


async def test_unknown_pseudo_class_gets_the_full_restyle(
    session: tuple[DeepAgentsApp, Pilot[None]],
    styled: list[DOMNode],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pseudo-class added by a later Textual might read terminal focus."""
    app, pilot = session
    await _mount_transcript(app, pilot, turns=2)
    messages = app.query_one("#messages")
    # Textual rejects CSS with a pseudo-class it does not define, so stand in
    # for a new one by forgetting one that the stylesheet already uses.
    monkeypatch.setattr(
        _app_focus_styles,
        "_KNOWN_PSEUDO_CLASSES",
        _app_focus_styles._KNOWN_PSEUDO_CLASSES - {"hover"},
    )
    styled.clear()

    await _set_terminal_focus(app, pilot, focused=False)

    restyled = {node for node in styled if messages in node.ancestors_with_self}
    assert restyled.issuperset(messages.children)


async def test_moved_textual_internals_get_the_full_restyle(
    session: tuple[DeepAgentsApp, Pilot[None]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An analysis that can no longer read the stylesheet must not skip rules."""
    app, pilot = session
    probe = Static("probe", classes="probe")
    await app.screen.mount(probe)
    await _add_rule(app, pilot, "App:blur .probe { text-opacity: 50%; }")

    def moved(*_: object) -> list[DOMNode]:
        msg = "'Screen' object has no attribute 'walk_children'"
        raise AttributeError(msg)

    monkeypatch.setattr(_app_focus_styles, "_focus_dependent_nodes", moved)
    _app_focus_styles._warn_internals_moved.cache_clear()
    with caplog.at_level(logging.WARNING, logger=_app_focus_styles.__name__):
        await _set_terminal_focus(app, pilot, focused=False)
        assert probe.styles.text_opacity == _DIMMED
        await _set_terminal_focus(app, pilot, focused=True)
        assert probe.styles.text_opacity == _OPAQUE

    warnings = [r for r in caplog.records if "Textual internals moved" in r.message]
    assert len(warnings) == 1
