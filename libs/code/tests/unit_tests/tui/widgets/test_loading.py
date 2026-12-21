"""Unit tests for the LoadingWidget."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from textual.app import App, ComposeResult

from deepagents_code.tui.widgets.loading import LoadingWidget


class LoadingWidgetApp(App[None]):
    """Minimal app that mounts a LoadingWidget for testing."""

    def compose(self) -> ComposeResult:
        widget = LoadingWidget()
        widget.id = "loading"
        yield widget


class TestLoadingWidget:
    """Tests for LoadingWidget timer behavior."""

    def test_pause_resume_excludes_paused_duration(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Elapsed time should not include time spent paused for HITL approval."""
        now = 100.0

        def fake_time() -> float:
            return now

        monkeypatch.setattr("deepagents_code.tui.widgets.loading.time", fake_time)
        widget = LoadingWidget()
        widget._start_time = now

        now = 112.5
        widget.pause()

        now = 145.0
        widget.resume()

        assert widget._start_time == pytest.approx(132.5)
        assert not widget._paused

    def test_resume_restores_effort_thinking_label(self) -> None:
        """Resuming after an approval keeps the effort-qualified label."""
        widget = LoadingWidget("Thinking with high effort")
        widget._start_time = 0.0

        widget.pause()
        widget.resume()

        assert widget._status == "Thinking with high effort"

    def test_resume_restores_latest_thinking_label(self) -> None:
        """A non-thinking status in between does not lose the thinking label."""
        widget = LoadingWidget()
        widget.set_status("Thinking with low effort")
        widget.set_status("Reviewing approval request")
        widget._start_time = 0.0

        widget.pause()
        widget.resume()

        assert widget._status == "Thinking with low effort"

    async def test_pause_hint_renders_whole_seconds(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The paused hint shows whole seconds, matching the live counter."""
        async with LoadingWidgetApp().run_test() as pilot:
            widget = pilot.app.query_one("#loading", LoadingWidget)
            widget._start_time = 100.0
            monkeypatch.setattr(
                "deepagents_code.tui.widgets.loading.time",
                lambda: 112.7,
            )

            widget.pause()

            assert widget._hint_widget is not None
            assert str(widget._hint_widget.render()) == "(paused at 12s)"

    async def test_hint_resizes_when_elapsed_text_grows(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A wider elapsed counter must relayout, not paint into the old width."""
        async with LoadingWidgetApp().run_test() as pilot:
            widget = pilot.app.query_one("#loading", LoadingWidget)
            hint = widget._hint_widget
            assert hint is not None
            widget._start_time = 100.0

            monkeypatch.setattr("deepagents_code.tui.widgets.loading.time", lambda: 159)
            widget._update_animation()
            await pilot.pause()
            narrow = hint.size.width

            monkeypatch.setattr("deepagents_code.tui.widgets.loading.time", lambda: 160)
            widget._update_animation()
            await pilot.pause()

            text = "(1m 0s, esc to interrupt)"
            assert str(hint.render()) == text
            assert hint.size.width == len(text) > narrow

    async def test_repeated_status_neither_updates_nor_relayouts(
        self,
        monkeypatch: pytest.MonkeyPatch,
        screen_layouts: list[None],
    ) -> None:
        """The app repeats the current status after every tool call."""
        monkeypatch.setattr("deepagents_code.tui.widgets.loading.time", lambda: 100.0)
        async with LoadingWidgetApp().run_test() as pilot:
            widget = pilot.app.query_one("#loading", LoadingWidget)
            status = widget._status_widget
            assert status is not None
            await pilot.pause()
            update = MagicMock(wraps=status.update)
            monkeypatch.setattr(status, "update", update)
            screen_layouts.clear()

            widget.set_status("Thinking")
            await pilot.pause()

            update.assert_not_called()
            assert screen_layouts == []
            assert str(status.render()) == " Thinking... "

    async def test_new_status_resizes_to_its_text(self) -> None:
        """A status of another length must relayout, not paint into the old width."""
        async with LoadingWidgetApp().run_test() as pilot:
            widget = pilot.app.query_one("#loading", LoadingWidget)
            status = widget._status_widget
            assert status is not None
            await pilot.pause()

            widget.set_status("Offloading")
            await pilot.pause()

            text = " Offloading... "
            assert str(status.render()) == text
            assert status.size.width == len(text)

    async def test_status_repeated_after_pause_restores_the_text(self) -> None:
        """Resuming and repeating the status must not leave the paused text."""
        async with LoadingWidgetApp().run_test() as pilot:
            widget = pilot.app.query_one("#loading", LoadingWidget)
            status = widget._status_widget
            assert status is not None
            widget.pause()
            await pilot.pause()

            widget.resume()
            widget.set_status("Thinking")
            await pilot.pause()

            text = " Thinking... "
            assert str(status.render()) == text
            assert status.size.width == len(text)
