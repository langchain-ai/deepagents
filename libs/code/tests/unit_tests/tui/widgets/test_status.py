"""Unit tests for the StatusBar widget."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from textual import events
from textual.app import App, ComposeResult
from textual.content import Content
from textual.geometry import Offset
from textual.widgets import Static

from deepagents_code import theme
from deepagents_code._env_vars import HIDE_CWD, HIDE_GIT_BRANCH
from deepagents_code.config import (
    ASCII_GLYPHS,
    UNICODE_GLYPHS,
    get_glyphs,
    reset_glyphs_cache,
)
from deepagents_code.tui.widgets.status import (
    _PICKER_TARGET_META,
    BranchLabel,
    CwdLabel,
    MetricsLine,
    ModelLabel,
    StatusBar,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from rich.style import Style
    from textual.pilot import Pilot

    from deepagents_code.cold_cache import CacheConfidence


@pytest.fixture(autouse=True)
def reset_glyphs_between_tests() -> Iterator[None]:
    """Clear process-global glyph detection before and after each test."""
    reset_glyphs_cache()
    yield
    reset_glyphs_cache()


class StatusBarApp(App[None]):
    """Minimal app that mounts a StatusBar for testing."""

    def __init__(self) -> None:
        super().__init__()
        self.opened_pickers: list[str] = []
        self.unhandled_clicks = 0

    def compose(self) -> ComposeResult:
        yield StatusBar(id="status-bar")

    def action_open_model_selector(self) -> None:
        self.opened_pickers.append("model")

    def action_open_effort_selector(self) -> None:
        self.opened_pickers.append("effort")

    def action_open_cost_breakdown(self) -> None:
        self.opened_pickers.append("cost")

    def on_click(self, event: events.Click) -> None:
        """Count clicks that reach the app, standing in for the real handler.

        `DeepAgentsApp.on_click` refocuses the chat input, so a picker click must
        not bubble here while a plain click must.
        """
        del event
        self.unhandled_clicks += 1


class TestApprovalModeDisplay:
    """Tests for the three-state approval indicator."""


class TestCwdDisplay:
    """Tests for the cwd display in the status bar."""

    LONG_CWD = "/home/user/projects/deepagents/libs/code/deepagents_code/tui/widgets"

    async def test_tooltip_is_full_plain_path(self) -> None:
        """The tooltip preserves the untruncated path as plain content."""
        async with StatusBarApp().run_test(size=(90, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.cwd = self.LONG_CWD
            await pilot.pause()
            display = pilot.app.query_one("#cwd-display", CwdLabel)
            assert display.tooltip == Content(self.LONG_CWD)
            bar.cwd = "/short/[bold]/dir"
            await pilot.pause()
            assert display.tooltip == Content("/short/[bold]/dir")

    async def test_condensed_render_keeps_the_tail(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A long path renders condensed with the last component intact."""
        monkeypatch.setenv("UI_CHARSET_MODE", "unicode")
        reset_glyphs_cache()
        async with StatusBarApp().run_test(size=(90, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.cwd = self.LONG_CWD
            await pilot.pause()
            display = pilot.app.query_one("#cwd-display", CwdLabel)
            rendered = str(display.render())
            assert "…" in rendered
            assert rendered.endswith("widgets")
            assert rendered != self.LONG_CWD

    async def test_short_path_renders_verbatim(self) -> None:
        """A path that fits is not condensed and still gets a tooltip."""
        async with StatusBarApp().run_test(size=(90, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.cwd = "/short/dir"
            await pilot.pause()
            display = pilot.app.query_one("#cwd-display", CwdLabel)
            assert str(display.render()) == "/short/dir"

    async def test_resize_recomputes_condensation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Growing the terminal condenses less; hiding still wins below 70."""
        monkeypatch.setenv("UI_CHARSET_MODE", "unicode")
        reset_glyphs_cache()
        async with StatusBarApp().run_test(size=(90, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.cwd = self.LONG_CWD
            await pilot.pause()
            display = pilot.app.query_one("#cwd-display", CwdLabel)
            condensed = str(display.render())
            assert condensed.endswith("widgets")

            await pilot.resize_terminal(120, 24)
            await pilot.pause()
            wider = str(display.render())
            assert wider != condensed
            assert wider.startswith("/home/user/")

            # Below the hide threshold the display is dropped outright.
            await pilot.resize_terminal(60, 24)
            await pilot.pause()
            assert display.display is False


class TestBranchDisplay:
    """Tests for the git branch display in the status bar."""

    @staticmethod
    def _visible_branch_text(display: BranchLabel) -> str:
        """Return the branch text as actually rendered to the terminal line."""
        from rich.segment import Segment

        return "".join(
            seg.text for seg in display.render_line(0) if isinstance(seg, Segment)
        )

    async def test_long_branch_truncates_with_ellipsis_when_cwd_hidden(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Truncation still applies in the cwd-hidden layout.

        With `HIDE_CWD` set, the branch is shown at a lower width threshold
        and fills the collapsible region alone; a too-long name must still
        ellipsize rather than hard-clip.
        """
        monkeypatch.setenv(HIDE_CWD, "1")
        monkeypatch.setenv("UI_CHARSET_MODE", "unicode")
        reset_glyphs_cache()
        long_branch = "feature/some-really-long-descriptive-branch-name-here"
        async with StatusBarApp().run_test(size=(90, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.branch = long_branch
            display = pilot.app.query_one("#branch-display", BranchLabel)
            display.styles.width = 20
            await pilot.pause()
            assert display.display is True
            visible = self._visible_branch_text(display)
            assert visible.rstrip().endswith("\u2026")
            assert "feature/" in visible

    async def test_long_branch_truncates_with_ascii_ellipsis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """In ASCII charset mode, truncation uses `"..."` not `"…"`.

        CSS `text-overflow: ellipsis` always emits the Unicode ellipsis
        character; `BranchLabel` truncates manually via `get_glyphs` so
        the configured glyph (ASCII `"..."` in ascii mode) is used instead.
        """
        monkeypatch.setenv("UI_CHARSET_MODE", "ascii")
        reset_glyphs_cache()
        long_branch = "feature/some-really-long-descriptive-branch-name-here"
        try:
            async with StatusBarApp().run_test(size=(110, 24)) as pilot:
                bar = pilot.app.query_one("#status-bar", StatusBar)
                bar.branch = long_branch
                display = pilot.app.query_one("#branch-display", BranchLabel)
                display.styles.width = 20
                await pilot.pause()
                visible = self._visible_branch_text(display)
                # ASCII ellipsis is three dots, not the Unicode character.
                assert visible.rstrip().endswith("...")
                assert "\u2026" not in visible
                assert "feature/" in visible
        finally:
            monkeypatch.delenv("UI_CHARSET_MODE", raising=False)
            reset_glyphs_cache()

    async def test_branch_display_contains_git_icon(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Branch display should include the git branch glyph prefix.

        `HIDE_CWD` keeps the branch region wide enough regardless of the pytest
        cwd path length (see `test_branch_display_shows_branch_name`).
        """
        monkeypatch.setenv(HIDE_CWD, "1")
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.branch = "develop"
            await pilot.pause()
            display = pilot.app.query_one("#branch-display")
            rendered = str(display.render())
            from deepagents_code.config import get_glyphs

            assert rendered.startswith(get_glyphs().git_branch)


class TestResizePriority:
    """The cwd hides on narrow terminals; the branch truncates but never hides."""

    async def test_resize_never_hides_branch(self) -> None:
        """Resizing must never toggle the branch off; it only truncates."""
        async with StatusBarApp().run_test(size=(80, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.branch = "main"
            await pilot.pause()
            branch = pilot.app.query_one("#branch-display")
            assert branch.display is True
            await pilot.resize_terminal(120, 24)
            await pilot.pause()
            assert branch.display is True
            await pilot.resize_terminal(50, 24)
            await pilot.pause()
            assert branch.display is True


class HostedStatusBarApp(App[None]):
    """Minimal app whose status bar belongs to a thread hosted by a service."""

    def __init__(self) -> None:
        super().__init__()
        self.opened_breakdowns = 0

    def compose(self) -> ComposeResult:
        yield StatusBar(hosted="Elsewhere", id="status-bar")

    def action_open_cost_breakdown(self) -> None:
        self.opened_breakdowns += 1


class TestHostedThread:
    """A hosted thread shows where the service runs it, not this machine."""

    async def test_this_machines_directory_and_branch_never_show(self) -> None:
        async with HostedStatusBarApp().run_test(size=(120, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.cwd = "/home/user/projects/local"
            bar.branch = "local-branch"
            await pilot.pause()

            assert pilot.app.query_one("#cwd-display").display is False
            assert pilot.app.query_one("#branch-display").display is False

            bar.set_hosted_thread(repository="org/repo", branch="fix-flaky-test")
            bar.branch = "another-local-branch"
            await pilot.pause()

            workspace = pilot.app.query_one("#cwd-display", CwdLabel)
            checkout = pilot.app.query_one("#branch-display", BranchLabel)
            assert (workspace.display, workspace.path) == (True, "org/repo")
            assert (checkout.display, checkout.branch) == (True, "fix-flaky-test")

    async def test_only_what_the_service_counts_is_shown(self) -> None:
        app = HostedStatusBarApp()
        async with app.run_test(size=(120, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            bar.set_cost(0.42)
            await pilot.pause()

            # Nothing about the context until the service has counted it.
            metrics = app.query_one("#tokens-display", MetricsLine)
            assert str(metrics.render()) == "$0.42"

            # Nor does it have a breakdown of the cost to open.
            inset = metrics.content_region.x - metrics.region.x
            await pilot.click(metrics, offset=(inset, 0))
            await pilot.pause()
            assert app.opened_breakdowns == 0

    async def test_the_context_is_measured_against_the_services_model(self) -> None:
        app = HostedStatusBarApp()
        async with app.run_test(size=(120, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            await pilot.pause()
            # Whatever model this machine is set up with, its limit is not
            # the limit of the one running the thread.
            assert bar.context_limit is None

            bar.set_tokens(12_000)
            await pilot.pause()
            metrics = app.query_one("#tokens-display", MetricsLine)
            assert str(metrics.render()).startswith("Ctx: -- / Tks: 12K")

            bar.set_context_limit(200_000)
            await pilot.pause()
            assert str(metrics.render()).startswith("Ctx: 6% / Tks: 12K")

            # A thread nothing was counted in, such as a new one, shows none.
            bar.set_tokens(0)
            await pilot.pause()
            assert "Ctx:" not in str(metrics.render())

    async def test_a_thread_without_a_repository_shows_no_branch(self) -> None:
        async with HostedStatusBarApp().run_test(size=(120, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_hosted_thread(repository="org/repo", branch="main")
            bar.set_hosted_thread(repository="", branch="main")
            await pilot.pause()

            assert pilot.app.query_one("#cwd-display").display is False
            assert pilot.app.query_one("#branch-display").display is False

    async def test_model_label_stays_right_aligned_without_branch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async with HostedStatusBarApp().run_test(size=(120, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_model(provider="", model="Auto")
            await pilot.pause()

            model_label = pilot.app.query_one("#model-display", ModelLabel)
            assert model_label.region.right == bar.region.right

            bar.set_hosted_thread(repository="org/repo", branch="main")
            await pilot.pause()
            assert model_label.region.right == bar.region.right

            bar.set_hosted_thread(repository="", branch="")
            await pilot.pause()
            assert model_label.region.right == bar.region.right

        monkeypatch.setenv(HIDE_GIT_BRANCH, "1")
        async with StatusBarApp().run_test(size=(120, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_model(provider="openai", model="gpt-5")
            await pilot.pause()

            model_label = pilot.app.query_one("#model-display", ModelLabel)
            assert pilot.app.query_one("#branch-display").display is False
            assert model_label.region.right == bar.region.right


class TestEdgeAlignment:
    """Tests that the status bar spans the full terminal width."""


class TestTokenDisplay:
    """Tests for the token count display in the status bar."""

    async def test_set_tokens_after_pending_restores_display(self) -> None:
        """Regression: set_tokens must refresh even when value is unchanged.

        `show_pending_tokens` replaces the widget text without updating the
        reactive value, so a subsequent `set_tokens` with the same count must
        still re-render.
        """
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_tokens(5000)
            await pilot.pause()
            bar.show_pending_tokens()
            await pilot.pause()
            # Same value — previously skipped by reactive dedup
            bar.set_tokens(5000)
            await pilot.pause()
            display = pilot.app.query_one("#tokens-display")
            rendered = str(display.render())
            assert rendered.startswith("Ctx: ")
            assert " / Tks: 5K" in rendered

    async def test_approximate_after_pending_restores_with_plus(self) -> None:
        """Interrupted restore: same value + approximate should show count with '+'."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_tokens(5000)
            await pilot.pause()
            bar.show_pending_tokens()
            await pilot.pause()
            bar.set_tokens(5000, approximate=True)
            await pilot.pause()
            display = pilot.app.query_one("#tokens-display")
            rendered = str(display.render())
            assert "5K+" in rendered


class TestCostDisplay:
    """Tests for cumulative cost rendered inline with context tokens."""

    async def test_only_cost_click_opens_breakdown(self) -> None:
        app = StatusBarApp()
        async with app.run_test(size=(150, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            bar.set_tokens(5000)
            bar.set_cost(1.25)
            await pilot.pause()
            display = app.query_one("#tokens-display", MetricsLine)
            inset = display.content_region.x - display.region.x
            cost_offset = (inset + str(display.render()).index("$"), 0)

            await pilot.click(display, offset=(inset, 0))
            await pilot.click(display, offset=cost_offset, button=3)
            await pilot.pause()
            assert app.opened_pickers == []
            unhandled = app.unhandled_clicks

            await pilot.click(display, offset=cost_offset, times=2)
            await pilot.pause()
            assert app.opened_pickers == ["cost"]
            assert app.unhandled_clicks == unhandled

    async def test_partial_marker_is_part_of_cost_click_target(self) -> None:
        app = StatusBarApp()
        async with app.run_test(size=(150, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            bar.set_tokens(5000)
            bar.set_cost(1.25, partial=True)
            await pilot.pause()
            display = app.query_one("#tokens-display", MetricsLine)
            rendered = str(display.render())
            assert rendered.endswith(f"$1.25 {get_glyphs().warning}")
            inset = display.content_region.x - display.region.x
            await pilot.click(display, offset=(inset + len(rendered) - 1, 0))
            await pilot.pause()
            assert app.opened_pickers == ["cost"]

            bar.set_cost(1.25)
            await pilot.pause()
            assert str(display.render()).endswith("$1.25")

    async def test_hidden_cost_leaves_no_click_target(self) -> None:
        app = StatusBarApp()
        async with app.run_test(size=(150, 24)) as pilot:
            bar = app.query_one("#status-bar", StatusBar)
            bar.set_tokens(5000)
            bar.set_cost(1.25)
            await pilot.pause()
            display = app.query_one("#tokens-display", MetricsLine)
            display.styles.width = 5
            await pilot.pause()
            assert "$" not in str(display.render())
            inset = display.content_region.x - display.region.x
            await pilot.click(display, offset=(inset, 0))
            await pilot.pause()
            assert app.opened_pickers == []


class TestCacheTimingDisplay:
    """Tests for cache write timing in the status bar."""

    @pytest.mark.parametrize(
        ("confidence", "before", "after"),
        [
            ("may_be_cold", "/ 0:30", "/ expired"),
            ("expired", "/ 0:30", "/ expired"),
        ],
    )
    async def test_retention_bound_passes(
        self, confidence: CacheConfidence, before: str, after: str
    ) -> None:
        async with StatusBarApp().run_test(size=(180, 24)) as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            now = datetime.now(UTC)
            with patch(
                "deepagents_code.tui.widgets.status.datetime", wraps=datetime
            ) as clock:
                clock.now.return_value = now
                bar.set_cache_tokens(1000, 2000, input_tokens=3000)
                written_at = now - timedelta(seconds=30)
                bar.set_cache_timing(
                    written_at,
                    ttl_seconds=60,
                    retention_confidence=confidence,
                )
                await pilot.pause()
                display = pilot.app.query_one("#cache-display")
                rendered = str(display.render())
                assert rendered.startswith(
                    f"CH 33% {get_glyphs().bullet} 1K read / 2K write"
                )
                assert f"wrote {written_at.astimezone():%H:%M:%S}" in rendered
                assert before in rendered

                clock.now.return_value = now + timedelta(seconds=30)
                bar._tick_cache_timer()
                await pilot.pause()
                assert after in str(display.render())
                assert "bust" not in str(display.render())
                assert bar._cache_timer is None
                cache_display = pilot.app.query_one("#cache-display", MetricsLine)
                error = theme.get_theme_colors(bar).error
                assert cache_display.segments[0].spans[-1].style == error

                bar.set_cache_timing(now + timedelta(seconds=30), ttl_seconds=300)
                await pilot.pause()
                assert cache_display.segments[0].spans[-1].end < len(
                    cache_display.segments[0].plain
                )

    async def test_clear_stops_countdown(self) -> None:
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_cache_tokens(1000, 2000, input_tokens=3000)
            bar.set_cache_timing(datetime.now(UTC), ttl_seconds=300)
            assert bar._cache_timer is not None

            bar.set_cache_timing(None)
            await pilot.pause()

            assert bar._cache_timer is None
            assert "wrote" not in str(pilot.app.query_one("#cache-display").render())


class TestStatusMessageVisibility:
    """The status-message slot hides when empty so its padding adds no gap."""

    async def test_empty_message_hidden_on_mount(self) -> None:
        """The status-message slot starts empty and is hidden on mount."""
        async with StatusBarApp().run_test() as pilot:
            msg = pilot.app.query_one("#status-message")
            assert msg.display is False

    async def test_setting_message_shows_then_clearing_hides(self) -> None:
        """Setting a message reveals the slot; clearing it hides it again."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_status_message("Thinking")
            await pilot.pause()
            msg = pilot.app.query_one("#status-message")
            assert msg.display is True
            bar.set_status_message("")
            await pilot.pause()
            assert msg.display is False

    async def test_busy_shows_slot_and_clearing_hides(self) -> None:
        """A busy indicator reveals the slot; clearing busy (no message) hides it."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_busy("Switching model")
            await pilot.pause()
            msg = pilot.app.query_one("#status-message")
            assert msg.display is True
            bar.set_busy("")
            await pilot.pause()
            assert msg.display is False


class TestModeIndicator:
    """Tests for the input-mode indicator in the status bar."""

    async def test_mode_transition_clears_incognito_class(self) -> None:
        """Leaving `shell_incognito` must remove the badge class.

        Regression guard: a future change forgetting to clear
        `shell-incognito` on transition would leak the badge across modes.
        """
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            indicator = pilot.app.query_one("#mode-indicator")

            bar.set_mode("shell_incognito")
            await pilot.pause()
            assert indicator.has_class("shell-incognito")

            bar.set_mode("normal")
            await pilot.pause()
            assert not indicator.has_class("shell-incognito")

            bar.set_mode("shell_incognito")
            await pilot.pause()
            bar.set_mode("shell")
            await pilot.pause()
            assert not indicator.has_class("shell-incognito")
            assert indicator.has_class("shell")


class TestModelLabelPrefixStripping:
    """Tests for provider-specific model prefix stripping in ModelLabel."""

    async def test_truncation_uses_stripped_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ellipsis truncation slices the stripped name; the raw prefix never leaks."""
        monkeypatch.setattr(
            "deepagents_code.tui.widgets.status.get_glyphs", lambda: UNICODE_GLYPHS
        )
        async with StatusBarApp().run_test() as pilot:
            label = pilot.app.query_one("#model-display", ModelLabel)
            label.provider = "fireworks"
            label.model = "accounts/fireworks/models/kimi-k2p6"
            # Two columns are padding, leaving five for truncated content.
            label.styles.width = 7
            await pilot.pause()
            rendered = str(label.render())
            assert rendered == "…k2p6"
            assert "accounts" not in rendered

    async def test_ascii_truncation_uses_ascii_ellipsis(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "deepagents_code.tui.widgets.status.get_glyphs", lambda: ASCII_GLYPHS
        )
        async with StatusBarApp().run_test() as pilot:
            label = pilot.app.query_one("#model-display", ModelLabel)
            label.provider = "fireworks"
            label.model = "accounts/fireworks/models/kimi-k2p6"
            label.styles.width = 9
            await pilot.pause()

            rendered = str(label.render())
            assert rendered.startswith(ASCII_GLYPHS.ellipsis)
            assert rendered.isascii()
            assert len(rendered) <= label.content_size.width


class TestPickerTargetRegistries:
    """Tests that the picker mappings stay total over `PickerTarget`."""


class TestModelLabelClickTargets:
    """Tests for the model and effort status-bar click targets."""

    @staticmethod
    def _offset_for_target(label: ModelLabel, target: str) -> Offset:
        x = label.content_region.x - label.region.x
        for segment in label.render_line(0):
            if (
                segment.style is not None
                and segment.style.meta.get(_PICKER_TARGET_META) == target
            ):
                return Offset(x, 0)
            x += segment.cell_length
        msg = f"No rendered segment for {target}"
        raise AssertionError(msg)

    @staticmethod
    def _style_at(label: ModelLabel, x: int) -> Style | None:
        """Return the style of the painted cell at `x`, as Textual would report it.

        `render_line` yields segments, not cells, so walk their widths rather
        than indexing the segment list.
        """
        cell = label.content_region.x - label.region.x
        for segment in label.render_line(0):
            if cell <= x < cell + segment.cell_length:
                return segment.style
            cell += segment.cell_length
        msg = f"No painted cell at x={x}"
        raise AssertionError(msg)

    @classmethod
    def _app_mouse_event(
        cls,
        event_type: type[events.MouseDown | events.MouseUp],
        label: ModelLabel,
        offset: Offset,
    ) -> events.MouseDown | events.MouseUp:
        """Build an app-level mouse event that follows Textual's real input path."""
        target = label.content_region.offset + offset
        return event_type(
            None,
            x=target.x,
            y=target.y,
            delta_x=0,
            delta_y=0,
            button=1,
            shift=False,
            meta=False,
            ctrl=False,
            screen_x=target.x,
            screen_y=target.y,
            style=cls._style_at(label, offset.x),
        )

    @staticmethod
    def _rendered_targets(label: ModelLabel) -> dict[str, tuple[str, bool]]:
        """Collect picker targets from painted output, not from `render`.

        Reading `render_line` is what makes the assertions fail if
        `_hovered_target` ever stops repainting the widget.
        """
        targets: dict[str, tuple[str, bool]] = {}
        for segment in label.render_line(0):
            style = segment.style
            if style is None:
                continue
            meta_target = style.meta.get(_PICKER_TARGET_META)
            if meta_target is None:
                continue
            # Adjacent segments can split one span, so accumulate by target.
            previous = targets.pop(meta_target, None)
            merged = (previous[0] if previous else "") + segment.text
            # `Style.underline` is tri-state; only "set" matters here.
            targets[meta_target] = (merged, bool(style.underline))
        return {
            span_text: (target, underline)
            for target, (span_text, underline) in targets.items()
        }

    async def test_picker_clicks_do_not_bubble(self) -> None:
        """A target click must not race the app's chat-input refocus handler."""
        app = StatusBarApp()
        async with app.run_test(size=(150, 24)) as pilot:
            label = pilot.app.query_one("#model-display", ModelLabel)
            label.provider = "openai"
            label.model = "gpt-5.5"
            label.effort = "high"
            await pilot.pause()

            model_offset = self._offset_for_target(label, "model")
            await pilot.click(label, offset=model_offset)
            await pilot.pause()

            assert app.unhandled_clicks == 0
            assert app.opened_pickers == ["model"]

    async def test_keyboard_refocus_does_not_block_click(self) -> None:
        """A refocus without an adjacent mouse press must not consume a later click."""
        app = StatusBarApp()
        async with app.run_test(size=(150, 24)) as pilot:
            label = pilot.app.query_one("#model-display", ModelLabel)
            label.provider = "openai"
            label.model = "gpt-5.5"
            await pilot.pause()

            app.post_message(events.AppBlur())
            await pilot.pause()
            app.post_message(events.AppFocus())
            await pilot.pause()
            await pilot.click(label, offset=self._offset_for_target(label, "model"))
            await pilot.pause()

            assert app.opened_pickers == ["model"]

    async def test_ctrl_click_copies_full_model_slug(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl+click copies the raw slug instead of opening the model picker."""
        from deepagents_code import clipboard as clipboard_module

        copied: list[str] = []

        def fake_copy(_app: App[None], text: str) -> tuple[bool, None]:
            copied.append(text)
            return True, None

        monkeypatch.setattr(clipboard_module, "copy_text_to_clipboard", fake_copy)
        app = StatusBarApp()
        async with app.run_test(size=(150, 24)) as pilot:
            label = pilot.app.query_one("#model-display", ModelLabel)
            label.provider = "fireworks"
            label.model = "accounts/fireworks/models/kimi-k2p6"
            label.styles.width = 12
            await pilot.pause()

            await pilot.click(
                label,
                offset=self._offset_for_target(label, "model"),
                control=True,
            )
            await pilot.pause()

            assert copied == ["fireworks:accounts/fireworks/models/kimi-k2p6"]
            assert app.opened_pickers == []

    @classmethod
    async def _move(
        cls,
        pilot: Pilot[None],
        label: ModelLabel,
        offset: Offset,
    ) -> None:
        """Post a mouse move at `offset` within `label`."""
        target = label.content_region.offset + offset
        label.post_message(
            events.MouseMove(
                label,
                x=offset.x,
                y=offset.y,
                delta_x=0,
                delta_y=0,
                button=0,
                shift=False,
                meta=False,
                ctrl=False,
                screen_x=target.x,
                screen_y=target.y,
                style=cls._style_at(label, offset.x),
            )
        )
        await pilot.pause()


class TestConnectionIndicator:
    """Tests for the connection-state indicator in the status bar."""

    async def test_set_resuming_shows_message(self) -> None:
        """`set_connection('resuming')` should surface a Resuming message."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_connection("resuming")
            await pilot.pause()
            indicator = pilot.app.query_one("#connection-indicator", Static)
            assert "Resuming" in str(indicator.render())

    async def test_activity_shows_muted_until_cleared_and_yields_to_busy(self) -> None:
        """Background activity stays muted, yields to busy/connection, and clears."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            indicator = pilot.app.query_one("#connection-indicator", Static)

            bar.set_activity("Loading tools")
            await pilot.pause()
            assert "Loading tools" in str(indicator.render())
            assert not indicator.has_class("warning")

            bar.set_busy("Switching model")
            await pilot.pause()
            assert "Loading tools" not in str(indicator.render())

            bar.set_busy("")
            await pilot.pause()
            assert "Loading tools" in str(indicator.render())

            bar.set_connection("reconnecting")
            await pilot.pause()
            assert "Reconnecting" in str(indicator.render())
            assert indicator.has_class("warning")

            bar.set_connection("")
            bar.set_activity("")
            await pilot.pause()
            assert str(indicator.render()) == ""
            assert not indicator.has_class("warning")


class TestBusyIndicator:
    """Tests for the animated busy indicator used during model switches."""

    async def test_set_busy_shows_message_and_spinner(self) -> None:
        """`set_busy` should render a spinner-prefixed message and run the timer."""
        from deepagents_code.config import get_glyphs

        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_busy("Switching model")
            await pilot.pause()
            msg = pilot.app.query_one("#status-message", Static)
            rendered = str(msg.render())
            assert "Switching model" in rendered
            # A spinner frame prefixes the message. Don't pin frame[0]: the
            # 0.1s timer may have ticked during the pause, so accept any frame.
            assert any(frame in rendered for frame in get_glyphs().spinner_frames)
            assert bar._spinner_timer is not None

    async def test_clear_busy_stops_spinner_and_clears_message(self) -> None:
        """Clearing the busy state should stop the timer and empty the slot."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_busy("Switching model")
            await pilot.pause()
            bar.set_busy("")
            await pilot.pause()
            msg = pilot.app.query_one("#status-message", Static)
            assert str(msg.render()) == ""
            assert bar._spinner_timer is None

    async def test_status_message_deferred_while_busy(self) -> None:
        """Regular status updates must not clobber an active busy indicator."""
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_busy("Switching model")
            await pilot.pause()
            bar.set_status_message("Executing")
            await pilot.pause()
            msg = pilot.app.query_one("#status-message", Static)
            assert "Switching" in str(msg.render())


class TestQueuedCount:
    """Tests for the queued-message count in the connection indicator."""

    async def test_combined_indicator_uses_ascii_separator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """ASCII glyph mode should not leak Unicode in the combined indicator."""
        monkeypatch.setattr(
            "deepagents_code.tui.widgets.status.get_glyphs",
            lambda: ASCII_GLYPHS,
        )
        async with StatusBarApp().run_test() as pilot:
            bar = pilot.app.query_one("#status-bar", StatusBar)
            bar.set_connection("reconnecting")
            bar.set_queued(2)
            await pilot.pause()
            indicator = pilot.app.query_one("#connection-indicator", Static)
            rendered = str(indicator.render())
            assert f" {ASCII_GLYPHS.bullet} " in rendered
            # Derive the forbidden separator from the Unicode glyph itself so the
            # guard can't drift to the wrong codepoint (the bullet is U+2022 `•`,
            # not the U+00B7 middle dot `·`).
            assert f" {UNICODE_GLYPHS.bullet} " not in rendered
