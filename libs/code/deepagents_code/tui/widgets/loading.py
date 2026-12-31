"""Loading widget with animated spinner for agent activity."""

from __future__ import annotations

from time import time
from typing import TYPE_CHECKING

from textual.containers import Horizontal
from textual.content import Content
from textual.widgets import Static

from deepagents_code.config import get_glyphs
from deepagents_code.formatting import format_duration
from deepagents_code.tui.widgets._layout_once import lays_out_once
from deepagents_code.tui.widgets._static_update import update_in_place

if TYPE_CHECKING:
    from textual.app import ComposeResult
    from textual.await_remove import AwaitRemove
    from textual.timer import Timer


class Spinner:
    """Animated spinner using charset-appropriate frames."""

    def __init__(self) -> None:
        """Initialize spinner."""
        self._position = 0

    @property
    def frames(self) -> tuple[str, ...]:
        """Spinner frames from glyphs config."""
        return get_glyphs().spinner_frames

    def next_frame(self) -> str:
        """Get next animation frame.

        Returns:
            The next spinner character in the animation sequence.
        """
        frames = self.frames
        frame = frames[self._position]
        self._position = (self._position + 1) % len(frames)
        return frame

    def current_frame(self) -> str:
        """Get current frame without advancing.

        Returns:
            The current spinner character.
        """
        return self.frames[self._position]


@lays_out_once()
class _LoadingRow(Horizontal):
    """Single-pass container row for `LoadingWidget`."""


@lays_out_once()
class _LoadingPart(Static):
    """Single-pass text cell for `LoadingWidget`."""


@lays_out_once()
class LoadingWidget(Static):
    """Animated loading indicator with status text and elapsed time.

    Displays: <spinner> Thinking… (high effort, 3s, esc to interrupt)
    """

    DEFAULT_CSS = """
    LoadingWidget {
        height: auto;
        padding: 0 1;
        margin: 0 0 1 0;
    }

    LoadingWidget .loading-container {
        height: auto;
        width: 100%;
    }

    LoadingWidget .loading-spinner {
        width: auto;
        color: $primary;
    }

    LoadingWidget .loading-status {
        width: auto;
        color: $primary;
    }

    LoadingWidget .loading-hint {
        width: auto;
        color: $text-muted;
        margin-left: 1;
    }
    """

    def __init__(
        self,
        status: str = "Thinking",
        *,
        started_at: float | None = None,
        effort: str | None = None,
    ) -> None:
        """Initialize loading widget.

        Args:
            status: Initial status text to display
            started_at: Turn start time (`time.time()` epoch seconds) the
                elapsed counter counts from. Pass the time the user's prompt
                was accepted so the counter includes pre-stream setup;
                defaults to widget mount.
            effort: Selected reasoning effort to name in the hint, or `None`
                to leave it out.
        """
        super().__init__()
        self._status = status
        self._effort = effort
        self._spinner = Spinner()
        self._start_time = started_at
        self._spinner_widget: Static | None = None
        self._status_widget: Static | None = None
        self._hint_widget: Static | None = None
        self._animation_timer: Timer | None = None
        self._paused = False
        self._paused_elapsed: float = 0.0

    def compose(self) -> ComposeResult:
        """Compose the loading widget layout.

        Yields:
            Widgets for spinner, status text, and hint.
        """
        with _LoadingRow(classes="loading-container"):
            self._spinner_widget = _LoadingPart(
                self._spinner.current_frame(), classes="loading-spinner"
            )
            yield self._spinner_widget

            self._status_widget = _LoadingPart(
                self._status_text(), classes="loading-status"
            )
            yield self._status_widget

            self._hint_widget = _LoadingPart(self._hint_text(0), classes="loading-hint")
            yield self._hint_widget

    def on_mount(self) -> None:
        """Start animation on mount.

        Preserves `_start_time` when the widget is remounted (e.g., after
        being removed and re-added for repositioning) so the elapsed-time
        counter doesn't reset. Repositioning via `move_child` avoids the
        remount path entirely, but this guard keeps the behavior correct
        if any caller ever falls back to remove + mount.
        """
        if self._start_time is None:
            self._start_time = time()
        self._animation_timer = self.set_interval(0.1, self._update_animation)

    def on_unmount(self) -> None:
        """Stop the animation timer when the widget leaves the DOM."""
        self._stop_timer()

    def remove(self) -> AwaitRemove:
        """Stop animation before delegating DOM removal to Textual.

        Returns:
            Awaitable that completes once the widget is removed from the DOM.
        """
        self._stop_timer()
        return super().remove()

    def _stop_timer(self) -> None:
        """Stop the animation timer if it is running."""
        if self._animation_timer is not None:
            self._animation_timer.stop()
            self._animation_timer = None

    def _update_animation(self) -> None:
        """Update spinner and elapsed time."""
        if self._paused:
            return

        if self._spinner_widget:
            update_in_place(self._spinner_widget, self._spinner.next_frame())

        if self._hint_widget and self._start_time is not None:
            elapsed = int(time() - self._start_time)
            update_in_place(self._hint_widget, self._hint_text(elapsed))

    def _status_text(self) -> str:
        return f" {self._status}{get_glyphs().ellipsis} "

    def _hint_text(self, elapsed: int) -> str:
        """Build the running hint, leading with the effort when one is set.

        Args:
            elapsed: Seconds since the turn started.

        Returns:
            Hint text such as `(high effort, 3s, esc to interrupt)`.
        """
        effort = f"{self._effort} effort, " if self._effort else ""
        return f"({effort}{format_duration(elapsed)}, esc to interrupt)"

    def set_effort(self, effort: str | None) -> None:
        """Update the reasoning effort named in the hint.

        The hint text refreshes on the next animation tick.

        Args:
            effort: Selected reasoning effort, or `None` to leave it out.
        """
        self._effort = effort

    def set_status(self, status: str) -> None:
        """Update the status text.

        Args:
            status: New status text
        """
        self._status = status
        if self._status_widget:
            # `_set_spinner` repeats the current status after every tool call,
            # and `Static.update` would relayout the whole screen each time.
            update_in_place(self._status_widget, self._status_text())

    def pause(self, status: str = "Awaiting decision") -> None:
        """Pause the animation and update status.

        Args:
            status: Status to show while paused
        """
        self._paused = True
        if self._start_time is not None:
            self._paused_elapsed = time() - self._start_time
        self._status = status
        if self._status_widget:
            self._status_widget.update(self._status_text())
        if self._hint_widget:
            # Display whole seconds to match the live counter in
            # `_update_animation`; `_paused_elapsed` stays a float only so
            # `resume()` can rebase `_start_time` with sub-second precision.
            self._hint_widget.update(
                f"(paused at {format_duration(int(self._paused_elapsed))})"
            )
        if self._spinner_widget:
            self._spinner_widget.update(Content.styled(get_glyphs().pause, "dim"))

    def resume(self) -> None:
        """Resume the animation, excluding the paused interval from elapsed time.

        Rebases `_start_time` forward by the paused duration so the elapsed-time
        counter continues from where it paused rather than counting the wait.

        No-op when not currently paused. This method is wired both as a
        `Future.add_done_callback` and as a self-healing net in the app's
        `_set_spinner`, so it can fire on a widget that was never paused (e.g.
        one created to replace the paused spinner mid-approval). Returning early
        there avoids rebasing the start time or clobbering that widget's status.
        """
        if not self._paused:
            # Load-bearing guard: resuming a never-paused (or replacement)
            # widget must not rebase `_start_time` with a stale
            # `_paused_elapsed`, which would silently jump its timer.
            return
        self._start_time = time() - self._paused_elapsed
        self._paused = False
        self._status = "Thinking"
        if self._status_widget:
            self._status_widget.update(self._status_text())

    def stop(self) -> None:
        """Stop the animation (widget will be removed by caller)."""
        self._stop_timer()
