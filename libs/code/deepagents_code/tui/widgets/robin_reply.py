"""Transcript widget for Robin channel-reply tool calls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from textual.containers import Vertical
from textual.content import Content
from textual.style import Style as TStyle
from textual.widgets import Static

from deepagents_code.client.robin_replies import (
    ReplyChannel,
    delivery_error_detail,
    delivery_label,
    delivery_state,
    extract_robin_reply,
    parse_reply_result,
)
from deepagents_code.config import get_glyphs
from deepagents_code.tui.widgets.final_markdown import FinalMarkdown
from deepagents_code.tui.widgets.messages import _pointer_shape_for

if TYPE_CHECKING:
    from textual.app import ComposeResult
    from textual.events import MouseMove


class RobinReplyMessage(Vertical):
    """Visible transcript message for a Robin `slack_reply` or `linear_comment` call."""

    DEFAULT_CSS = """
    RobinReplyMessage {
        height: auto;
        padding: 0 1;
        margin: 0 0 1 0;
    }

    RobinReplyMessage .reply-header {
        height: auto;
        color: $text-muted;
        margin-bottom: 0;
    }

    RobinReplyMessage .reply-header.-failed {
        color: $error;
    }

    RobinReplyMessage .reply-header.-unconfirmed {
        color: $warning;
    }

    RobinReplyMessage .reply-body {
        height: auto;
        margin-top: 0;
    }

    RobinReplyMessage .reply-options {
        height: auto;
        color: $text-muted;
        margin-top: 1;
    }

    RobinReplyMessage .reply-error {
        height: auto;
        color: $error;
        margin-top: 1;
    }
    """

    def __init__(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        body: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize a Robin reply message widget.

        Args:
            tool_name: Reply tool name (`slack_reply` or `linear_comment`).
            args: Tool arguments containing the reply body, blocks, or options.
            body: Optional pre-extracted reply body (used during history restore).
            **kwargs: Additional arguments forwarded to `Vertical`.
        """
        super().__init__(**kwargs)
        self._tool_name = tool_name
        self._args: dict[str, Any] = dict(args) if args else {}
        spec = extract_robin_reply(tool_name, self._args)
        self._channel: ReplyChannel = (
            spec.channel
            if spec is not None
            else ("linear" if tool_name == "linear_comment" else "slack")
        )
        self._body = body if body is not None else (spec.body if spec else "")
        self._options = spec.options if spec is not None else ()
        self._status = "pending"
        self._output = ""
        self._reject_reason: str | None = None
        self._header_widget: Static | None = None
        self._error_widget: Static | None = None

    @property
    def tool_name(self) -> str:
        """Underlying reply tool name."""
        return self._tool_name

    @property
    def args(self) -> dict[str, Any]:
        """Underlying reply tool arguments."""
        return self._args

    @property
    def reply_text(self) -> str:
        """Plain Markdown body shown to the user (used by `/copy`)."""
        return self._body

    @property
    def deferred_success_output(self) -> str | None:
        """Reply tools never use `ask_user`'s deferred-success lifecycle."""
        return None

    @property
    def is_awaiting_deferred_result(self) -> bool:
        """Reply tools never wait on a deferred `ask_user` result."""
        return False

    def compose(self) -> ComposeResult:
        """Compose header, Markdown body, optional options line, and error slot.

        Yields:
            Delivery header, Markdown body (if non-empty), optional options
                line, and error slot.
        """
        self._header_widget = Static(
            self._format_header(),
            classes="reply-header",
            id="reply-header",
        )
        yield self._header_widget

        if self._body:
            yield FinalMarkdown(
                self._body,
                id="reply-content",
                classes="reply-body",
            )

        if self._options:
            yield Static(
                self._format_options(),
                classes="reply-options",
                id="reply-options",
            )

        self._error_widget = Static(
            "",
            classes="reply-error",
            id="reply-error",
        )
        self._error_widget.display = False
        yield self._error_widget

    def on_mount(self) -> None:
        """Sync header and error state set before the widget mounted."""
        self._refresh_delivery_ui()

    def on_mouse_move(self, event: MouseMove) -> None:
        """Match the pointer shape to links and selectable text."""
        self.styles.pointer = _pointer_shape_for(event)

    def on_leave(self) -> None:
        """Reset pointer shape when leaving the message."""
        self.styles.pointer = "default"

    def _format_header(self) -> Content:
        """Return the delivery-status header, linked when a Slack URL exists."""
        result = parse_reply_result(self._output)
        state = delivery_state(self._status, result)
        label = delivery_label(
            self._channel,
            state,
            ellipsis=get_glyphs().ellipsis,
        )
        if state == "delivered" and result is not None and result.message_url:
            return Content.assemble((label, TStyle(link=result.message_url)))
        return Content(label)

    def _format_options(self) -> Content:
        """Return option button labels formatted as a separator-delimited line."""
        sep = f" {get_glyphs().separator} "
        joined = sep.join(self._options)
        return Content.from_markup("Options: $opts", opts=joined)

    def _refresh_delivery_ui(self) -> None:
        """Update header text/classes and optional error detail if mounted."""
        result = parse_reply_result(self._output)
        state = delivery_state(self._status, result)
        if self._header_widget is not None:
            self._header_widget.update(self._format_header())
            self._header_widget.set_class(state == "failed", "-failed")
            self._header_widget.set_class(state == "unconfirmed", "-unconfirmed")

        if self._error_widget is not None:
            detail = delivery_error_detail(
                self._status,
                result,
                self._output,
                self._reject_reason,
            )
            if detail:
                self._error_widget.update(Content.from_markup("$detail", detail=detail))
                self._error_widget.display = True
            else:
                self._error_widget.update("")
                self._error_widget.display = False

    def set_running(self) -> None:
        """Mark the reply as actively sending."""
        self._status = "running"
        self._refresh_delivery_ui()

    def pause_running(self) -> None:
        """Pause active sending indicator during an interrupt."""
        if self._status == "running":
            self._status = "pending"
            self._refresh_delivery_ui()

    def set_success(self, output: str = "") -> None:
        """Record the tool result and update delivery status."""
        self._status = "success"
        self._output = output
        self._refresh_delivery_ui()

    def set_success_with_caveat(self, caveat: str, output: str = "") -> bool:
        """Record a successful result without showing a file-diff caveat.

        Returns:
            Always `False`, since reply rows never render file-diff caveats.
        """
        del caveat
        self.set_success(output)
        return False

    def set_error(self, error: str) -> None:
        """Mark the reply as failed to deliver."""
        self._status = "error"
        self._output = error
        self._refresh_delivery_ui()

    def set_rejected(self, *, reason: str | None = None) -> None:
        """Mark the reply as rejected before delivery."""
        self._status = "rejected"
        self._reject_reason = reason
        self._refresh_delivery_ui()

    def set_skipped(self) -> None:
        """Mark the reply as skipped before delivery."""
        self._status = "skipped"
        self._refresh_delivery_ui()

    def set_awaiting_approval(self) -> None:
        """Mark the reply as paused for approval."""
        self.pause_running()

    def clear_awaiting_approval(self) -> None:
        """Clear approval wait state."""

    def clear_deferred_success(self) -> None:
        """No-op: reply widgets do not track deferred `ask_user` outcomes."""

    @staticmethod
    def settle_deferred_success() -> bool:
        """Return `False`: reply widgets never hold deferred `ask_user` outcomes."""
        return False

    def mark_superseded_by_diff(self) -> None:
        """No-op: reply widgets are never superseded by file diffs."""
