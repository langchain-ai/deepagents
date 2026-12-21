"""Terminal frontend for Robin's remotely executed threads."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import httpx
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.widgets import Input, Static

from deepagents_code import theme
from deepagents_code.client.robin import (
    Asked,
    RobinError,
    Said,
    ToolCalled,
    ToolReturned,
)
from deepagents_code.tui.widgets.loading import Spinner
from deepagents_code.tui.widgets.messages import (
    AssistantMessage,
    ErrorMessage,
    ToolCallMessage,
    UserMessage,
)

if TYPE_CHECKING:
    from textual.widget import Widget

    from deepagents_code.client.robin import Activity, RobinClient

_TOOL_NAMES = {"eval": "js_eval"}
"""Robin's tools that dcode shows under another name.

Robin runs the JavaScript interpreter under its default name, `eval`. dcode
names the same tool `js_eval` and renders its program and output by that name.
"""


class RobinChat(App[None]):
    """Chat with one Robin thread without starting the local dcode runtime."""

    CSS_PATH = "robin_chat.tcss"
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("ctrl+o", "toggle_tool", "Toggle tool details", show=False)
    ]

    def __init__(
        self, client: RobinClient, backend: str, thread: str | None, repo: str | None
    ) -> None:
        """Configure the remote thread or the repo for a new thread."""
        super().__init__()
        self._client = client
        # Where thread links open; the deployment's API origin until it names its pages.
        self._pages = backend.rstrip("/")
        self._thread = thread
        self._repo = repo
        self._reply: AssistantMessage | None = None
        self._speaking: str | None = None
        self._calls: set[str] = set()
        self._unanswered: dict[str, ToolCallMessage] = {}
        self._spinner = Spinner()

    @override
    def get_theme_variable_defaults(self) -> dict[str, str]:
        """Define the colors dcode's message widgets style themselves with.

        Returns:
            dcode's own CSS variables for the active theme.
        """
        return theme.get_css_variable_defaults(colors=theme.get_theme_colors(self))

    @override
    def compose(self) -> ComposeResult:
        """Compose the transcript, activity line, status, and chat input.

        Yields:
            This chat's widgets.
        """
        yield Static("Robin · Cloud execution · Ctrl+Q to quit", markup=False)
        yield VerticalScroll(id="transcript")
        yield Static(id="working", markup=False)
        yield Static(id="status", markup=False)
        yield Input(placeholder="Message Robin", disabled=True)

    def on_mount(self) -> None:
        """Load history before accepting input."""
        self.query_one("#transcript", VerticalScroll).anchor()
        self.set_interval(0.1, self._spin)
        self._load_history()

    @work
    async def _load_history(self) -> None:
        self._pages = await self._client.pages_url() or self._pages
        self._show_thread()
        if self._thread:
            try:
                for item in await self._client.history(self._thread):
                    await self._show(item, live=False)
                await self._end_turn()
            except httpx.HTTPError as exc:
                await self._show_error(exc)
                return
        self._enable_input()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Send the chat input to Robin, one message at a time."""
        prompt = event.value.strip()
        if prompt and not event.input.disabled:
            event.input.disabled = True
            event.input.value = ""
            self._send(prompt)

    @work
    async def _send(self, prompt: str) -> None:
        self._set_working(working=True)
        try:
            await self._show(Asked(prompt), live=True)
            if self._thread is None:
                self._thread = await self._client.create_thread(prompt, self._repo)
                self._show_thread()
            async with self._client.reply(self._thread, prompt) as stream:
                async for activity in stream:
                    await self._show(activity, live=True)
        except (httpx.HTTPError, RobinError) as exc:
            await self._show_error(exc)
        finally:
            await self._end_turn()
            self._set_working(working=False)
            self._enable_input()

    async def _show(self, item: Asked | Activity, *, live: bool) -> None:
        """Add one thing that was said or done to the transcript.

        Args:
            item: What to show.
            live: Whether it is happening now, as opposed to read from history.
                Only a live tool call shows as running and is timed.
        """
        match item:
            case Asked(text):
                await self._mount(UserMessage(text, detect_mode=False))
            case Said():
                await self._say(item)
            case ToolCalled(call, name, args) if call not in self._calls:
                row = ToolCallMessage(_TOOL_NAMES.get(name, name), args)
                self._calls.add(call)
                self._unanswered[call] = row
                await self._mount(row)
                if live:
                    row.set_running()
            case ToolReturned(call, output, failed):
                if row := self._unanswered.pop(call, None):
                    (row.set_error if failed else row.set_success)(output)

    async def _say(self, said: Said) -> None:
        reply = self._reply
        # A turn that calls tools speaks in several messages; each is its own block.
        if reply is None or self._speaking != said.message:
            reply = AssistantMessage()
            await self._mount(reply)
            self._speaking = said.message
        await reply.append_content(said.text)

    async def _mount(self, widget: Widget) -> None:
        if self._reply is not None:
            await self._reply.stop_stream()
        self._reply = widget if isinstance(widget, AssistantMessage) else None
        await self.query_one("#transcript", VerticalScroll).mount(widget)

    async def _end_turn(self) -> None:
        if self._reply is not None:
            await self._reply.stop_stream()
            self._reply = None
        # A call with no result is still running in Robin, or was cut short.
        for row in self._unanswered.values():
            row.pause_running()
        self._unanswered.clear()

    def action_toggle_tool(self) -> None:
        """Open or close the latest tool call, as its own hint offers."""
        rows = self.query(ToolCallMessage)
        if not rows:
            return
        row = rows.last()
        if row.has_expandable_args:
            row.toggle_args()
        elif row.has_output:
            row.toggle_output()

    def _show_thread(self) -> None:
        status = (
            f"{self._pages}/agents/{self._thread}"
            if self._thread
            else "Your first message starts a private thread."
        )
        self.query_one("#status", Static).update(status)

    async def _show_error(self, exc: httpx.HTTPError | RobinError) -> None:
        if isinstance(exc, RobinError):
            message = str(exc)
        elif isinstance(exc, httpx.HTTPStatusError):
            message = (
                f"Robin returned HTTP {exc.response.status_code}. "
                "Check sign-in, thread, and repository access."
            )
        else:
            message = (
                "Connection to Robin interrupted. "
                "Check the thread in Robin before resending."
            )
        await self._mount(ErrorMessage(message))

    def _set_working(self, *, working: bool) -> None:
        self.query_one("#working", Static).display = working

    def _spin(self) -> None:
        working = self.query_one("#working", Static)
        if working.display:
            working.update(f"{self._spinner.next_frame()} Robin is working")

    def _enable_input(self) -> None:
        chat_input = self.query_one(Input)
        chat_input.disabled = False
        chat_input.focus()
