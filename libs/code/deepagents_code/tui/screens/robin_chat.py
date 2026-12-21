"""Text-only terminal frontend for Robin's remotely executed threads."""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import httpx
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.widgets import Input, RichLog, Static

from deepagents_code.client.robin import RobinError

if TYPE_CHECKING:
    from deepagents_code.client.robin import RobinClient


class RobinChat(App[None]):
    """Chat with one Robin thread without starting the local dcode runtime."""

    CSS_PATH = "robin_chat.tcss"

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

    @override
    def compose(self) -> ComposeResult:
        """Compose the transcript, live reply, status, and chat input.

        Yields:
            This chat's widgets.
        """
        yield Static("Robin · Cloud execution · Ctrl+Q to quit", markup=False)
        yield RichLog(id="transcript", wrap=True, markup=False)
        yield Static(id="reply", markup=False)
        yield Static(id="status", markup=False)
        yield Input(placeholder="Message Robin", disabled=True)

    def on_mount(self) -> None:
        """Load history before accepting input."""
        self._load_history()

    @work
    async def _load_history(self) -> None:
        self._pages = await self._client.pages_url() or self._pages
        self._show_thread()
        if self._thread:
            try:
                for kind, text in await self._client.history(self._thread):
                    self._write("You" if kind == "human" else "Robin", text)
            except httpx.HTTPError as exc:
                self._show_error(exc)
                return
        self._enable_input()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        """Send the chat input to Robin, one message at a time."""
        prompt = event.value.strip()
        if prompt and not event.input.disabled:
            event.input.disabled = True
            event.input.value = ""
            self._write("You", prompt)
            self._send(prompt)

    @work
    async def _send(self, prompt: str) -> None:
        reply = self.query_one("#reply", Static)
        chunks: list[str] = []
        try:
            if self._thread is None:
                self._thread = await self._client.create_thread(prompt, self._repo)
                self._show_thread()
            reply.update("Waiting for Robin...")
            async with self._client.reply(self._thread, prompt) as stream:
                async for chunk in stream:
                    chunks.append(chunk)
                    reply.update("".join(chunks))
                    reply.scroll_end(animate=False)
        except (httpx.HTTPError, RobinError) as exc:
            self._show_error(exc)
        finally:
            reply.update("")
            if chunks:
                self._write("Robin", "".join(chunks))
            self._enable_input()

    def _show_thread(self) -> None:
        status = (
            f"{self._pages}/agents/{self._thread}"
            if self._thread
            else "Your first message starts a private thread."
        )
        self.query_one("#status", Static).update(status)

    def _show_error(self, exc: httpx.HTTPError | RobinError) -> None:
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
        self._write("Error", message)

    def _write(self, speaker: str, content: str) -> None:
        self.query_one(RichLog).write(Text(f"{speaker}: {content}"))

    def _enable_input(self) -> None:
        chat_input = self.query_one(Input)
        chat_input.disabled = False
        chat_input.focus()
