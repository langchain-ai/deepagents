"""Chat command registry shared by the host and channel adapters.

Talon is an experimental runtime and is subject to change or removal at any time.

The host parses commands out of inbound message text, so this module is the one
place that knows which commands exist and how to describe them. Channel adapters
that can register commands with their platform -- Discord application commands,
for example -- build their registration from the same entries, so a new command
cannot appear in chat without also appearing wherever it is advertised.

This module deliberately imports nothing from the rest of Talon: both
`deepagents_talon.host` and the channel adapters depend on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

BrowserCommand = Literal["status", "show", "pause", "resume", "close", "downloads"]

BROWSER_ALIASES: Mapping[str, BrowserCommand] = MappingProxyType(
    {
        "browser status": "status",
        "browser downloads": "downloads",
        "show browser status": "status",
        "show the browser": "show",
        "pause the browser": "pause",
        "take over the browser": "pause",
        "resume the browser": "resume",
        "give control back to talon": "resume",
        "close the browser": "close",
    }
)
BROWSER_ACTIONS = {action: action for action in BROWSER_ALIASES.values()}
BROWSER_JOB_ACTIONS = {"job", "accept", "resume"}
BROWSER_JOB_USAGE = "Usage: /browser job <job-id> main|public, or /browser accept|resume <token>"
BROWSER_USAGE = "Usage: /browser status|show|pause|resume|close|downloads"

MAX_SUMMARY_CHARS = 100
"""Longest command summary Discord accepts as an application command description."""

_HELP_PREAMBLE = (
    "Talon is your personal agent in chat. Send a message to ask for help or get work done; "
    "ask for reminders or recurring tasks to schedule them. "
    "Each conversation keeps its context."
)
_HELP_TRAILER = (
    "MCP: Ask to view, add, update, or remove a server (Linux/macOS), "
    "then approve the change when prompted. Updated tools are available next turn.\n"
    "OAuth: Ask to authenticate a configured MCP server. Open the sign-in link, "
    "follow the prompts, and paste the full callback URL into the same chat when asked. "
    "Send /stop to cancel."
)


@dataclass(frozen=True, slots=True)
class ChatCommand:
    """One command a user can send in a chat.

    Args:
        name: Command name without its leading slash, for example `mcp-reload`.
            Lowercase, because platform command names are case-insensitive and
            Discord rejects anything else.
        summary: One-line description, reused verbatim for the `/help` listing and
            for platform command registration. At most `MAX_SUMMARY_CHARS`.
        hidden: Whether to leave the command out of `/help` and out of platform
            registration. A hidden command still runs when typed.
        argument: Description of the command's one optional free-text argument,
            for platforms that register arguments as typed options. `None` when
            the command takes no argument.
    """

    name: str
    summary: str
    hidden: bool = False
    argument: str | None = None

    @property
    def text(self) -> str:
        """Command as it appears in message text, including the leading slash."""
        return f"/{self.name}"


CHAT_COMMANDS: tuple[ChatCommand, ...] = (
    ChatCommand("help", "Show this guide."),
    ChatCommand("new", "Stop current work and start a fresh conversation."),
    ChatCommand("stop", "Stop current work."),
    ChatCommand("mcp-reload", "Reload MCP configuration after manual edits."),
    ChatCommand("status", "Show conversation context and estimated token usage."),
    ChatCommand(
        "pair",
        "Operator only: list, approve, or revoke paired DM senders.",
        # Takes arguments, which a bare platform registration cannot carry.
        hidden=True,
    ),
    ChatCommand(
        "model",
        "Show this chat's model, list available models, or switch models.",
        argument="A provider to list, a provider:model to switch to, or default.",
    ),
    ChatCommand(
        "effort",
        "Show or set reasoning effort for the current model across chats.",
        argument="A supported effort level, or default to restore provider defaults.",
    ),
    ChatCommand(
        "planner",
        "Show Planner status, or turn it on, off, or reset its thread.",
        argument="on, off, or reset.",
    ),
    ChatCommand(
        "browser",
        "Owner only: browser controls, completed downloads, and scheduled handoffs.",
        argument="status, show, pause, resume, close, or downloads.",
    ),
)
"""Every command the host dispatches, in the order `/help` lists them."""

HELP = CHAT_COMMANDS[0].text
NEW = CHAT_COMMANDS[1].text
STOP = CHAT_COMMANDS[2].text
MCP_RELOAD = CHAT_COMMANDS[3].text
CONTEXT_DOCTOR = CHAT_COMMANDS[4].text
PAIR = CHAT_COMMANDS[5].text
MODEL = CHAT_COMMANDS[6].text
EFFORT = CHAT_COMMANDS[7].text
PLANNER = CHAT_COMMANDS[8].text
BROWSER = CHAT_COMMANDS[9].text

COMMANDS_BY_NAME: Mapping[str, ChatCommand] = MappingProxyType(
    {command.name: command for command in CHAT_COMMANDS},
)
"""Commands keyed by bare name, for resolving a platform command invocation."""


def visible_commands() -> tuple[ChatCommand, ...]:
    """Return the commands to advertise in `/help` and to platform registries.

    Returns:
        Every command that is not hidden, in registry order.
    """
    return tuple(command for command in CHAT_COMMANDS if not command.hidden)


def build_help_message() -> str:
    """Build the `/help` response.

    Returns:
        Guide text listing every visible command with its summary.
    """
    listing = "\n".join(f"{command.text} — {command.summary}" for command in visible_commands())
    return f"{_HELP_PREAMBLE}\n\n{listing}\n\n{_HELP_TRAILER}"
