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
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

MAX_SUMMARY_CHARS = 100
"""Longest command summary Discord accepts as an application command description."""

_HELP_PREAMBLE = (
    "Talon is your personal agent in chat. Send a message to ask for help or get work done; "
    "ask for reminders or recurring tasks to schedule them. "
    "Each conversation keeps its context."
)
_HELP_TRAILER = (
    "Privacy pauses LangSmith tracing and searchable history. Database checkpoints survive "
    "restarts until /new or /privacy off. Chat platforms, model providers and tools may "
    "retain data. In Slack DMs, use /talon privacy on.\n"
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
    ChatCommand("help", "Show this guide.", argument="Use goal for detailed goal commands."),
    ChatCommand("new", "Start a fresh conversation without stopping goals."),
    ChatCommand("stop", "Stop the current turn without stopping goals."),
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
        "goal",
        "Operator only: start or manage goals here. See /help goal for commands.",
        argument="An objective or a command. Use /help goal for details.",
    ),
    ChatCommand(
        "privacy",
        "Check privacy for this conversation. Operators can use /privacy on or /privacy off.",
        argument="Use on or off to switch modes, or omit to check privacy.",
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
GOAL = CHAT_COMMANDS[8].text
PRIVACY = CHAT_COMMANDS[9].text

GOAL_HELP = """/goal <objective> — Start a finite goal and draft its completion criteria.
/goal — Summarize unfinished goals here.
/goal list — Show unfinished goals in detail.
/goal list all — Include completed goals.
/goal show <ID> — Show one goal and its criteria.
/goal pause [ID] or /goal pause all — Stop work until you resume it.
/goal pause <ID> until goal <N> completes — Allow automatic resume after that goal completes.
/goal pause <ID> until <condition> — Ask for confirmation when a check reports the change.
/goal resume [ID] — Continue a paused goal.
/goal clear [ID] or /goal clear all — Cancel and remove goals.
/goal amend [ID] <objective> — Replace the objective and redraft criteria.
/goal direct [ID] <direction> — Update instructions and criteria.
/goal answer [ID] <answer> — Answer a pending question, not a tool approval.
/goal defer — Set the current request aside for later.
/goal files [ID] on|off — Allow or stop file delivery.
/goal files all off — Stop file delivery for all your goals here.

Omit [ID] only when you have one unfinished goal here."""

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


def command_name(text: str) -> str | None:
    """Parse a slash command, including bot-addressed variants.

    Args:
        text: Incoming chat message.

    Returns:
        Lowercase command without the bot suffix, or `None` for ordinary chat.
    """
    parts = text.strip().split(maxsplit=1)
    if not parts:
        return None
    first = parts[0].lower()
    if not first.startswith("/"):
        return None
    return first.split("@", maxsplit=1)[0]
