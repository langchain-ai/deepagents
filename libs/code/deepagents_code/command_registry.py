"""Unified slash-command registry.

Every slash command is declared once as a `SlashCommand` entry in `COMMANDS`.
Bypass-tier frozensets and autocomplete entries are derived automatically — no
other file should hard-code command metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal, NamedTuple

if TYPE_CHECKING:
    from deepagents_code.skills.load import ExtendedSkillMetadata


class BypassTier(StrEnum):
    """Classification that controls whether a command can skip the message queue."""

    ALWAYS = "always"
    """Execute regardless of any busy state, including mid-thread-switch."""

    CONNECTING = "connecting"
    """Bypass during startup or startup failure, not during agent/shell work."""

    IMMEDIATE_UI = "immediate_ui"
    """Show local UI immediately; defer changes until their dependencies are ready."""

    SIDE_EFFECT_FREE = "side_effect_free"
    """Execute the side effect immediately; defer chat output until idle."""

    QUEUED = "queued"
    """Must wait in the queue when the app is busy."""


@dataclass(frozen=True, slots=True, kw_only=True)
class SlashCommand:
    """A single slash-command definition."""

    name: str
    """Canonical command name (e.g. `/quit`)."""

    description: str
    """Short user-facing description."""

    bypass_tier: BypassTier
    """Queue-bypass classification."""

    immediate_args: tuple[str, ...] = ()
    """Exact arguments that show UI or local state, including for aliases."""

    hidden_keywords: str = ""
    """Space-separated terms for fuzzy matching (never displayed)."""

    argument_hint: str = ""
    """Placeholder text for autocomplete when the command accepts args."""

    aliases: tuple[str, ...] = ()
    """Alternative names (e.g. `("/q",)` for `/quit`)."""

    experimental: bool = False
    """Whether autocomplete requires experimental mode."""

    session: Literal["any", "local", "hosted"] = "any"
    """Kind of session autocomplete offers the command in.

    `"local"` is a session on this machine, `"hosted"` a thread a hosting
    service runs (a Robin thread). A command typed anyway still runs, and says
    why it does not apply.
    """

    hosted_description: str = ""
    """What the command does in a hosted thread, when that differs.

    Some commands keep their name and do the hosting service's version of the
    job: the resume command lists the service's threads, not the ones saved here.
    `{service}` stands for the service's name.
    """

    hosted_argument_hint: str | None = None
    """Arguments the command takes in a hosted thread, when those differ."""

    def to_entry(self, *, hosted: str | None = None) -> CommandEntry:
        """Project this command into a `CommandEntry` for autocomplete.

        Args:
            hosted: Name of the service that runs the thread, when the session
                is not one on this machine.

        Returns:
            A `CommandEntry` carrying only the fields the autocomplete
                layer needs, worded for the kind of session.
        """
        description, argument_hint = self.description, self.argument_hint
        if hosted is not None:
            described = self.hosted_description.replace("{service}", hosted)
            description = described or description
            if self.hosted_argument_hint is not None:
                argument_hint = self.hosted_argument_hint
        return CommandEntry(
            name=self.name,
            description=description,
            hidden_keywords=self.hidden_keywords,
            argument_hint=argument_hint,
            aliases=self.aliases,
        )


COMPACT_CONTEXT = SlashCommand(
    name="/compact",
    description="Summarize older messages or choose the summarization model",
    bypass_tier=BypassTier.QUEUED,
    immediate_args=("model",),
    hidden_keywords="summary summarize model",
    argument_hint="[model [<spec>|clear]]",
    aliases=("/offload",),
)

RESUME_THREAD = SlashCommand(
    name="/resume",
    description="Browse and resume past threads",
    bypass_tier=BypassTier.IMMEDIATE_UI,
    hidden_keywords="continue history sessions back previous",
    argument_hint="[-r [ID]]",
    aliases=("/threads",),
    hosted_description="Browse your {service} threads and open one",
    hosted_argument_hint="",
)


CONTEXT_DOCTOR = SlashCommand(
    name="/context-doctor",
    description="Audit what a session injects and its estimated token cost",
    bypass_tier=BypassTier.QUEUED,
    hidden_keywords="tokens prompt skills memory mcp schemas bloat",
)


MCP = SlashCommand(
    name="/mcp",
    description="Manage MCP servers and authentication",
    bypass_tier=BypassTier.SIDE_EFFECT_FREE,
    hidden_keywords="servers oauth authenticate reconnect disable enable",
    argument_hint="[login <server> | reconnect]",
)


RECAP = SlashCommand(
    name="/recap",
    description="Summarize this session and its next step",
    bypass_tier=BypassTier.QUEUED,
    hidden_keywords="summary summarize catch up",
)


SELECT_MODEL = SlashCommand(
    name="/model",
    description="Switch models or edit model settings",
    bypass_tier=BypassTier.IMMEDIATE_UI,
    hosted_description="Choose the model {service} runs this thread with",
    hosted_argument_hint="[<model>]",
)


COMMANDS: tuple[SlashCommand, ...] = (
    SlashCommand(
        name="/agents",
        description="Browse and switch between available agents",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords="switch profile persona",
    ),
    SlashCommand(
        name="/auto",
        description="Switch to Auto approval mode or manage its classifier model",
        # Bare `/auto` still switches mode immediately (the switcher must work
        # mid-turn). `/auto model` with no further arguments only opens the
        # classifier picker, so it also bypasses (via IMMEDIATE_UI_ARG_FORMS);
        # `/auto model <spec>` and `/auto model clear` mutate classifier state
        # and wait for idle like every other argument form.
        bypass_tier=BypassTier.IMMEDIATE_UI,
        immediate_args=("model",),
        hidden_keywords=(
            "approval mode classifier automatic auto-approve shift+tab model"
        ),
        argument_hint="[model [<spec>|clear]]",
    ),
    SlashCommand(
        name="/manual",
        description="Switch to Manual approval mode",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="approval mode approve prompt review shift+tab",
    ),
    SlashCommand(
        name="/yolo",
        description="Switch to YOLO approval mode (no review)",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="approval mode unrestricted auto-approve dangerous shift+tab",
    ),
    SlashCommand(
        name="/auth",
        description="Connect and manage provider and service credentials",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords=(
            "key keys credential credentials login token api tracing langsmith"
        ),
        aliases=("/connect",),
    ),
    SlashCommand(
        name="/btw",
        description="Ask a side question without changing the conversation",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="aside question background",
        argument_hint="[question]",
    ),
    SlashCommand(
        name="/clear",
        description="Start a fresh thread",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="reset",
    ),
    SlashCommand(
        name="/copy",
        description="Copy the latest assistant message to clipboard",
        bypass_tier=BypassTier.QUEUED,
    ),
    SlashCommand(
        name="/context",
        description="Show current context window usage",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="tokens window usage remaining offload compact",
    ),
    CONTEXT_DOCTOR,
    SlashCommand(
        name="/cost",
        description="Show estimated thread cost",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hosted_description="Show what this thread has cost",
        hidden_keywords="price spend usage tokens dollars usd",
    ),
    SlashCommand(
        name="/force-clear",
        description="Recover a stuck session with a fresh thread",
        bypass_tier=BypassTier.ALWAYS,
        hidden_keywords="reset interrupt",
    ),
    SlashCommand(
        name="/goal",
        description="Set and manage a persistent objective with acceptance criteria",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        immediate_args=("model", "show", "status"),
        hidden_keywords=(
            "objective criteria acceptance amend pause resume rubric grader grading "
            "model iterations"
        ),
        argument_hint=(
            "[<objective>|amend <feedback>|pause|resume|show|clear|model|"
            "max-iterations]"
        ),
    ),
    SlashCommand(
        name="/editor",
        description="Open prompt in an external editor ($EDITOR)",
        bypass_tier=BypassTier.IMMEDIATE_UI,
    ),
    SlashCommand(
        name="/effort",
        description="Set reasoning effort for the current model",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords="reasoning thinking level",
        argument_hint="[<level>|clear]",
        hosted_argument_hint="[<level>]",
    ),
    MCP,
    SlashCommand(
        name="/plugins",
        description="Manage plugins",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords="plugin marketplace skills mcp enable disable install",
    ),
    SlashCommand(
        name="/prompts",
        description="Search and reuse a previous prompt",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords="history clipboard recent recall submitted",
    ),
    SELECT_MODEL,
    SlashCommand(
        name="/notifications",
        description="Review notifications and configure warning settings",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords="warnings alerts suppress startup yolo",
    ),
    COMPACT_CONTEXT,
    SlashCommand(  # Static alias; not auto-generated from skill discovery
        name="/remember",
        description="Save useful context to memory or skills",
        bypass_tier=BypassTier.QUEUED,
        argument_hint="[context]",
    ),
    # Keep after `/remember` so equal-score prefix ties resolve as
    # `re` → `/remember`, `rel` → `/reload`.
    SlashCommand(
        name="/reload",
        description="Reload environment and config",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="refresh plugin plugins marketplace",
    ),
    RECAP,
    SlashCommand(  # Static alias; not auto-generated from skill discovery
        name="/skill-creator",
        description="Create or refine agent skills",
        bypass_tier=BypassTier.QUEUED,
        argument_hint="[task]",
    ),
    SlashCommand(
        name="/rename",
        description="Rename this thread with a supplied or generated name",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="title name",
        argument_hint="[name]",
        hosted_description="Rename this thread",
    ),
    RESUME_THREAD,
    SlashCommand(
        name="/robin",
        description="Move this session to a Robin thread in the cloud",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="cloud remote hosted background agent langsmith",
        argument_hint="[owner/repo | thread | deployment URL]",
        session="local",
    ),
    SlashCommand(
        name="/local",
        description="Leave a Robin thread for a session on this machine",
        bypass_tier=BypassTier.ALWAYS,
        hidden_keywords="back return robin leave",
        session="hosted",
    ),
    SlashCommand(
        name="/open",
        description="Open this Robin thread, or its pull request, outside the terminal",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="browser link url share view robin pull request github",
        argument_hint="[web|desktop|pr]",
        session="hosted",
    ),
    SlashCommand(
        name="/trace",
        description="Open this thread in LangSmith",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
    ),
    SlashCommand(
        name="/tokens",
        description="Show token usage",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="cost",
    ),
    SlashCommand(
        name="/extensions",
        description="List loaded Python extensions and their provenance",
        bypass_tier=BypassTier.QUEUED,
        experimental=True,
    ),
    SlashCommand(
        name="/tools",
        description="List the tools available to the agent",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="mcp functions capabilities builtin built-in",
    ),
    SlashCommand(
        name="/rubric",
        description="Set explicit acceptance criteria for rubric grading",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        immediate_args=("model", "show", "status"),
        hidden_keywords="criteria acceptance grader grading evaluation iterations",
        argument_hint="[set|next|file|show|clear|model|max-iterations]",
        aliases=("/criteria",),
    ),
    SlashCommand(
        name="/restart",
        description="Restart the agent server",
        bypass_tier=BypassTier.ALWAYS,
        hidden_keywords="respawn server reconnect connect",
    ),
    SlashCommand(
        name="/theme",
        description="Change color theme",
        bypass_tier=BypassTier.IMMEDIATE_UI,
        hidden_keywords="dark light color appearance",
    ),
    SlashCommand(
        name="/scrollbar",
        description="Show or hide the chat scrollbar",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="scroll scroller bar vertical",
    ),
    SlashCommand(
        name="/timestamps",
        description="Show or hide message timestamps",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="time footer footers date dates",
    ),
    SlashCommand(
        name="/line-numbers",
        description="Show or hide line numbers in file diffs",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="diff gutter numbers lines",
    ),
    SlashCommand(
        name="/vim",
        description="Toggle Vim keybindings for input prompts",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
        hidden_keywords="vi keybindings modal normal insert",
    ),
    SlashCommand(
        name="/update",
        description="Check for and install updates",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="upgrade dependencies deps refresh",
        argument_hint="[--deps] [--prerelease]",
    ),
    SlashCommand(
        name="/install",
        description="Install an optional integration",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="extra extras add provider sandbox dependency",
        argument_hint="<extra> [--force]",
    ),
    SlashCommand(
        name="/uninstall",
        description="Remove an installed optional extra",
        bypass_tier=BypassTier.QUEUED,
        hidden_keywords="extra extras remove delete provider sandbox dependency",
        argument_hint="<extra>",
    ),
    SlashCommand(
        name="/auto-update",
        description="Turn automatic updates on or off",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
    ),
    SlashCommand(
        name="/changelog",
        description="Open the changelog in a browser",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
    ),
    SlashCommand(
        name="/version",
        description="Show version information",
        bypass_tier=BypassTier.CONNECTING,
        aliases=("/about",),
    ),
    SlashCommand(
        name="/feedback",
        description="Send feedback or report an issue",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
    ),
    SlashCommand(
        name="/docs",
        description="Open the docs",
        bypass_tier=BypassTier.SIDE_EFFECT_FREE,
    ),
    SlashCommand(
        name="/help",
        description="Show help and available commands",
        bypass_tier=BypassTier.IMMEDIATE_UI,
    ),
    SlashCommand(
        name="/quit",
        description="Exit app",
        bypass_tier=BypassTier.ALWAYS,
        hidden_keywords="close leave",
        aliases=("/q",),
    ),
)
"""All slash commands."""

_COMMANDS_BY_NAME = {
    name: command for command in COMMANDS for name in (command.name, *command.aliases)
}


def resolve_slash_command(name: str) -> SlashCommand | None:
    """Look up a command by its primary name or one of its aliases.

    Args:
        name: The slash-prefixed command token, without arguments.

    Returns:
        The registered definition, or `None` if the token is unknown.
    """
    return _COMMANDS_BY_NAME.get(name.lower())


# ---------------------------------------------------------------------------
# Derived bypass-tier frozensets
# ---------------------------------------------------------------------------


def _build_bypass_set(tier: BypassTier) -> frozenset[str]:
    """Build a frozenset of command names (including aliases) for a tier.

    Args:
        tier: The bypass tier to collect.

    Returns:
        Frozenset of all names and aliases that belong to `tier`.
    """
    return frozenset(
        name
        for name, command in _COMMANDS_BY_NAME.items()
        if command.bypass_tier == tier
    )


ALWAYS_IMMEDIATE: frozenset[str] = _build_bypass_set(BypassTier.ALWAYS)
"""Commands that execute regardless of any busy state."""

BYPASS_WHEN_CONNECTING: frozenset[str] = _build_bypass_set(BypassTier.CONNECTING)
"""Commands that bypass during startup, including startup failure."""

IMMEDIATE_UI: frozenset[str] = _build_bypass_set(BypassTier.IMMEDIATE_UI)
"""Bare commands that immediately show UI or local information."""

IMMEDIATE_UI_ARG_FORMS: dict[str, str] = {
    f"{name} {args}": f"{cmd.name} {args}"
    for cmd in COMMANDS
    for args in cmd.immediate_args
    for name in (cmd.name, *cmd.aliases)
}
"""Exact read-only forms and their canonical dispatch spelling."""

SIDE_EFFECT_FREE: frozenset[str] = _build_bypass_set(BypassTier.SIDE_EFFECT_FREE)
"""Commands whose side effect fires immediately; chat output deferred until idle."""

QUEUE_BOUND: frozenset[str] = _build_bypass_set(BypassTier.QUEUED)
"""Commands that must wait in the queue when the app is busy."""

HIDDEN_COMMANDS: frozenset[str] = frozenset({"/debug", "/debug-error"})
"""Power-user commands kept out of autocomplete and help."""

STARTUP_RECOVERY_COMMANDS: frozenset[str] = frozenset(
    {"/install", "/reload", "/update"}
)
"""`QUEUED`-tier commands that must still run when startup has failed.

When the configured model can't be built (e.g. its provider package is
missing) the server never starts and the app holds a `_server_startup_error`
state that parks queued messages. These are the recovery escape hatches for
that state — install the missing package, reload config/env, or upgrade the
tool — so they must bypass the queue rather than sit behind the very failure
they repair. `/model` and `/auth` already escape via `IMMEDIATE_UI` (which
opens a modal and defers the real work); the commands here instead perform
their repair work directly, so they stay `QUEUED` and rely on this exemption.
The bypass itself is gated in `_can_bypass_queue`. Every entry is also
`QUEUE_BOUND` — the recovery exemption is orthogonal to the normal queue.
"""

ALL_CLASSIFIED: frozenset[str] = (
    ALWAYS_IMMEDIATE
    | BYPASS_WHEN_CONNECTING
    | IMMEDIATE_UI
    | SIDE_EFFECT_FREE
    | QUEUE_BOUND
    | HIDDEN_COMMANDS
)
"""Union of all tiers plus hidden commands — used by drift tests."""


# ---------------------------------------------------------------------------
# Autocomplete entries
# ---------------------------------------------------------------------------


class CommandEntry(NamedTuple):
    """A single autocomplete entry for the slash-command controller."""

    name: str
    """Canonical command name (e.g. `/quit`).

    This is the machine name: it is matched against user input and inserted
    into the prompt on completion.
    """

    description: str
    """Short user-facing description."""

    hidden_keywords: str
    """Space-separated terms for fuzzy matching (never displayed)."""

    argument_hint: str
    """Placeholder text shown when the command accepts arguments (e.g. `[context]`)."""

    display_name: str = ""
    """Label shown in the autocomplete popup instead of `name`, when set.

    Lets a command present a short, friendly label (e.g. `/skill:review`) while
    still matching and inserting its full canonical `name`
    (e.g. `/skill:my-plugin:review`). Falls back to `name` when empty.
    """

    aliases: tuple[str, ...] = ()
    """Alternative command names used for autocomplete ranking."""

    def label(self) -> str:
        """Return the popup label, preferring `display_name` over `name`.

        Returns:
            The user-facing label for the autocomplete popup.
        """
        return self.display_name or self.name


def get_slash_commands(*, hosted: str | None = None) -> list[CommandEntry]:
    """Return autocomplete entries for slash commands.

    Args:
        hosted: Name of the service that runs the thread, when the session is
            not one on this machine.

    Returns:
        Autocomplete entries derived from `COMMANDS`, without the commands
            meant only for the other kind of session.
    """
    from deepagents_code._env_vars import EXPERIMENTAL, is_env_truthy

    experimental = is_env_truthy(EXPERIMENTAL)
    offered = {"any", "local" if hosted is None else "hosted"}
    return [
        command.to_entry(hosted=hosted)
        for command in COMMANDS
        if (experimental or not command.experimental) and command.session in offered
    ]


def parse_skill_command(command: str) -> tuple[str, str]:
    """Extract skill name and args from a `/skill:<name>` command.

    Args:
        command: The full command string (e.g., `/skill:web-research find X`).

    Returns:
        Tuple of `(skill_name, args)`.

            The skill name is normalized to lowercase. Both are empty strings
            when the command has no skill name after the prefix.
    """
    after_prefix = command[len("/skill:") :].strip()
    parts = after_prefix.split(maxsplit=1)
    if not parts or not parts[0]:
        return "", ""
    skill_name = parts[0].lower()
    args = parts[1] if len(parts) > 1 else ""
    return skill_name, args


_STATIC_SKILL_ALIASES: frozenset[str] = frozenset({"remember", "skill-creator"})
"""Built-in skill names that have a dedicated top-level slash command.

Only list skills whose `/skill:<name>` form is redundant because a `/<name>`
convenience alias exists in `COMMANDS`.  Do **not** add every command name
here — that would silently suppress unrelated user skills that happen to share a
name with a slash command (e.g., a user skill called `model` should still
appear as `/skill:model`).
"""


def _skill_command_entry(skill: ExtendedSkillMetadata) -> CommandEntry:
    """Build a single autocomplete entry for a discovered skill.

    Plugin skills carry a namespaced machine name (`plugin:sub:skill`). Their
    popup label is shortened to the terminal skill segment and their
    description is tagged with the plugin id, so the picker stays readable
    while completion still inserts the full canonical `/skill:` name.

    Returns:
        The autocomplete entry for the skill.
    """
    machine_name = f"/skill:{skill['name']}"
    is_plugin = skill.get("source") == "plugin"

    if is_plugin:
        terminal = skill["name"].rsplit(":", 1)[-1]
        display_name = f"/skill:{terminal}"
        plugin_id = skill["name"].split(":", 1)[0]
        description = f"({plugin_id}) {skill['description']}"
    else:
        display_name = ""
        description = skill["description"]

    return CommandEntry(
        name=machine_name,
        description=description,
        # Match on the full namespaced name and the terminal segment so both
        # `myplugin:review` and `review` surface the plugin skill.
        hidden_keywords=skill["name"].replace(":", " "),
        argument_hint="",
        display_name=display_name,
    )


def build_skill_commands(
    skills: list[ExtendedSkillMetadata],
) -> list[CommandEntry]:
    """Build autocomplete entries for discovered skills.

    Each skill becomes a `/skill:<name>` entry with its description
    and the skill name as a hidden keyword for fuzzy matching. Plugin skills
    keep their namespaced machine name for matching/insertion but present a
    short, source-tagged label in the popup.

    Skills that already have a dedicated slash command in `COMMANDS`
    (e.g., `remember` → `/remember`) are excluded to avoid duplicate
    autocomplete entries.

    Args:
        skills: List of discovered skill metadata.

    Returns:
        List of `CommandEntry` instances.
    """
    return [
        _skill_command_entry(skill)
        for skill in skills
        if skill["name"] not in _STATIC_SKILL_ALIASES
    ]
