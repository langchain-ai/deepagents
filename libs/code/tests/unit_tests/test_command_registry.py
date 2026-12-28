"""Unit tests for the unified slash-command registry."""

from __future__ import annotations

from deepagents_code.command_registry import (
    ALWAYS_IMMEDIATE,
    COMMANDS,
    HIDDEN_COMMANDS,
    IMMEDIATE_UI,
    IMMEDIATE_UI_ARG_FORMS,
    QUEUE_BOUND,
    STARTUP_RECOVERY_COMMANDS,
    get_slash_commands,
    resolve_slash_command,
)


class TestCommandIntegrity:
    """Validate structural invariants of the COMMANDS registry."""


def test_resolve_slash_command_uses_the_same_definition_for_every_spelling() -> None:
    for command in COMMANDS:
        for name in (command.name, *command.aliases):
            assert resolve_slash_command(name.upper()) is command

    assert resolve_slash_command("/not-a-command") is None


class TestBypassTiers:
    """Validate derived bypass-tier frozensets."""

    def test_startup_recovery_commands_are_queue_bound(self) -> None:
        # The recovery exemption is orthogonal to the normal tier: every
        # recovery command keeps its QUEUED tier and only gains an extra
        # failed-startup bypass. If one drifts to another tier, the comment
        # in STARTUP_RECOVERY_COMMANDS (and the bypass rationale) goes stale.
        assert STARTUP_RECOVERY_COMMANDS <= QUEUE_BOUND

    def test_startup_recovery_commands_are_known(self) -> None:
        names = {cmd.name for cmd in COMMANDS}
        assert names >= STARTUP_RECOVERY_COMMANDS

    def test_immediate_ui_arg_forms_extend_known_commands(self) -> None:
        """Selector-opening forms must belong to registered commands."""
        names = {name for cmd in COMMANDS for name in (cmd.name, *cmd.aliases)}
        for form in IMMEDIATE_UI_ARG_FORMS:
            base = form.split(maxsplit=1)[0]
            assert base in names


class TestSlashCommands:
    """Validate the get_slash_commands() autocomplete list."""

    def test_a_session_on_this_machine_is_not_offered_hosted_only_commands(
        self,
    ) -> None:
        names = {entry.name for entry in get_slash_commands()}

        assert "/robin" in names
        assert not {"/open", "/local"} & names

    def test_a_hosted_thread_is_offered_its_own_commands_and_not_the_way_in(
        self,
    ) -> None:
        names = {entry.name for entry in get_slash_commands(hosted="Elsewhere")}

        assert {"/open", "/local", "/help"} <= names
        assert "/robin" not in names

    def test_a_hosted_thread_words_commands_for_what_they_do_there(self) -> None:
        """Commands that do the hosting service's version of the job say so."""
        local = {entry.name: entry for entry in get_slash_commands()}
        hosted = {entry.name: entry for entry in get_slash_commands(hosted="Elsewhere")}

        assert local["/resume"].description == "Browse and resume past threads"
        assert local["/resume"].argument_hint == "[-r [ID]]"
        # Named for the service that hosts the thread, whichever it is.
        assert hosted["/resume"].description == (
            "Browse your Elsewhere threads and open one"
        )
        assert hosted["/model"].description == (
            "Choose the model Elsewhere runs this thread with"
        )
        # Nothing saved on this machine to resume by ID.
        assert hosted["/resume"].argument_hint == ""
        # A hosted thread always runs with some effort: there is none to clear.
        assert (local["/effort"].argument_hint, hosted["/effort"].argument_hint) == (
            "[<level>|clear]",
            "[<level>]",
        )
        assert "generated" not in hosted["/rename"].description
        # A command that does the same job either way keeps its wording.
        assert hosted["/theme"] == local["/theme"]


class TestHiddenCommands:
    """`HIDDEN_COMMANDS` membership and autocomplete absence."""

    def test_hidden_not_in_autocomplete(self) -> None:
        names = {entry.name for entry in get_slash_commands()}
        for hidden in HIDDEN_COMMANDS:
            assert hidden not in names, (
                f"Hidden command {hidden!r} leaked into get_slash_commands()"
            )


class TestRestartCommand:
    """Validate the `/restart` entry specifically."""

    def test_restart_registered_for_autocomplete(self) -> None:
        restart_entry = next(
            entry for entry in get_slash_commands() if entry.name == "/restart"
        )

        # The generated catalog check pins exact wording; here we only assert
        # the entry is registered with a non-empty description.
        assert restart_entry.description

    def test_restart_classified_as_always_immediate(self) -> None:
        assert "/restart" in ALWAYS_IMMEDIATE
        assert "/restart" not in HIDDEN_COMMANDS


class TestAgentsCommand:
    """Validate the `/agents` entry specifically.

    The `/agents` command is reachable via fuzzy hidden-keyword matches
    (`switch`, `profile`, `persona`). Dropping any of those would silently
    regress discoverability.
    """


class TestMCPCommand:
    """Validate the `/mcp` entry specifically.

    `/mcp` now accepts an optional `login <server>` subcommand, so the
    entry must expose an argument hint that surfaces this in autocomplete
    without breaking the bare-form viewer invocation.
    """

    def test_mcp_hidden_keywords_cover_oauth(self) -> None:
        mcp_cmd = next(cmd for cmd in COMMANDS if cmd.name == "/mcp")
        keywords = mcp_cmd.hidden_keywords.split()
        assert "oauth" in keywords or "authenticate" in keywords


class TestToolsCommand:
    """Validate the `/tools` entry specifically."""


class TestCostCommand:
    """Validate `/cost` registration and discoverability metadata."""


class TestGoalCommand:
    """Validate the `/goal` entry specifically.

    `/goal` aliases the shared rubric grader controls (`model`,
    `max-iterations`), so the entry must advertise them in the argument hint
    and surface them via keyword search so goal-first users can discover
    grader tuning without knowing about `/rubric`.
    """


class TestCopyCommand:
    """Validate the `/copy` entry specifically."""

    def test_copy_classified_as_queue_bound(self) -> None:
        assert "/copy" in QUEUE_BOUND
