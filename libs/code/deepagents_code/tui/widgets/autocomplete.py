"""Autocomplete system for @ mentions and / commands.

This is a custom implementation that handles trigger-based completion
for slash commands (/) and file mentions (@).
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import os
import shutil

# S404: subprocess is required for git ls-files to get project file list
import subprocess  # noqa: S404
from collections import Counter
from difflib import SequenceMatcher
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

from deepagents_code.project_utils import find_project_root
from deepagents_code.unicode_security import is_safe_file_path, sanitize_control_chars

logger = logging.getLogger(__name__)


def _get_git_executable() -> str | None:
    """Get full path to git executable using shutil.which().

    Returns:
        Full path to git executable, or None if not found.
    """
    return shutil.which("git")


if TYPE_CHECKING:
    from textual import events

    from deepagents_code.command_registry import CommandEntry
    from deepagents_code.sessions import ThreadInfo


_THREAD_LABEL_LIMIT = 80
"""Maximum label length shown in thread completion."""

_THREAD_REFERENCE_PREFIX = "@@(thread:"
"""Prefix for durable thread-reference tokens."""

_THREAD_TRIGGER = "@@"
"""Trigger reserved for recent-thread completion."""


def _thread_label(thread: ThreadInfo) -> str:
    """Return a single-line name or initial-prompt label for a completion row."""
    title = thread.get("thread_name") or thread.get("initial_prompt") or ""
    label = " ".join(sanitize_control_chars(title).split())
    if not label:
        return thread["thread_id"][:8]
    if len(label) > _THREAD_LABEL_LIMIT:
        return f"{label[: _THREAD_LABEL_LIMIT - 3].rstrip()}..."
    return label


class CompletionResult(StrEnum):
    """Result of handling a key event in the completion system."""

    IGNORED = "ignored"  # Key not handled, let default behavior proceed
    HANDLED = "handled"  # Key handled, prevent default
    SUBMIT = "submit"  # Key triggers submission (e.g., Enter on slash command)


class CompletionView(Protocol):
    """Protocol for views that can display completion suggestions."""

    def render_completion_suggestions(
        self, suggestions: list[tuple[str, str]], selected_index: int
    ) -> None:
        """Render the completion suggestions popup.

        Args:
            suggestions: List of (label, description) tuples
            selected_index: Index of currently selected item
        """
        ...

    def clear_completion_suggestions(self) -> None:
        """Hide/clear the completion suggestions popup."""
        ...

    def replace_completion_range(self, start: int, end: int, replacement: str) -> None:
        """Replace text in the input from start to end with replacement.

        Args:
            start: Start index in the input text
            end: End index in the input text
            replacement: Text to insert
        """
        ...


class CompletionController(Protocol):
    """Protocol for completion controllers."""

    def can_handle(self, text: str, cursor_index: int) -> bool:
        """Check if this controller can handle the current input state."""
        ...

    def on_text_changed(self, text: str, cursor_index: int) -> None:
        """Called when input text changes."""
        ...

    def on_key(
        self, event: events.Key, text: str, cursor_index: int
    ) -> CompletionResult:
        """Handle a key event. Returns how the event was handled."""
        ...

    def reset(self) -> None:
        """Reset/clear the completion state."""
        ...

    def apply_selection(self, index: int, text: str, cursor_index: int) -> bool:
        """Apply a clicked completion row."""
        ...


# ============================================================================
# Slash Command Completion
# ============================================================================


MAX_SUGGESTIONS = 10
"""UI cap so the completion popup doesn't get unwieldy."""

_MIN_SLASH_FUZZY_SCORE = 25
"""Minimum score for slash-command fuzzy matches."""

_MIN_DESC_SEARCH_LEN = 2
"""Minimum query length to search command descriptions (avoids single-char noise)."""


class SlashCommandController:
    """Controller for / slash command completion."""

    def __init__(
        self,
        commands: list[CommandEntry],
        view: CompletionView,
    ) -> None:
        """Initialize the slash command controller.

        Args:
            commands: List of `CommandEntry` instances.
            view: View to render suggestions to.
        """
        self._commands = commands
        self._view = view
        self._suggestions: list[tuple[str, str]] = []
        # Machine names aligned by index with `_suggestions`. The popup shows
        # each suggestion's label, but completion inserts the machine name so a
        # plugin skill shown as `/skill:review` still inserts its full
        # `/skill:my-plugin:review`.
        self._suggestion_names: list[str] = []
        self._selected_index = 0

    def update_commands(self, commands: list[CommandEntry]) -> None:
        """Replace the commands list and reset suggestions.

        Used to merge dynamically discovered skill commands with
        the static command registry at runtime.

        Args:
            commands: New list of `CommandEntry` instances.
        """
        self._commands = commands
        self.reset()

    @staticmethod
    def can_handle(text: str, cursor_index: int) -> bool:  # noqa: ARG004  # Required by AutocompleteProvider interface
        """Handle input that starts with /.

        Returns:
            True if text starts with slash, indicating a command.
        """
        return text.startswith("/")

    def reset(self) -> None:
        """Clear suggestions."""
        if self._suggestions:
            self._suggestions.clear()
            self._suggestion_names.clear()
            self._selected_index = 0
            self._view.clear_completion_suggestions()

    def name_prefix_matches(self, text: str, cursor_index: int) -> list[CommandEntry]:
        """Return commands whose names start with the current slash query."""
        if cursor_index < 0 or cursor_index > len(text):
            return []
        if not self.can_handle(text, cursor_index):
            return []

        search = text[1:cursor_index].lower()
        if not search or " " in search:
            return []

        return [
            entry
            for entry in self._commands
            if entry.name.lstrip("/").lower().startswith(search)
        ]

    @staticmethod
    def _score_command(search: str, cmd: str, desc: str, keywords: str = "") -> float:
        """Score a command against a search string. Higher = better match.

        Args:
            search: Lowercase search string (without leading `/`).
            cmd: Command name (e.g. `'/help'`).
            desc: Command description text.
            keywords: Space-separated hidden keywords for matching.

        Returns:
            Score value where higher indicates better match quality.
        """
        if not search:
            return 0.0
        name = cmd.lstrip("/").lower()
        lower_desc = desc.lower()
        # Prefix match on command name — highest priority
        if name.startswith(search):
            return 200.0
        # Substring match on command name
        if search in name:
            return 150.0
        # Hidden keyword match — treated like a word-boundary description match
        if keywords and len(search) >= _MIN_DESC_SEARCH_LEN:
            for kw in keywords.lower().split():
                if kw.startswith(search) or search in kw:
                    return 120.0
        # Substring match on description (require ≥2 chars to avoid single-letter noise)
        if len(search) >= _MIN_DESC_SEARCH_LEN and search in lower_desc:
            idx = lower_desc.find(search)
            # Word-boundary bonus: match at start of description or after a space
            if idx == 0 or lower_desc[idx - 1] == " ":
                return 110.0
            return 90.0
        # Fuzzy match via SequenceMatcher on name + desc
        name_ratio = SequenceMatcher(None, search, name).ratio()
        desc_ratio = SequenceMatcher(None, search, lower_desc).ratio()
        best = max(name_ratio * 60, desc_ratio * 30)
        return best if best >= _MIN_SLASH_FUZZY_SCORE else 0.0

    def on_text_changed(self, text: str, cursor_index: int) -> None:
        """Update suggestions when text changes."""
        if cursor_index < 0 or cursor_index > len(text):
            self.reset()
            return

        if not self.can_handle(text, cursor_index):
            self.reset()
            return

        # Get the search string (text after /)
        search = text[1:cursor_index].lower()

        # Space means the user finished picking a command — dismiss popup
        if " " in search:
            self.reset()
            return

        if not search:
            # No search text — show all commands. Display the label, but keep
            # the machine name aligned for insertion.
            selected = list(self._commands)[:MAX_SUGGESTIONS]
        else:
            # Score and filter commands using fuzzy matching. Matching runs on
            # the machine name so the full namespaced name is always reachable.
            scored = [
                (score, entry)
                for entry in self._commands
                if (
                    score := max(
                        self._score_command(
                            search, name, entry.description, entry.hidden_keywords
                        )
                        for name in (entry.name, *entry.aliases)
                    )
                )
                > 0
            ]
            scored.sort(key=lambda x: -x[0])
            selected = [entry for _, entry in scored[:MAX_SUGGESTIONS]]

        if selected:
            self._suggestions = [
                (entry.label(), entry.description) for entry in selected
            ]
            self._suggestion_names = [entry.name for entry in selected]
            self._selected_index = 0
            self._view.render_completion_suggestions(
                self._suggestions, self._selected_index
            )
        else:
            self.reset()

    def on_key(
        self, event: events.Key, _text: str, cursor_index: int
    ) -> CompletionResult:
        """Handle key events for navigation and selection.

        Returns:
            CompletionResult indicating how the key was handled.
        """
        if not self._suggestions:
            return CompletionResult.IGNORED

        match event.key:
            case "tab" | "space":
                if self._apply_selected_completion(cursor_index):
                    return CompletionResult.HANDLED
                return CompletionResult.IGNORED
            case "enter":
                if self._apply_selected_completion(cursor_index):
                    return CompletionResult.SUBMIT
                return CompletionResult.HANDLED
            case "down":
                self._move_selection(1)
                return CompletionResult.HANDLED
            case "up":
                self._move_selection(-1)
                return CompletionResult.HANDLED
            case "escape":
                self.reset()
                return CompletionResult.HANDLED
            case _:
                return CompletionResult.IGNORED

    def _move_selection(self, delta: int) -> None:
        """Move selection up or down."""
        if not self._suggestions:
            return
        count = len(self._suggestions)
        self._selected_index = (self._selected_index + delta) % count
        self._view.render_completion_suggestions(
            self._suggestions, self._selected_index
        )

    def _apply_selected_completion(self, cursor_index: int) -> bool:
        """Apply the currently selected completion.

        Returns:
            True if completion was applied, False if no suggestions.
        """
        if not self._suggestions:
            return False

        # Insert the machine name (aligned by index), not the displayed label.
        command = self._suggestion_names[self._selected_index]
        # Replace from start to cursor with the command
        self._view.replace_completion_range(0, cursor_index, command)
        self.reset()
        return True

    def apply_selection(self, index: int, _text: str, cursor_index: int) -> bool:
        """Apply a clicked slash-command completion row.

        Returns:
            Whether the selected row was applied.
        """
        if index < 0 or index >= len(self._suggestions):
            return False
        self._selected_index = index
        return self._apply_selected_completion(cursor_index)

    def apply_name_prefix_completion(
        self, match: CommandEntry, cursor_index: int
    ) -> None:
        """Apply a command-name prefix match.

        Args:
            match: Command entry to apply.
            cursor_index: Cursor index in completion-space coordinates.
        """
        self._view.replace_completion_range(0, cursor_index, match.name)
        self.reset()


# ============================================================================
# Thread Completion
# ============================================================================


class ThreadCompletionController:
    """Controller for `@@` thread completion from local session metadata."""

    def __init__(self, view: CompletionView) -> None:
        """Initialize with an empty thread cache."""
        self._view = view
        self._threads: list[ThreadInfo] = []
        self._matches: list[ThreadInfo] = []
        self._suggestions: list[tuple[str, str]] = []
        self._selected_index = 0
        self._query_active = False

    def update_threads(self, threads: list[ThreadInfo]) -> None:
        """Replace cached threads."""
        self._threads = list(threads)

    def refresh(self, text: str, cursor_index: int) -> None:
        """Refresh an active query while preserving the selected thread.

        Args:
            text: Current composer text in completion space.
            cursor_index: Current cursor offset in completion space.
        """
        if not self._query_active:
            return
        selected_id = (
            self._matches[self._selected_index]["thread_id"] if self._matches else None
        )
        self.on_text_changed(text, cursor_index)
        for index, thread in enumerate(self._matches):
            if thread["thread_id"] == selected_id:
                self._selected_index = index
                self._view.render_completion_suggestions(self._suggestions, index)
                break

    @staticmethod
    def _mention_start(text: str, cursor_index: int) -> int | None:
        """Return the active `@@` index when the cursor is in a mention."""
        if cursor_index < len(_THREAD_TRIGGER) or cursor_index > len(text):
            return None
        start = text[:cursor_index].rfind(_THREAD_TRIGGER)
        if start < 0 or (
            start > 0 and not (text[start - 1].isspace() or text[start - 1] in "([{")
        ):
            return None
        fragment = text[start:cursor_index]
        if fragment.startswith(_THREAD_REFERENCE_PREFIX) or "\n" in fragment:
            return None
        return start

    @classmethod
    def can_handle(cls, text: str, cursor_index: int) -> bool:
        """Return whether the cursor is inside an `@@` thread query."""
        return cls._mention_start(text, cursor_index) is not None

    @staticmethod
    def _search_text(thread: ThreadInfo) -> str:
        """Build normalized searchable thread metadata.

        Returns:
            Lowercase thread metadata joined for matching.
        """
        values = (
            thread["thread_id"],
            thread.get("thread_name"),
            thread.get("initial_prompt"),
            thread.get("agent_name"),
            thread.get("git_branch"),
            thread.get("cwd"),
        )
        return " ".join(value for value in values if value).lower()

    def active_query(self, text: str, cursor_index: int) -> str | None:
        """Return the active thread query for full-picker escalation."""
        start = self._mention_start(text, cursor_index)
        if start is None:
            return None
        return text[start + len(_THREAD_TRIGGER) : cursor_index]

    def replace_active_query(
        self, text: str, cursor_index: int, thread_id: str
    ) -> bool:
        """Replace the active query with an ID-only thread token.

        Returns:
            Whether an active query was replaced.
        """
        start = self._mention_start(text, cursor_index)
        if start is None:
            return False
        self._view.replace_completion_range(
            start, cursor_index, f"{_THREAD_REFERENCE_PREFIX}{thread_id})"
        )
        self.reset()
        return True

    def reset(self) -> None:
        """Clear suggestions."""
        self._query_active = False
        if self._suggestions:
            self._matches.clear()
            self._suggestions.clear()
            self._selected_index = 0
            self._view.clear_completion_suggestions()

    def on_text_changed(self, text: str, cursor_index: int) -> None:
        """Search cached threads and render suggestions."""
        from deepagents_code.sessions import format_relative_timestamp

        self.reset()
        start = self._mention_start(text, cursor_index)
        if start is None:
            return
        # An empty cache still has an active query to refresh after loading.
        self._query_active = True
        query = text[start + len(_THREAD_TRIGGER) : cursor_index].lower()
        query_terms = query.split()
        indexed_threads = [
            (thread, self._search_text(thread)) for thread in self._threads
        ]
        matches = [
            thread
            for thread, search_text in indexed_threads
            if all(term in search_text for term in query_terms)
        ][:MAX_SUGGESTIONS]
        if not matches:
            return
        self._matches = matches
        self._suggestions = [
            (
                _thread_label(thread),
                " · ".join(
                    filter(
                        None,
                        (
                            thread.get("agent_name")
                            if thread.get("agent_name") != "agent"
                            else None,
                            format_relative_timestamp(thread.get("updated_at")),
                            thread["thread_id"][:8],
                        ),
                    )
                ),
            )
            for thread in matches
        ]
        self._selected_index = 0
        self._view.render_completion_suggestions(self._suggestions, 0)

    def on_key(
        self, event: events.Key, text: str, cursor_index: int
    ) -> CompletionResult:
        """Handle thread completion navigation and selection.

        Returns:
            Whether the key was handled by thread completion.
        """
        if not self._suggestions:
            return CompletionResult.IGNORED
        match event.key:
            case "tab" | "enter":
                return (
                    CompletionResult.HANDLED
                    if self.apply_selection(self._selected_index, text, cursor_index)
                    else CompletionResult.IGNORED
                )
            case "down":
                self._move_selection(1)
                return CompletionResult.HANDLED
            case "up":
                self._move_selection(-1)
                return CompletionResult.HANDLED
            case "escape":
                self.reset()
                return CompletionResult.HANDLED
            case _:
                return CompletionResult.IGNORED

    def _move_selection(self, delta: int) -> None:
        """Move the selected thread row."""
        self._selected_index = (self._selected_index + delta) % len(self._suggestions)
        self._view.render_completion_suggestions(
            self._suggestions, self._selected_index
        )

    def apply_selection(self, index: int, text: str, cursor_index: int) -> bool:
        """Apply a clicked thread completion row.

        Returns:
            Whether the selected row was applied.
        """
        if index < 0 or index >= len(self._suggestions):
            return False
        return self.replace_active_query(
            text, cursor_index, self._matches[index]["thread_id"]
        )


# ============================================================================
# Fuzzy File Completion (scoped to current working directory)
# ============================================================================

# Constants for fuzzy file completion
_MAX_FALLBACK_FILES = 1000
"""Hard cap on files returned by the non-git glob fallback."""

_MIN_FUZZY_SCORE = 15
"""Minimum score to include in file-completion results."""

_FUZZY_FILENAME_WEIGHT = 30
"""Multiplier applied to a filename `SequenceMatcher` ratio to get its score.

A fuzzy match needs a ratio of at least `_MIN_FUZZY_SCORE / 30 = 0.5`.
"""

_NOT_A_REPO_MARKER = "not a git repository"
"""Marker in `git ls-files` stderr for a non-repository directory.

Running outside a work tree exits 128 and prints a "fatal: not a git
repository" message. That case intentionally falls back to a glob walk, so it
is left unlogged to avoid noise.
"""

_GIT_STDERR_LOG_LIMIT = 500
"""Max characters of git stderr to include in a diagnostic log line."""


def _run_git_ls_files(
    git_path: str, root: Path, extra_args: list[str]
) -> tuple[bool, list[str]]:
    """Run `git ls-files` with the given arguments and return file paths.

    Args:
        git_path: Full path to the git executable.
        root: Directory to run the command in.
        extra_args: Flags appended after `ls-files`, e.g.
            `["--others", "--exclude-standard"]`.

    Returns:
        Tuple of success status and relative file paths. Success is `False`
            when git could not be run or exited non-zero, signalling the caller
            to fall back to a glob walk.
    """
    try:
        # S603: git_path validated via shutil.which(); ls-files args are
        # caller-supplied literals.
        result = subprocess.run(  # noqa: S603
            # `-z` NUL-terminates entries and disables quoting; otherwise the
            # default `core.quotePath` turns non-ASCII names into octal escapes.
            [git_path, "ls-files", "-z", *extra_args],
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="surrogateescape",
            timeout=5,
            check=False,
            # Git localizes stderr; use C so the non-repo marker stays stable.
            env={**os.environ, "LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired, FileNotFoundError, OSError:
        logger.debug("git ls-files %s failed to run", extra_args, exc_info=True)
        return False, []
    if result.returncode != 0:
        stderr = sanitize_control_chars(result.stderr, max_length=_GIT_STDERR_LOG_LIMIT)
        # Running outside a work tree exits 128 with a "not a git repository"
        # fatal message. That is the expected trigger for the glob fallback, so
        # keep it quiet. Everything else is a genuine failure worth logging with
        # enough context (root/cwd, args, exit code, stripped stderr) to debug.
        if _NOT_A_REPO_MARKER not in stderr.lower():
            logger.debug(
                "git ls-files failed: root=%s args=%s exit=%d stderr=%s",
                root,
                extra_args,
                result.returncode,
                stderr,
            )
        return False, []
    return True, [f for f in result.stdout.split("\0") if f]


def _get_project_files(root: Path) -> list[str]:
    """Get project files using git ls-files or fallback to glob.

    Includes both tracked files and untracked files that are not ignored
    (via `--others --exclude-standard`), so freshly created files surface
    in `@` completion without needing to be committed first.

    Returns:
        List of relative file paths from project root.
    """
    git_path = _get_git_executable()
    if git_path:
        tracked_ok, tracked = _run_git_ls_files(git_path, root, [])
        if tracked_ok:
            # The untracked scan is optional; if it fails or times out, keep the
            # already-successful tracked list rather than dropping to the glob
            # fallback (which only walks a few levels deep).
            _, untracked = _run_git_ls_files(
                git_path, root, ["--others", "--exclude-standard"]
            )
            seen: set[str] = set()
            files: list[str] = []
            for f in (*tracked, *untracked):
                if f not in seen:
                    seen.add(f)
                    files.append(f)
            return files

    # Fallback: simple glob (limited depth to avoid slowness)
    files = []
    try:
        for pattern in ["*", "*/*", "*/*/*", "*/*/*/*"]:
            for p in root.glob(pattern):
                if p.is_file() and not any(part.startswith(".") for part in p.parts):
                    files.append(p.relative_to(root).as_posix())
                if len(files) >= _MAX_FALLBACK_FILES:
                    break
            if len(files) >= _MAX_FALLBACK_FILES:
                break
    except OSError:
        logger.debug("glob fallback failed for %s", root, exc_info=True)
    return files


class _FileEntry(NamedTuple):
    """A file path with the query-independent values `_score_entry` needs.

    Built once per file-cache load so each keystroke does not re-lowercase and
    re-split every path.
    """

    path: str
    """Path as offered to the user."""

    lower: str
    """Lowercased path with `\\` normalized to `/`."""

    filename: str
    """Lowercased final path component."""

    filename_start: int
    """Index in `lower` where the filename begins."""

    is_dotpath: bool
    """Whether any path component is hidden."""


def _index_file(path: str) -> _FileEntry:
    """Precompute the scoring fields for one path.

    Returns:
        The entry for `path`.
    """
    # Normalize path separators for cross-platform support
    normalized = path.replace("\\", "/")
    lower = normalized.lower()
    return _FileEntry(
        path=path,
        lower=lower,
        filename=normalized.rsplit("/", 1)[-1].lower(),
        filename_start=lower.rfind("/") + 1,
        is_dotpath=_is_dotpath(path),
    )


def _index_files(paths: list[str]) -> list[_FileEntry]:
    """Precompute the scoring fields for each path.

    Returns:
        One entry per path, in input order.
    """
    return [_index_file(path) for path in paths]


def _substring_score(query_lower: str, entry: _FileEntry) -> float | None:
    """Score a case-insensitive substring match of the query.

    A filename match ranks above a match elsewhere in the path. Every score is
    above `_FUZZY_FILENAME_WEIGHT`, the upper limit of a fuzzy score:
    `_search_entries` relies on that to skip the fuzzy pass.

    Returns:
        The score, or `None` when `query_lower` is not in the path.
    """
    path = entry.path
    idx = entry.filename.find(query_lower)
    if idx >= 0:
        # Bonus for being at start of filename, then for a word boundary
        if idx == 0:
            return 150 + (1 / len(path))
        if entry.filename[idx - 1] in "_-.":
            return 120 + (1 / len(path))
        return 100 + (1 / len(path))

    idx = entry.lower.find(query_lower)
    if idx < 0:
        return None
    if idx == entry.filename_start:
        return 80 + (1 / len(path))
    if idx == 0 or path[idx - 1] in "/_-.":
        return 60 + (1 / len(path))
    return 40 + (1 / len(path))


def _substring_pass(
    query_lower: str, entries: list[_FileEntry]
) -> tuple[list[tuple[float, str]], list[_FileEntry]]:
    """Score the entries whose path contains the query.

    Returns:
        The `(score, path)` pairs of the matches and the entries without a
            match, both in input order.
    """
    scored: list[tuple[float, str]] = []
    unmatched: list[_FileEntry] = []
    for entry in entries:
        score = _substring_score(query_lower, entry)
        if score is None:
            unmatched.append(entry)
        else:
            scored.append((score, entry.path))
    return scored, unmatched


def _fuzzy_filename_score(
    query_lower: str,
    char_counts: tuple[tuple[str, int], ...],
    filename: str,
    floor: float = 0.0,
) -> float:
    """Score a fuzzy match of the query against a filename.

    A fuzzy match on the full path is not tried: at weight 15 it reaches
    `_MIN_FUZZY_SCORE` only at ratio 1.0, which means an exact match, and the
    substring check already caught that.

    `ratio()` is slow, and so is building a `SequenceMatcher` for every file.
    Two cheap upper bounds reject most files first: `2 * min(len) / total` (the
    `real_quick_ratio()` formula), then the number of shared characters (the
    `quick_ratio()` formula, computed here with `str.count`). The score is
    never above a bound, so a rejected file cannot qualify.

    Args:
        query_lower: Lowercased query.
        char_counts: Each distinct character of `query_lower` with its count.
        filename: Lowercased filename.
        floor: The caller needs the score only when it is above this value.

    Returns:
        The score, or `0.0` when it is below `_MIN_FUZZY_SCORE` or not above
            `floor`.
    """
    total = len(query_lower) + len(filename)
    bound = 2.0 * min(len(query_lower), len(filename)) / total
    if bound * _FUZZY_FILENAME_WEIGHT < _MIN_FUZZY_SCORE:
        return 0.0
    shared = 0
    for char, count in char_counts:
        shared += min(count, filename.count(char))
    bound = 2.0 * shared / total * _FUZZY_FILENAME_WEIGHT
    if bound < _MIN_FUZZY_SCORE or bound <= floor:
        return 0.0
    matcher = SequenceMatcher(None, query_lower, filename)
    score = matcher.ratio() * _FUZZY_FILENAME_WEIGHT
    return score if score >= _MIN_FUZZY_SCORE and score > floor else 0.0


def _fuzzy_pass(
    query_lower: str, entries: list[_FileEntry], needed: int
) -> list[tuple[float, str]]:
    """Score the fuzzy matches that can be among the `needed` best.

    Once `needed` matches are found, a later file changes the result only when
    it scores above the weakest of them. A tie is not enough: the caller's sort
    is stable, so the earlier file stays ahead. That weakest score is the floor
    that lets `_fuzzy_filename_score` reject most files before `ratio()`.

    Args:
        query_lower: Lowercased query.
        entries: Entries without a substring match.
        needed: Number of result slots to fill. Must be positive.

    Returns:
        `(score, path)` pairs in input order. They include the `needed` best
            matches. They can also include weaker matches from before the
            floor rose; the caller's sort and limit remove those.
    """
    char_counts = tuple(Counter(query_lower).items())
    matches: list[tuple[float, str]] = []
    best: list[float] = []  # Min-heap of the `needed` best scores so far.
    for entry in entries:
        floor = best[0] if len(best) == needed else 0.0
        score = _fuzzy_filename_score(query_lower, char_counts, entry.filename, floor)
        if score < _MIN_FUZZY_SCORE:
            continue
        if len(best) == needed:
            heapq.heapreplace(best, score)
        else:
            heapq.heappush(best, score)
        matches.append((score, entry.path))
    return matches


def _score_entry(query_lower: str, entry: _FileEntry) -> float:
    """Score a file entry against a lowercased query. Higher = better match.

    Returns:
        The score, or `0.0` when it is below `_MIN_FUZZY_SCORE`.
    """
    score = _substring_score(query_lower, entry)
    if score is not None:
        return score
    char_counts = tuple(Counter(query_lower).items())
    return _fuzzy_filename_score(query_lower, char_counts, entry.filename)


def _fuzzy_score(query: str, candidate: str) -> float:
    """Score a candidate against query. Higher = better match.

    Returns:
        Score value where higher indicates better match quality, or `0.0`
            when it is below `_MIN_FUZZY_SCORE`.
    """
    return _score_entry(query.lower(), _index_file(candidate))


def _is_dotpath(path: str) -> bool:
    """Check if path contains dotfiles/dotdirs (e.g., .github/...).

    Returns:
        True if path contains hidden directories or files.
    """
    return any(part.startswith(".") for part in path.split("/"))


def _path_depth(path: str) -> int:
    """Get depth of path (number of / separators).

    Returns:
        Number of path separators in the path.
    """
    return path.count("/")


def _fuzzy_search(
    query: str,
    candidates: list[str],
    limit: int = 10,
    *,
    include_dotfiles: bool = False,
) -> list[str]:
    """Return top matches sorted by score.

    Args:
        query: Search query
        candidates: List of file paths to search
        limit: Max results to return
        include_dotfiles: Whether to include dotfiles (default False)

    Returns:
        List of matching file paths sorted by relevance score.
    """
    return _search_entries(
        query, _index_files(candidates), limit, include_dotfiles=include_dotfiles
    )


def _search_entries(
    query: str,
    entries: list[_FileEntry],
    limit: int,
    *,
    include_dotfiles: bool,
) -> list[str]:
    """Return the paths of the top-scoring entries.

    Args:
        query: Search query.
        entries: Precomputed entries from `_index_files`.
        limit: Max results to return.
        include_dotfiles: Whether to include hidden paths.

    Returns:
        Matching file paths sorted by relevance score.
    """
    # Filter dotfiles unless explicitly searching for them
    if not include_dotfiles:
        entries = [entry for entry in entries if not entry.is_dotpath]

    if not query:
        # Empty query: show root-level files first, sorted by depth then name
        paths = sorted(
            (entry.path for entry in entries),
            key=lambda p: (_path_depth(p), p.lower()),
        )
        return paths[:limit]

    query_lower = query.lower()
    scored, unmatched = _substring_pass(query_lower, entries)
    # A fuzzy score is at most `_FUZZY_FILENAME_WEIGHT`, which is below every
    # substring score. Fuzzy matches can therefore reach the result only when
    # substring matches do not fill it, so the slow pass is skipped otherwise.
    if len(scored) < limit:
        scored.extend(_fuzzy_pass(query_lower, unmatched, limit - len(scored)))
    scored.sort(key=lambda x: -x[0])
    return [path for _, path in scored[:limit]]


def _scope_files_to_cwd(files: list[str], project_root: Path, cwd: Path) -> list[str]:
    """Scope a project-root-relative file list to paths under `cwd`.

    Args:
        files: File paths relative to `project_root` (as produced by
            `_get_project_files`).
        project_root: Directory the `files` paths are relative to.
        cwd: Directory to scope suggestions to.

    Returns:
        Safe paths rewritten relative to `cwd`, filtered to that subtree (possibly
        empty), when `cwd` is nested under `project_root`. Safe paths remain
        unchanged when `cwd` equals `project_root`. An empty list when `cwd` is
        not under `project_root`: the paths are project-root-relative and would
        resolve to the wrong base from `cwd`, so fail closed rather than offer
        misleading suggestions.
    """
    files = [path for path in files if is_safe_file_path(path)]
    if cwd == project_root:
        return files
    try:
        relative_cwd = cwd.relative_to(project_root).as_posix()
    except ValueError:
        return []
    prefix = f"{relative_cwd}/"
    return [path[len(prefix) :] for path in files if path.startswith(prefix)]


def _load_file_index(
    project_root: Path,
    cwd: Path,
    index_source: list[str] | None,
    index: list[_FileEntry],
) -> tuple[list[str], list[_FileEntry]]:
    """List, scope, and index project files. Blocking; run in a worker thread.

    Args:
        project_root: Directory to list files from.
        cwd: Directory to scope the file paths to.
        index_source: File paths that `index` was built from, or `None` when
            there is no index yet.
        index: Scoring entries for `index_source`.

    Returns:
        The file paths relative to `cwd`, and their scoring entries. These are
            `index_source` and `index` themselves when the file paths did not
            change, so a refresh that finds the same files builds no entries.
    """
    files = _scope_files_to_cwd(_get_project_files(project_root), project_root, cwd)
    if index_source is not None and files == index_source:
        # An entry depends only on its path, so equal paths give equal entries.
        return index_source, index
    return files, _index_files(files)


class FuzzyFileController:
    """Controller for @ file completion with fuzzy matching from current cwd."""

    def __init__(
        self,
        view: CompletionView,
        cwd: Path | None = None,
    ) -> None:
        """Initialize the fuzzy file controller.

        Args:
            view: View to render suggestions to
            cwd: Current working directory for file completion scope
        """
        self._view = view
        self._cwd = (cwd or Path.cwd()).resolve()
        self._project_root = find_project_root(self._cwd) or self._cwd
        self._suggestions: list[tuple[str, str]] = []
        self._selected_index = 0
        self._file_cache: list[str] | None = None
        # Scoring entries for `_file_index_source`. Rebuilt when `_file_cache`
        # is replaced by a different list.
        self._file_index: list[_FileEntry] = []
        self._file_index_source: list[str] | None = None
        # When True, `_project_root` is a provisional value (set synchronously by
        # `set_cwd`) and the real project root is resolved off the event loop in
        # `warm_cache`. See `set_cwd` for why discovery is deferred.
        self._project_root_pending = False
        self._cache_generation = 0

    def _get_files(self) -> list[str]:
        """Get cached file list or refresh.

        Returns:
            List of project file paths.
        """
        if self._file_cache is None:
            files = _get_project_files(self._project_root)
            self._file_cache = _scope_files_to_cwd(files, self._project_root, self._cwd)
        return self._file_cache

    @property
    def indexed_file_count(self) -> int | None:
        """Number of files that one search scores.

        `None` while the file cache is cold. The next search then lists the
        project files first, which can take much longer than scoring them.
        """
        files = self._file_cache
        return None if files is None else len(files)

    def refresh_cache(self) -> None:
        """Force refresh of file cache."""
        self._cache_generation += 1
        self._file_cache = None

    def set_cwd(self, cwd: Path) -> None:
        """Switch completion roots to a new cwd.

        Roots completion at `cwd` immediately and invalidates the file cache.
        Project-root discovery (`find_project_root`) walks the filesystem, so it
        is deferred to `warm_cache` (which runs in a worker thread) rather than
        run here on the event loop. Until then `cwd` is used as a provisional
        root, which is a safe narrower scope.
        """
        self._cache_generation += 1
        self._cwd = cwd.resolve()
        self._project_root = self._cwd
        self._project_root_pending = True
        self._file_cache = None
        self.reset()

    async def warm_cache(self, *, force: bool = False) -> None:
        """Pre-populate the file cache off the event loop.

        Also resolves a project root deferred by `set_cwd`, so the blocking
        filesystem walk runs in a worker thread instead of on the event loop.

        A walk that finds the same file paths as the indexed list keeps that
        list and its scoring entries. The periodic refresh therefore builds no
        new index while no file is added, removed, or renamed.

        Warmers are scheduled non-exclusively, so quick cwd/cache invalidations
        can run concurrently. The generation is snapshotted once before the first
        await and re-checked after each await, so a warmer whose generation has
        been superseded drops its results instead of overwriting controller state
        belonging to a newer generation. (Snapshotting again before the second
        await would defeat the guard: it would match the post-supersession
        generation and let a stale-root file walk win.)

        Args:
            force: Re-walk and swap in a fresh file list even when the cache is
                already populated. Used by the periodic background refresh so
                files created or deleted mid-session surface in `@` completion.
                The existing cache stays visible until the new walk completes.
        """
        cwd = self._cwd
        generation = self._cache_generation
        if self._project_root_pending:
            root = await asyncio.to_thread(find_project_root, cwd)
            if generation != self._cache_generation:
                # A newer cwd/cache invalidation superseded this warmer.
                return
            resolved = root or cwd
            if resolved != self._project_root:
                # The real root differs from the provisional `cwd`; drop any
                # cache built against the narrower scope.
                self._file_cache = None
            self._project_root = resolved
            self._project_root_pending = False
        if not force and self._file_cache is not None:
            return
        project_root = self._project_root
        # Best-effort: on failure the existing cache (if any) stays in place. A
        # cold cache (`_file_cache is None`) is later filled synchronously by
        # `_get_files()`; a force refresh that fails simply leaves the prior
        # list visible. Log at debug so a recurring background refresh failure
        # (the 30s timer) is diagnosable rather than silently stale.
        try:
            files, index = await asyncio.to_thread(
                _load_file_index,
                project_root,
                cwd,
                self._file_index_source,
                self._file_index,
            )
            if generation == self._cache_generation:
                self._file_cache = files
                self._file_index = index
                self._file_index_source = files
        except Exception:  # best-effort refresh; prior cache is the fallback
            logger.debug("File-cache warm failed for %s", project_root, exc_info=True)

    @staticmethod
    def can_handle(text: str, cursor_index: int) -> bool:
        """Handle input that contains @ not followed by space.

        Returns:
            True if cursor is after @ and within a file mention context.
        """
        if cursor_index <= 0 or cursor_index > len(text):
            return False

        before_cursor = text[:cursor_index]
        if "@" not in before_cursor:
            return False

        at_index = before_cursor.rfind("@")
        if cursor_index <= at_index:
            return False

        # `@@` is reserved for thread completion. `rfind` points at the second
        # trigger character, so also inspect the character immediately before it.
        if at_index > 0 and before_cursor[at_index - 1 : at_index + 1] == "@@":
            return False

        # Fragment from @ to cursor must not contain spaces
        fragment = before_cursor[at_index:cursor_index]
        return bool(fragment) and " " not in fragment

    def reset(self) -> None:
        """Clear suggestions."""
        if self._suggestions:
            self._suggestions.clear()
            self._selected_index = 0
            self._view.clear_completion_suggestions()

    def on_text_changed(self, text: str, cursor_index: int) -> None:
        """Update suggestions when text changes."""
        if not self.can_handle(text, cursor_index):
            self.reset()
            return

        before_cursor = text[:cursor_index]
        at_index = before_cursor.rfind("@")
        search = before_cursor[at_index + 1 :]

        suggestions = self._get_fuzzy_suggestions(search)

        if suggestions:
            self._suggestions = suggestions
            self._selected_index = 0
            self._view.render_completion_suggestions(
                self._suggestions, self._selected_index
            )
        else:
            self.reset()

    def _get_file_index(self) -> list[_FileEntry]:
        """Get scoring entries for the cached file list.

        Returns:
            One entry per cached file path.
        """
        files = self._get_files()
        if self._file_index_source is not files:
            self._file_index = _index_files(files)
            self._file_index_source = files
        return self._file_index

    def _get_fuzzy_suggestions(self, search: str) -> list[tuple[str, str]]:
        """Get fuzzy file suggestions.

        Returns:
            List of (label, type_hint) tuples for matching files.
        """
        # Include dotfiles only if query starts with "."
        include_dots = search.startswith(".")
        matches = _search_entries(
            search,
            self._get_file_index(),
            MAX_SUGGESTIONS,
            include_dotfiles=include_dots,
        )

        suggestions: list[tuple[str, str]] = []
        for path in matches:
            # Get file extension for type hint
            ext = Path(path).suffix.lower()
            type_hint = ext[1:] if ext else "file"
            suggestions.append((f"@{path}", type_hint))

        return suggestions

    def on_key(
        self, event: events.Key, text: str, cursor_index: int
    ) -> CompletionResult:
        """Handle key events for navigation and selection.

        Returns:
            CompletionResult indicating how the key was handled.
        """
        if not self._suggestions:
            return CompletionResult.IGNORED

        match event.key:
            case "tab" | "enter":
                if self._apply_selected_completion(text, cursor_index):
                    return CompletionResult.HANDLED
                return CompletionResult.IGNORED
            case "down":
                self._move_selection(1)
                return CompletionResult.HANDLED
            case "up":
                self._move_selection(-1)
                return CompletionResult.HANDLED
            case "escape":
                self.reset()
                return CompletionResult.HANDLED
            case _:
                return CompletionResult.IGNORED

    def _move_selection(self, delta: int) -> None:
        """Move selection up or down."""
        if not self._suggestions:
            return
        count = len(self._suggestions)
        self._selected_index = (self._selected_index + delta) % count
        self._view.render_completion_suggestions(
            self._suggestions, self._selected_index
        )

    def apply_selection(self, index: int, text: str, cursor_index: int) -> bool:
        """Apply a clicked file completion row.

        Returns:
            Whether the selected row was applied.
        """
        if index < 0 or index >= len(self._suggestions):
            return False
        self._selected_index = index
        return self._apply_selected_completion(text, cursor_index)

    def _apply_selected_completion(self, text: str, cursor_index: int) -> bool:
        """Apply the currently selected completion.

        Returns:
            True if completion was applied, False if no suggestions or invalid state.
        """
        if not self._suggestions:
            return False

        label, _ = self._suggestions[self._selected_index]
        before_cursor = text[:cursor_index]
        at_index = before_cursor.rfind("@")

        if at_index < 0:
            return False

        # Replace from @ to cursor with the completion
        self._view.replace_completion_range(at_index, cursor_index, label)
        self.reset()
        return True


# Keep old name as alias for backwards compatibility
PathCompletionController = FuzzyFileController


# ============================================================================
# Multi-Completion Manager
# ============================================================================


class MultiCompletionManager:
    """Manages multiple completion controllers, delegating to the active one."""

    def __init__(self, controllers: list[CompletionController]) -> None:
        """Initialize with a list of controllers.

        Args:
            controllers: List of completion controllers (checked in order)
        """
        self._controllers = controllers
        self._active: CompletionController | None = None

    def on_text_changed(self, text: str, cursor_index: int) -> None:
        """Handle text change, activating the appropriate controller."""
        # Find the first controller that can handle this input
        candidate = None
        for controller in self._controllers:
            if controller.can_handle(text, cursor_index):
                candidate = controller
                break

        # No controller can handle - reset if we had one active
        if candidate is None:
            if self._active is not None:
                self._active.reset()
                self._active = None
            return

        # Switch to new controller if different
        if candidate is not self._active:
            if self._active is not None:
                self._active.reset()
            self._active = candidate

        # Let the active controller process the change
        candidate.on_text_changed(text, cursor_index)

    def apply_selection(self, index: int, text: str, cursor_index: int) -> bool:
        """Apply a clicked completion through the active controller.

        Returns:
            Whether the active controller applied the row.
        """
        if self._active is None:
            return False
        return self._active.apply_selection(index, text, cursor_index)

    def on_key(
        self, event: events.Key, text: str, cursor_index: int
    ) -> CompletionResult:
        """Handle key event, delegating to active controller.

        Returns:
            CompletionResult from active controller, or IGNORED if none active.
        """
        if self._active is None:
            return CompletionResult.IGNORED
        return self._active.on_key(event, text, cursor_index)

    def is_active(self, controller: CompletionController) -> bool:
        """Return whether `controller` owns the current completion session."""
        return self._active is controller

    def reset(self) -> None:
        """Reset all controllers."""
        if self._active is not None:
            self._active.reset()
            self._active = None
