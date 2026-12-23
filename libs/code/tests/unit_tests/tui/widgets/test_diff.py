"""Unit tests for the unified-diff rendering widget."""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from fnmatch import fnmatchcase
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from pygments.lexers import find_lexer_class, get_all_lexers
from pygments.lexers.special import TextLexer
from pygments.plugin import LEXER_ENTRY_POINT
from rich.cells import get_character_cell_size
from textual.highlight import guess_language, highlight
from textual.style import Style
from textual.visual import RenderOptions
from textual.widgets import Static

from deepagents_code.config import reset_glyphs_cache
from deepagents_code.tui.widgets import diff as diff_module
from deepagents_code.tui.widgets.diff import _DiffRowStatic, compose_diff_lines

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from textual.app import ComposeResult
    from textual.content import Content, Span
    from textual.selection import Selection
    from textual.strip import Strip


@pytest.fixture(autouse=True)
def _clear_highlight_cache() -> Iterator[None]:
    """Keep the module-level highlight caches from leaking between tests.

    `_highlight_lines_cached` is an `lru_cache` on `(code, path)`, so one test's
    highlighted lines — or its cached lexer *failure* — would otherwise be served
    to the next test using the same snippet. `_language_from_name` caches per
    path, so a choice made while a test fakes a plugin lexer would outlive it.
    """
    diff_module._highlight_lines_cached.cache_clear()
    diff_module._language_from_name.cache_clear()
    yield
    diff_module._highlight_lines_cached.cache_clear()
    diff_module._language_from_name.cache_clear()


@pytest.fixture(autouse=True)
def _unicode_glyphs(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Render every diff row with the Unicode glyph set, regardless of ambient state.

    The diff renderer reads `get_glyphs()`, which is cached process-wide from the
    terminal charset detection. An unrelated test that forces ASCII mode (e.g. in
    `test_charset.py`) would otherwise leave `.` as the continuation glyph and
    break the `…` expectations below, with xdist scheduling deciding which run
    order exposes the leak.
    """
    monkeypatch.setenv("UI_CHARSET_MODE", "unicode")
    reset_glyphs_cache()
    yield
    reset_glyphs_cache()


def _rendered(diff: str, max_lines: int | None = 100) -> list[Static]:
    """Materialize the diff widgets produced for `diff`.

    Args:
        diff: Unified diff string.
        max_lines: Maximum number of diff lines to show.

    Returns:
        The list of `Static` widgets yielded by `compose_diff_lines`.
    """
    return [w for w in compose_diff_lines(diff, max_lines) if isinstance(w, Static)]


def _plain(widget: Static) -> str:
    """Return the plain text a diff widget renders, ignoring styles.

    The diff renderer builds every widget from a `Content` instance, so the
    `render()` result is narrowed back to `Content` to read its `.plain`.

    Args:
        widget: A `Static` widget produced by the diff renderer.

    Returns:
        The widget's rendered text without style markup.
    """
    return cast("Content", widget.render()).plain


def _emphasized(widget: Static, style: str) -> list[str]:
    """Return the substrings a diff row marks with word-level emphasis.

    Args:
        widget: A rendered diff row.
        style: The emphasis style to look for, e.g. `on $success 30%`.

    Returns:
        The emphasized substrings, in span order.
    """
    content = cast("Content", widget.render())
    return [content.plain[s.start : s.end] for s in content.spans if s.style == style]


def _keyword_spans(content: Content) -> list[object]:
    """Return the syntax-highlighting spans on a row.

    Every rendered row carries gutter and marker spans regardless, so "was this
    row highlighted" has to be asked of the lexer's own style — the accent
    Textual paints keywords with.

    Args:
        content: A rendered diff row.

    Returns:
        The keyword spans, empty when the row rendered as plain text.
    """
    return [s for s in content.spans if s.style == "$text-accent"]


def _contents(widgets: ComposeResult) -> list[Content]:
    """Render each composed widget to its `Content`.

    Args:
        widgets: Result of a `compose_diff_lines` call.

    Returns:
        One `Content` per `Static` produced.
    """
    return [cast("Content", w.render()) for w in widgets if isinstance(w, Static)]


def _texts(widgets: list[Static]) -> list[str]:
    """Extract the plain text of each widget, ignoring styles.

    Args:
        widgets: Widgets produced by the diff renderer.

    Returns:
        The plain-text rendering of each widget, in order.
    """
    return [_plain(w) for w in widgets]


def _visual_strips(
    widget: Static,
    width: int,
    selection: Selection | None = None,
    selection_style: Style | None = None,
) -> list[Strip]:
    """Render a diff widget at `width` and return its visual strips."""
    content = cast("Content", widget.render())
    options = RenderOptions(lambda _: Style.null(), {}, selection, selection_style)
    return content.render_strips(width, None, Style.null(), options)


def _offset_at(widget: Static, width: int, x: int, y: int) -> int | None:
    """Resolve a visual cell to a logical offset the way Textual does.

    Mirrors `Compositor.get_widget_and_offset_at`, which reads a segment's
    `offset` metadata and then adds the character index *within* that segment.
    Asserting on the metadata alone cannot tell a correct offset from one that
    happens to share a segment base, so tests go through this instead.
    """
    strip = _visual_strips(widget, width)[y]
    start = end = 0
    for segment in strip:
        end += segment.cell_length
        offset = (segment.style.meta if segment.style else {}).get("offset")
        if offset is None or offset[1] is None:
            start = end
            continue
        if start <= x < end:
            cut = x - start
            size = index = 0
            for character in segment.text:
                if size >= cut:
                    break
                size += get_character_cell_size(character)
                index += 1
            return offset[0] + index
        start = end
    return None


# A diff exercising file headers, a hunk header, and context/add/remove lines.
_SAMPLE_DIFF = (
    "--- a/f.py\n"
    "+++ b/f.py\n"
    "@@ -10,3 +12,4 @@ def f():\n"
    " ctx\n"
    "-removed\n"
    "+added1\n"
    "+added2"
)


class TestComposeDiffLines:
    """Rendering behavior of `compose_diff_lines`."""

    def test_file_and_hunk_headers_are_not_rendered_as_rows(self) -> None:
        """File headers and hunk headers don't appear as diff-line widgets."""
        texts = _texts(_rendered(_SAMPLE_DIFF))
        # No rendered row should contain the raw header markers.
        assert not any("a/f.py" in t or "b/f.py" in t for t in texts)
        assert not any(t.startswith("@@") for t in texts)

    def test_content_columns_align_across_line_types(self) -> None:
        """Context/added/removed rows start their content at the same column."""
        texts = _texts(_rendered(_SAMPLE_DIFF))
        ctx = next(t for t in texts if "ctx" in t)
        removed = next(t for t in texts if "removed" in t)
        added1 = next(t for t in texts if "added1" in t)
        # The gutter glyph, right-aligned line number, and separator must be
        # the same width on every row so the diff body lines up vertically.
        assert ctx.index("ctx") == removed.index("removed") == added1.index("added1")

    def test_equal_multi_line_runs_pair_row_by_row_in_order(self) -> None:
        """Row *i* of the removed run pairs with row *i* of the added run.

        A regression that paired only the first row, or paired from the end,
        still emphasizes *something* — so a single-row case cannot catch it.
        """
        diff = (
            "@@ -1,2 +1,2 @@\n"
            "-alpha = old_one\n"
            "-beta = old_two\n"
            "+alpha = new_one\n"
            "+beta = new_two"
        )
        rendered = _rendered(diff)
        pairs = {
            "old_one": "on $error 30%",
            "old_two": "on $error 30%",
            "new_one": "on $success 30%",
            "new_two": "on $success 30%",
        }
        for token, style in pairs.items():
            row = next(w for w in rendered if token in _plain(w))
            assert _emphasized(row, style) == [token], (
                f"{token} paired with the wrong row"
            )

    def test_multi_word_replacement_merges_whitespace_gaps(self) -> None:
        """Adjacent changed words highlight as one span instead of per-word islands."""
        diff = (
            "@@ -1 +1 @@\n"
            "-# A trailing slash means directory-only, and only regular files are\n"
            "+# A trailing slash means directory-only, even after '**'. This tool"
        )
        rendered = _rendered(diff)
        removed = next(w for w in rendered if "regular files" in _plain(w))
        added = next(w for w in rendered if "even after" in _plain(w))
        assert _emphasized(removed, "on $error 30%") == ["and only regular files are"]
        assert _emphasized(added, "on $success 30%") == ["even after '**'. This tool"]

    def test_unchanged_token_between_edits_is_not_merged(self) -> None:
        """Unchanged code between edits stays clear; only whitespace bridges."""
        diff = "@@ -1 +1 @@\n-return old_a + old_b\n+return new_a + new_b"
        rendered = _rendered(diff)
        removed = next(w for w in rendered if "old_a" in _plain(w))
        added = next(w for w in rendered if "new_a" in _plain(w))
        assert _emphasized(removed, "on $error 30%") == ["old_a", "old_b"]
        assert _emphasized(added, "on $success 30%") == ["new_a", "new_b"]

    def test_whitespace_only_alignment_drops_emphasis(self) -> None:
        """Lines whose only matched token is whitespace do not tint whole lines."""
        diff = "@@ -1 +1 @@\n-x  a\n+a  y"
        rendered = _rendered(diff)
        removed = next(w for w in rendered if "x  a" in _plain(w))
        added = next(w for w in rendered if "a  y" in _plain(w))
        assert _emphasized(removed, "on $error 30%") == []
        assert _emphasized(added, "on $success 30%") == []

    def test_an_expected_lexer_failure_degrades_and_is_not_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The `(ValueError, LookupError)` branch, and its negative caching.

        The test above raises `RuntimeError`, which the *outer* wrapper handles
        and deliberately leaves uncached. This is the inner branch, whose
        failures are cached on purpose: a lexer that cannot parse this content
        will not parse it on the next scroll either, and a rebuilt
        `DiffMessage` re-lexes both sides every pass. Asserting the call count
        is what separates the two policies — without it, moving the handler
        inside or outside the cache reads the same.

        Note this branch is not reachable through an unknown extension:
        `highlight` guesses a lexer instead of raising, so the failure has to
        be injected.
        """
        diff_module._highlight_lines_cached.cache_clear()
        calls = 0

        def _no_lexer(*_args: object, **_kwargs: object) -> Content:
            """Fail the way a missing lexer does, counting attempts."""
            nonlocal calls
            calls += 1
            raise LookupError(msg)

        msg = "no lexer for this"
        monkeypatch.setattr(diff_module, "highlight", _no_lexer)
        for _ in range(3):
            rows = _contents(
                compose_diff_lines("@@ -1 +1 @@\n+if x:", path="m.py", after="if x:\n")
            )

        row = next(r for r in rows if "if x:" in r.plain)
        assert not _keyword_spans(row), f"an unlexable row was styled: {row.spans}"
        assert calls == 1, f"an expected failure was re-attempted {calls} times"
        diff_module._highlight_lines_cached.cache_clear()

    def test_source_that_drifted_from_the_diff_renders_plain(self) -> None:
        """Highlighting is only safe while the source still matches the diff.

        A stale rehydration, or `before`/`after` belonging to another file, would
        otherwise paint a row with spans lifted from an unrelated line — colors
        that look authoritative and describe different code. Matching by line
        number cannot detect that; comparing the text can.
        """
        # Line 1 of `after` is not the line the diff says was added there.
        rows = _contents(
            compose_diff_lines(
                "@@ -1 +1 @@\n+if x:", path="m.py", after="something_else = 1\n"
            )
        )
        row = next(r for r in rows if "if x:" in r.plain)
        assert not _keyword_spans(row), f"drifted row was highlighted: {row.spans}"


_SOURCES = (
    "import os\n\n\ndef main():\n    return os.getcwd()\n",
    "<?php echo 1; ?>\n{% block body %}{{ value }}{% endblock %}\n<html></html>\n",
)
"""Two unlike sources, so that a choice that reads the content shows as a difference."""

_DECIDED_BY_NAME = (
    "main.py",
    "index.ts",
    "App.tsx",
    "data.json",
    "README.md",
    "config.yaml",
    "pyproject.toml",
    "main.rs",
    "main.go",
    "main.c",
    "main.cpp",
    "Main.java",
    "script.rb",
    "run.sh",
    "Makefile",
    "Dockerfile",
    ".bashrc",
)
"""Common file names that exactly one lexer claims."""

_LEFT_TO_CONTENT = (
    # A template lexer also takes these names (`_ALIAS_FILENAME_PATTERNS`).
    "index.js",
    "index.html",
    "style.css",
    "layout.xml",
    "script.php",
    # Several lexers claim the name.
    "main.h",
    "query.sql",
    # No lexer claims the name.
    "LICENSE",
    ".gitignore",
    "noext",
    "notes.unknownext",
    # Lexer patterns are case-sensitive.
    "SCRIPT.PY",
    # Textual maps this extension itself.
    "app.tcss",
)
"""Common file names that the lookup leaves to the content guess."""


def _styled(lines: Iterable[Content]) -> list[tuple[str, list[Span]]]:
    """Return the text and the spans of each line.

    `Content` equality compares the text only, so a wrong lexer would pass it.
    """
    return [(line.plain, list(line.spans)) for line in lines]


def _sample_name(pattern: str) -> str:
    """Return a file name that matches the Pygments glob `pattern`."""
    name = re.sub(r"\[(.)[^\]]*\]", r"\1", pattern).replace("*", "x")
    assert fnmatchcase(name, pattern), f"{name!r} does not match {pattern!r}"
    return name


class TestLexerChoice:
    """The lexer picked from the file name is the lexer of the content guess.

    Textual's `guess_language` is the reference. `highlight` runs it when it gets
    no language, so it defines the result that the name lookup must reproduce.
    """

    @pytest.fixture(autouse=True)
    def _no_plugin_lexers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Hide the plugin lexers of the environment from Pygments.

        One installed plugin lexer, such as those of IPython, leaves every name
        to the guess. These tests would then depend on the environment.
        """
        monkeypatch.setattr("pygments.plugin.iter_entry_points", lambda _group: [])

    def test_common_names_get_the_guessed_language(self) -> None:
        """The name decides, and the content does not change the answer."""
        chosen = {
            name: diff_module._language_from_name(f"src/{name}")
            for name in _DECIDED_BY_NAME
        }
        for source in _SOURCES:
            guessed = {
                name: guess_language(source, f"src/{name}") for name in _DECIDED_BY_NAME
            }
            assert chosen == guessed

    def test_names_that_need_the_content_are_left_to_the_guess(self) -> None:
        """`highlight` then gets no language and guesses from the content."""
        chosen = {
            name: diff_module._language_from_name(f"src/{name}")
            for name in _LEFT_TO_CONTENT
        }
        assert chosen == dict.fromkeys(_LEFT_TO_CONTENT)

    def test_highlighted_lines_equal_those_of_the_content_guess(self) -> None:
        """Text and styles are the same with and without the name lookup."""
        for name in (*_DECIDED_BY_NAME, *_LEFT_TO_CONTENT):
            path = f"src/{name}"
            for source in _SOURCES:
                lines = diff_module._highlight_lines(source, path)
                guessed = highlight(source, path=path, tab_size=0).split("\n")
                assert lines is not None, path
                assert _styled(lines) == _styled(guessed), path

    def test_every_name_the_lookup_decides_matches_the_guess(self) -> None:
        """One sample name for each file name pattern of the installed lexers."""
        names = {
            _sample_name(pattern)
            for _name, _aliases, patterns, _mimetypes in get_all_lexers(plugins=False)
            for pattern in patterns
        }
        chosen = {
            name: language
            for name in sorted(names)
            if (language := diff_module._language_from_name(name)) is not None
        }
        # A lookup that decides nothing would pass the comparison below.
        assert len(chosen) > len(names) // 2
        for source in _SOURCES:
            assert chosen == {name: guess_language(source, name) for name in chosen}

    def test_alias_patterns_match_the_installed_pygments(self) -> None:
        """The copied patterns are those of the installed lexer classes.

        The lookup cannot read them from the classes, because that imports every
        lexer module. A Pygments release that changes the set must fail here, so
        that the copy changes together with the lockfile.
        """
        installed = {
            pattern
            for name, _aliases, _patterns, _mimetypes in get_all_lexers(plugins=False)
            for pattern in find_lexer_class(name).alias_filenames
        }
        assert set(diff_module._ALIAS_FILENAME_PATTERNS) == installed

    def test_a_plugin_lexer_leaves_the_choice_to_the_guess(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plugin lexer can claim the name too, and then the content decides."""
        entry = SimpleNamespace(load=lambda: TextLexer)

        def _entry_points(group: str) -> list[SimpleNamespace]:
            """Report one installed plugin lexer."""
            return [entry] if group == LEXER_ENTRY_POINT else []

        assert diff_module._language_from_name("main.py") is not None
        diff_module._language_from_name.cache_clear()
        monkeypatch.setattr("pygments.plugin.iter_entry_points", _entry_points)

        assert diff_module._language_from_name("main.py") is None

    def test_a_failed_lookup_renders_the_row_as_plain_text(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An error in the lookup must not reach `compose`."""

        def _unreadable(_group: str) -> list[SimpleNamespace]:
            """Fail the way unreadable package metadata does."""
            raise OSError(msg)

        msg = "cannot read the entry points"
        monkeypatch.setattr("pygments.plugin.iter_entry_points", _unreadable)
        rows = _contents(
            compose_diff_lines("@@ -1 +1 @@\n+if x:", path="m.py", after="if x:\n")
        )

        row = next(r for r in rows if "if x:" in r.plain)
        assert not _keyword_spans(row), f"a row was styled after a failure: {row.spans}"

    def test_a_python_diff_does_not_import_every_lexer(self) -> None:
        """The first diff of a session loads one lexer module, not all of them.

        The content guess imports every lexer module on its first call, and that
        blocks the message pump. Runs in a subprocess so that `sys.modules` holds
        only what this render loaded. The subprocess sees the plugin lexers of
        the environment, so a dependency that adds one fails this test.
        """
        code = """
            import sys

            from textual.widgets import Static

            from deepagents_code.tui.widgets.diff import compose_diff_lines

            rows = [
                widget.render()
                for widget in compose_diff_lines(
                    "@@ -1 +1 @@\\n+if x:", path="src/m.py", after="if x:\\n"
                )
                if isinstance(widget, Static)
            ]
            styles = {span.style for row in rows for span in row.spans}
            assert "$text-accent" in styles, f"the row is not highlighted: {styles}"
            lexers = [m for m in sys.modules if m.startswith("pygments.lexers.")]
            assert len(lexers) < 10, f"{len(lexers)} lexer modules were imported"
        """
        subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=30
        )


class TestClampSelection:
    """Diff-row selections exclude the gutter from highlight and copy alike.

    The gutter is dropped by rewriting the stored `Selection` (what Textual
    paints) rather than by intercepting `get_selection` (what Textual copies),
    because painting reads the stored geometry directly. Each test below would
    otherwise pass for the copy while leaving the gutter visually selected.
    """

    @staticmethod
    def _row(text: str) -> _DiffRowStatic:
        """Return the rendered row containing `text`."""
        widget = next(w for w in _rendered(_SAMPLE_DIFF) if text in _plain(w))
        assert isinstance(widget, _DiffRowStatic)
        return widget


class TestRowKinds:
    """Rows that are neither added, removed, nor context."""

    def test_second_hunk_is_introduced_by_a_separator(self) -> None:
        """Consecutive hunks read as distinct blocks."""
        diff = "@@ -1 +1 @@\n-a\n+b\n@@ -50 +50 @@\n-c\n+d"
        assert any("diff-hunk-break" in w.classes for w in _rendered(diff)), _texts(
            _rendered(diff)
        )


class TestFormatDiffStats:
    """Tests for the `+N -M` header fragment."""


class TestGutterNumbersTheFileOnDisk:
    """The gutter names lines in the file the user can still open."""

    _INSERTION = (
        "@@ -1,3 +1,5 @@\n"
        " def f():\n"
        "+    # added a\n"
        "+    # added b\n"
        "     return 1\n"
        " end = True"
    )

    def _numbers(self, diff: str) -> list[str]:
        """Return the leading gutter token of every rendered row.

        Returns:
            One gutter string per row, in render order.
        """
        return [_plain(w).split()[0] for w in _rendered(diff)]
