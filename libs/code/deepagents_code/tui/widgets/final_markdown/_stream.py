"""Parse and lay out a reply that grows as it streams."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from deepagents_code.tui.widgets.final_markdown._layout import Layout
from deepagents_code.tui.widgets.final_markdown._parse import build, make_parser
from deepagents_code.tui.widgets.final_markdown._rows import Block, stack_block

if TYPE_CHECKING:
    from markdown_it.token import Token

    from deepagents_code.tui.widgets.final_markdown._layout import Theme
    from deepagents_code.tui.widgets.final_markdown._parse import Node
    from deepagents_code.tui.widgets.final_markdown._rows import Row

_NEWLINE = re.compile(r"\r\n?|\n")
"""Line ends as markdown-it counts them."""


class StreamSource:
    """Markdown source that grows by appends.

    Each append parses the source again from the start of its last top-level
    block, as Textual's `Markdown.append` does. The blocks before it are
    parsed once and kept.

    That parse does not see the kept blocks and does not change them. A link
    reference then resolves only if its definition is in the same parse, and
    a list that an append cuts inside an item marker goes on as a second
    list. Parse the whole source when the stream ends.
    """

    def __init__(self, *, literal_html: bool = False) -> None:
        self.text = ""
        self.stable: list[Node] = []
        """Top-level blocks that later appends do not parse again."""
        self.live: list[Node] = []
        """Blocks of the text after the stable blocks."""
        self.version = 0
        """Number of appends, so a layout knows when the blocks changed."""
        self._parser = make_parser(literal_html=literal_html)
        self._live_start = 0

    def append(self, text: str) -> None:
        """Add `text` and parse the source again from its last block."""
        self.text += text
        tail = self.text[self._live_start :]
        tokens = self._parser.parse(tail)
        index, line = _last_block(tokens)
        if index:
            self.stable.extend(build(tokens[:index]))
            self._live_start += _line_offset(tail, line)
            tokens = tokens[index:]
        self.live = build(tokens)
        self.version += 1


def _last_block(tokens: list[Token]) -> tuple[int, int]:
    """Find the last top-level block that has tokens before it.

    Returns:
        The index of the block's first token and the line the block starts
            on, or `(0, 0)` when no block starts after the first token.
    """
    for index in range(len(tokens) - 1, 0, -1):
        token = tokens[index]
        # Only the token that starts a top-level block has both.
        if not token.level and token.map:
            return index, token.map[0]
    return 0, 0


def _line_offset(text: str, line: int) -> int:
    """Return the offset in `text` at which line number `line` starts."""
    for count, match in enumerate(_NEWLINE.finditer(text), start=1):
        if count == line:
            return match.end()
    return len(text)


class StreamLayout:
    """Rows of a `StreamSource` at one width.

    A stable block is laid out once. Each update lays out the live blocks
    again and stacks them under the rows of the stable blocks, so the rows
    equal `layout(stable + live, width, theme)`.
    """

    def __init__(self, width: int, theme: Theme) -> None:
        self._width = width
        self._maker = Layout(theme)
        self._version = -1
        self._count = 0
        """Stable blocks laid out so far."""
        self._held: Block | None = None
        """The last stable block. Its margins depend on what follows it."""
        self._settled = 0
        """Leading rows of `rows` that belong to the blocks before `_held`."""
        self._owed: int | None = None
        """Bottom margin of the last block in the settled rows."""
        self.rows: list[Row] = []
        """Rows of the whole reply after the last `update`."""
        self.first_changed = 0
        """Index of the first row that the last `update` changed."""

    def update(self, source: StreamSource) -> list[Row]:
        """Lay out what changed in `source` since the last call.

        Returns:
            The rows of the whole reply.
        """
        if self._version == source.version:
            return self.rows
        self._version = source.version
        start = self._settled
        rows = self.rows[:start]
        self._settle(rows, source.stable)
        blocks = [self._maker.top_level(node, self._width) for node in source.live]
        if self._held is not None:
            blocks.insert(0, self._held)
        _stack_last(rows, blocks, self._owed)
        self.first_changed = keep_same_rows(self.rows, rows, start)
        self.rows = rows
        return rows

    def _settle(self, rows: list[Row], stable: list[Node]) -> None:
        """Stack the new stable blocks under `rows`, and hold the last one."""
        for node in stable[self._count :]:
            if self._held is not None:
                self._owed = stack_block(rows, self._held, self._owed)
            self._held = self._maker.top_level(node, self._width)
        self._count = len(stable)
        self._settled = len(rows)


def _stack_last(rows: list[Row], blocks: list[Block], owed: int | None) -> None:
    """Stack the blocks that end a reply under `rows`, in place."""
    for index, block in enumerate(blocks, start=1):
        # The last block of a reply has no margins: see `layout`. The copy
        # leaves a held block its margins for when a block follows it.
        last = Block(block.rows) if index == len(blocks) else block
        owed = stack_block(rows, last, owed)


def keep_same_rows(old: list[Row], new: list[Row], start: int = 0) -> int:
    """Put rows of `old` back into `new` where they render the same.

    A row object that stays the same keeps the strip it was drawn with. Rows
    after the first changed one are checked too: a fence or list that grows
    changes only its last rows.

    Args:
        old: Rows drawn before.
        new: Rows to draw now, changed in place.
        start: Index before which both lists hold the same row objects.

    Returns:
        The index of the first row that differs, or the length of the
            shorter list when all the rows they share are the same.
    """
    shared = min(len(old), len(new))
    first = shared
    for index in range(shared - 1, start - 1, -1):
        before = old[index]
        if before is new[index] or _same(before, new[index]):
            new[index] = before
        else:
            first = index
    return first


def _same(a: Row, b: Row) -> bool:
    """Return whether two rows render the same cells and copy the same text.

    `Row` equality cannot tell: `Content` compares equal on its text alone.
    """
    if (a.joiner, a.margin, a.fill, a.continues_block) != (
        b.joiner,
        b.margin,
        b.fill,
        b.continues_block,
    ):
        return False
    return len(a.parts) == len(b.parts) and all(
        flag_a is flag_b and part_a.is_same(part_b)
        for (part_a, flag_a), (part_b, flag_b) in zip(a.parts, b.parts, strict=True)
    )
