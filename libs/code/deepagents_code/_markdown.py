"""Escaping for external text that reaches Rich/Textual markdown source."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

MARKDOWN_ESCAPES = str.maketrans({char: f"\\{char}" for char in "\\&`*_[]<>|~"})
"""Translation table backing `escape_markdown`.

Covers the inline constructs Rich's markdown parser acts on (emphasis, code
spans, links, autolinks/HTML, HTML entities, strikethrough) plus the `|`
table-cell separator. Block-level punctuation (`#`, `-`, `>`) only has meaning
at the start of a line; line breaks are normalized before translation, and `>`
is escaped anyway because it is cheap.
"""


def escape_markdown(text: str) -> str:
    """Normalize line breaks and escape markdown syntax in external text.

    Args:
        text: Display string that may contain markdown punctuation.

    Returns:
        `text` on one line with markdown-significant characters escaped.
    """
    normalized = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return normalized.translate(MARKDOWN_ESCAPES)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Build a markdown pipe table whose cells render as literal text.

    Every header and cell is escaped via `escape_markdown`, so external text
    can neither forge additional cells with `|` nor be parsed as markdown.

    Args:
        headers: Column headings.
        rows: One sequence of cells per row, each matching `headers` in length.

    Returns:
        The table as markdown source.

    Raises:
        ValueError: If a row's length does not match `headers`. Checked because
            markdown silently drops surplus cells and pads missing ones, so a
            ragged row would corrupt the table with no other diagnostic.
    """
    for row in rows:
        if len(row) != len(headers):
            msg = f"row has {len(row)} cells, expected {len(headers)}"
            raise ValueError(msg)
    lines = [
        "| " + " | ".join(escape_markdown(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(escape_markdown(cell) for cell in row) + " |" for row in rows
    )
    return "\n".join(lines)
