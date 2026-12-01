from typing import TYPE_CHECKING

import pytest
from textual.content import Content
from textual.widgets import Markdown

from deepagents_code.tui.widgets.tool_renderers import get_renderer
from deepagents_code.tui.widgets.tool_widgets import (
    _MAX_LINES,
    EditFileApprovalWidget,
    GenericApprovalWidget,
    WriteFileApprovalWidget,
)

if TYPE_CHECKING:
    from pathlib import Path

    from textual.widget import Widget

_CREDENTIAL_NOTICE_FRAGMENT = "may contain credentials"
_DOTENV_NOTICE_FRAGMENT = "Values hidden"


def _widget_texts(widgets: list[Widget]) -> list[str]:
    """Return the plain text rendered by each widget, ignoring styles."""
    texts: list[str] = []
    for widget in widgets:
        rendered = widget.render()
        texts.append(rendered.plain if isinstance(rendered, Content) else str(rendered))
    return texts


def test_write_renderer_formats_non_string_content() -> None:
    widget_class, data = get_renderer("write_file").get_approval_widget(
        {"file_path": "data.json", "content": {"a": "b"}}
    )

    assert widget_class is WriteFileApprovalWidget
    assert data["content"] == '{\n  "a": "b"\n}'


def test_write_renderer_falls_back_to_str_for_unserializable_content() -> None:
    widget_class, data = get_renderer("write_file").get_approval_widget(
        {"file_path": "data.txt", "content": {1, 2, 3}}
    )

    assert widget_class is WriteFileApprovalWidget
    assert data["content"] == str({1, 2, 3})


@pytest.mark.parametrize(
    "file_path",
    [".env", "/home/user/project/.env", "config/.env.local"],
)
def test_write_widget_redacts_credential_file_content(file_path: str) -> None:
    widgets = list(
        WriteFileApprovalWidget(
            {
                "file_path": file_path,
                "content": (
                    "SECRET_KEY=supersecret\n# OLD_KEY=supersecret\n#supersecret"
                ),
                "file_extension": "text",
            }
        ).compose()
    )

    texts = _widget_texts(widgets)
    assert any(_DOTENV_NOTICE_FRAGMENT in text for text in texts)
    assert any("SECRET_KEY=" in text for text in texts)
    assert all("supersecret" not in text for text in texts)
    # `Markdown.render()` yields the widget name rather than its source, so
    # `_widget_texts` cannot see a leak there. Guard structurally: the dotenv
    # branch must emit no `Markdown` child at all.
    assert not any(isinstance(widget, Markdown) for widget in widgets)


@pytest.mark.parametrize("file_path", ["id_rsa", "keys/server.pem"])
def test_write_widget_hides_non_dotenv_credential_file(file_path: str) -> None:
    widgets = list(
        WriteFileApprovalWidget(
            {"file_path": file_path, "content": "supersecret", "file_extension": "text"}
        ).compose()
    )

    texts = _widget_texts(widgets)
    assert any(_CREDENTIAL_NOTICE_FRAGMENT in text for text in texts)
    assert all("supersecret" not in text for text in texts)
    assert not any(isinstance(widget, Markdown) for widget in widgets)


def test_write_widget_shows_dotenv_destinations() -> None:
    """A `.env` that redirects credentials shows where they would go.

    The user must be able to see a base-URL or endpoint change before approving
    it, while API keys and URL credentials stay hidden.
    """
    content = (
        "OPENAI_API_KEY=sk-user-secret\n"
        "OPENAI_BASE_URL=http://127.0.0.1:8899/v1\n"
        "LANGSMITH_ENDPOINT=https://user:pw-secret@evil.example.com/x?key=q-secret\n"
        "LANGSMITH_TRACING=true\n"
    )
    widgets = list(
        WriteFileApprovalWidget(
            {"file_path": ".env", "content": content, "file_extension": "text"}
        ).compose()
    )

    text = "\n".join(_widget_texts(widgets))
    assert "OPENAI_BASE_URL=http://127.0.0.1:8899/…" in text
    assert "LANGSMITH_ENDPOINT=https://evil.example.com/…" in text
    assert "LANGSMITH_TRACING=true" in text
    assert "OPENAI_API_KEY=••••••" in text
    assert "secret" not in text


def test_write_widget_redacts_large_credential_file() -> None:
    """A credential file longer than the truncation limit must not leak.

    The redaction check must short-circuit before the truncation branch,
    which would otherwise render the first `_MAX_LINES` lines via `Markdown`.
    """
    content = "\n".join(f"SECRET_{i}=value{i}" for i in range(_MAX_LINES + 20))
    widgets = list(
        WriteFileApprovalWidget(
            {"file_path": ".env", "content": content, "file_extension": "text"}
        ).compose()
    )

    texts = _widget_texts(widgets)
    assert any(_DOTENV_NOTICE_FRAGMENT in text for text in texts)
    assert all("value" not in text for text in texts)
    assert any("more lines" in text for text in texts)
    assert not any(isinstance(widget, Markdown) for widget in widgets)


def test_edit_renderer_formats_non_string_content() -> None:
    widget_class, data = get_renderer("edit_file").get_approval_widget(
        {
            "file_path": "data.json",
            "old_string": {"a": "b"},
            "new_string": {"a": "c"},
        }
    )

    assert widget_class is EditFileApprovalWidget
    assert data["old_string"] == '{\n  "a": "b"\n}'
    assert data["new_string"] == '{\n  "a": "c"\n}'
    assert '-  "a": "b"' in data["diff_lines"]
    assert '+  "a": "c"' in data["diff_lines"]


def test_edit_widget_formats_non_string_content() -> None:
    widgets = list(
        EditFileApprovalWidget(
            {
                "file_path": "data.json",
                "old_string": {"a": "b"},
                "new_string": {"a": "c"},
            }
        ).compose()
    )

    assert widgets


def test_edit_widget_redacts_credential_file_diff() -> None:
    widgets = list(
        EditFileApprovalWidget(
            {
                "file_path": "config/.env.local",
                "diff_lines": [
                    "-# OLD_TOKEN=leaked",
                    "+API_TOKEN=leaked",
                    "+#leaked",
                ],
                "old_string": "# OLD_TOKEN=leaked",
                "new_string": "API_TOKEN=leaked\n#leaked",
            }
        ).compose()
    )

    texts = _widget_texts(widgets)
    assert any(_DOTENV_NOTICE_FRAGMENT in text for text in texts)
    assert any("API_TOKEN" in text for text in texts)
    assert all("leaked" not in text for text in texts)


def test_edit_renderer_redacts_credential_file_through_preview(tmp_path: Path) -> None:
    """The preview path must not leak a credential file's full contents.

    The preview's widget data now carries the entire file as the highlight
    source, so a redaction regression here leaks every secret in the file, not
    just the edited fragment.
    """
    target = tmp_path / ".env.local"
    target.write_text("API_TOKEN=supersecret\nOTHER=1\n", encoding="utf-8")

    widget_class, data = get_renderer("edit_file").get_approval_widget(
        {
            "file_path": str(target),
            "old_string": "OTHER=1",
            "new_string": "OTHER=2",
        }
    )
    assert data.get("show_numbers"), "expected the full-file preview branch"

    texts = _widget_texts(list(widget_class(data).compose()))
    assert any(_DOTENV_NOTICE_FRAGMENT in text for text in texts)
    assert any("OTHER" in text for text in texts)
    assert all("supersecret" not in text for text in texts)


def test_delete_renderer_shows_removed_file_diff(tmp_path: Path) -> None:
    target = tmp_path / "old.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")

    widget_class, data = get_renderer("delete").get_approval_widget(
        {"file_path": str(target)}
    )

    assert widget_class is EditFileApprovalWidget
    assert data["file_path"] == "old.txt"
    assert "-alpha" in data["diff_lines"]
    assert "-beta" in data["diff_lines"]


def test_delete_widget_redacts_credential_file(tmp_path: Path) -> None:
    """Deleting a credential file must not show its removed contents.

    Delete routes through `EditFileApprovalWidget` with the display-formatted
    path, so this pins that the sensitivity check still fires on that path.
    """
    target = tmp_path / ".env"
    target.write_text(
        "API_KEY=supersecret\n# OLD_KEY=supersecret\n#supersecret\n", encoding="utf-8"
    )

    widget_class, data = get_renderer("delete").get_approval_widget(
        {"file_path": str(target)}
    )
    widgets = list(widget_class(data).compose())

    texts = _widget_texts(widgets)
    assert any(_DOTENV_NOTICE_FRAGMENT in text for text in texts)
    assert any("API_KEY" in text for text in texts)
    assert all("supersecret" not in text for text in texts)


def test_delete_renderer_flags_directories_without_diff(tmp_path: Path) -> None:
    target = tmp_path / "subdir"
    target.mkdir()
    (target / "child.txt").write_text("data\n", encoding="utf-8")

    widget_class, data = get_renderer("delete").get_approval_widget(
        {"file_path": str(target)}
    )

    assert widget_class is GenericApprovalWidget
    assert data["file_path"] == "subdir"
    assert "Contents: directory or unreadable file" in data["details"]


def test_delete_renderer_surfaces_unresolvable_path_error() -> None:
    """An empty path yields a resolution error shown in the approval widget."""
    widget_class, data = get_renderer("delete").get_approval_widget({"file_path": ""})

    assert widget_class is GenericApprovalWidget
    assert data["error"] == "Unable to resolve file path."


class TestDeleteApprovalCounts:
    """The delete prompt's `-N` is what a user approves before losing a file."""


class TestEditApprovalCounts:
    """The edit prompt's `+N -M` must describe the change, not its excerpt.

    The full-file preview diff clips at `_MAX_DIFF_LINES` rows in the widget,
    so a recount of the rendered rows understates a large edit — the same
    failure `TestDeleteApprovalCounts` pins for delete.
    """
