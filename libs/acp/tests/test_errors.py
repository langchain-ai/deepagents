from __future__ import annotations

from typing import Any

import pytest
from acp.exceptions import RequestError
from acp.schema import TextContentBlock
from langchain_core.exceptions import (
    ModelInvalidRequestError,
    ModelRateLimitError,
)

from deepagents_acp._errors import redact, turn_error
from deepagents_acp.server import AgentServerACP
from tests.test_agent import FakeACPClient

# Built at runtime so secret scanners don't flag these fakes.
_OPENAI_KEY = "sk-" + "proj-" + "x" * 24
_GOOGLE_KEY = "AI" + "za" + "x" * 35


def test_turn_error_names_the_type_and_keeps_the_provider_text() -> None:
    error = turn_error(ModelRateLimitError("429 Too Many Requests: retry in 30s"))

    assert error.code == -32603
    assert str(error) == "Internal error: ModelRateLimitError: 429 Too Many Requests: retry in 30s"
    assert error.data == {"errorType": "ModelRateLimitError", "errorKind": "rate_limit"}


def test_turn_error_gives_no_kind_for_other_exceptions() -> None:
    error = turn_error(ValueError("bad state"))

    assert str(error) == "Internal error: ValueError: bad state"
    assert error.data == {"errorType": "ValueError"}


def test_turn_error_adds_notes_and_collapses_whitespace() -> None:
    exc = ModelInvalidRequestError("Bad request:\n\n  schema   rejected")
    exc.add_note("tool definitions came from MCP")
    exc.add_note("During task with name 'model' and id 'abc'")

    assert str(turn_error(exc)).endswith(
        "Bad request: schema rejected tool definitions came from MCP"
    )


def test_turn_error_caps_the_message() -> None:
    message = str(turn_error(RuntimeError("x" * 5000)))

    assert len(message) < 1100
    assert message.endswith("…")


def test_turn_error_handles_an_empty_message() -> None:
    assert str(turn_error(RuntimeError())) == "Internal error: RuntimeError: no details"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "POST https://generativelanguage.googleapis.com/v1beta/models/x?key=abc123 failed",
            "POST https://generativelanguage.googleapis.com failed",
        ),
        ("https://user:pw@proxy.example.com:8443/v1", "https://proxy.example.com:8443"),
        ("Authorization: Bearer abc.def.ghi", "Authorization: Bearer [redacted]"),
        ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic [redacted]"),
        (
            "OPENAI_API_KEY=abc client_secret=xyz",
            "OPENAI_API_KEY=[redacted] client_secret=[redacted]",
        ),
        ("got bearer tok_123 back", "got bearer [redacted] back"),
        ("api_key=s3cr3t&model=x", "api_key=[redacted]&model=x"),
        ('{"api-key": "s3cr3t"}', '{"api-key": "[redacted]"}'),
        (
            "Incorrect API key provided: " + _OPENAI_KEY,
            "Incorrect API key provided: [redacted]",
        ),
        ("key " + _GOOGLE_KEY + " leaked", "key [redacted] leaked"),
        ("only allowed for OBJECT type", "only allowed for OBJECT type"),
        ("missing key: 'object_type'", "missing key: 'object_type'"),
        ("unexpected token: '}'", "unexpected token: '}'"),
    ],
)
def test_redact(text: str, expected: str) -> None:
    assert redact(text) == expected


class _FailingGraph:
    def __init__(self, exc: BaseException) -> None:
        self.exc = exc

    async def astream(self, *args: Any, **kwargs: Any):
        raise self.exc
        yield


async def test_prompt_passes_a_request_error_through_unchanged() -> None:
    original = RequestError.auth_required({"message": "no key for anthropic"})
    server = AgentServerACP(agent=lambda _context: _FailingGraph(original))  # type: ignore[arg-type]
    server.on_connect(FakeACPClient())  # type: ignore[arg-type]
    session = await server.new_session(cwd="/tmp", mcp_servers=[])

    with pytest.raises(RequestError) as caught:
        await server.prompt(
            [TextContentBlock(type="text", text="Hi")], session_id=session.session_id
        )

    assert caught.value is original
