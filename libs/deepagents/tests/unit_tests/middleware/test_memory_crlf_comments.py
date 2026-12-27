"""Regression tests for HTML comment stripping in CRLF memory files.

`MemoryMiddleware` strips HTML comments from AGENTS.md before injecting it into
the system prompt while leaving comment syntax inside fenced code blocks alone.
A closing fence on a CRLF line must end the block just like on an LF line, so
comments after the fence are still stripped.
"""

from pathlib import Path

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.types import ModelRequest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.middleware.memory import MemoryMiddleware
from tests.unit_tests.chat_model import GenericFakeChatModel


def _fake_anthropic() -> ChatAnthropic:
    """Build a `ChatAnthropic` instance with a dummy key."""
    return ChatAnthropic(model_name="claude-sonnet-4-6", anthropic_api_key="fake")  # type: ignore[call-arg]


def _inject_memory(content: str) -> str:
    """Return the memory text `MemoryMiddleware.modify_request` injects for `content`."""
    source = "/memory/AGENTS.md"
    middleware = MemoryMiddleware(
        backend=FilesystemBackend,
        sources=[source],
        system_prompt="{agent_memory}",
    )
    request = ModelRequest(
        model=_fake_anthropic(),
        messages=[HumanMessage(content="hi")],
        system_message=SystemMessage(content="base"),
        state={"messages": [], "memory_contents": {source: content}},  # type: ignore[typeddict-unknown-key]
    )
    result = middleware.modify_request(request)
    return list(result.system_message.content_blocks)[-1].get("text", "")


def _agents_doc(newline: str, fence: str) -> str:
    """Build an AGENTS.md document with a comment before, inside and after a fenced block."""
    return newline.join(
        [
            "<!-- authoring note -->",
            "# Project",
            f"{fence}html",
            "<!-- inside fence -->",
            f"{fence}",
            "<!-- AUTHOR_NOTE -->",
            "Run `pnpm test` before committing.",
            "",
        ]
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("fence", ["```", "~~~"], ids=["backtick", "tilde"])
def test_html_comment_after_fenced_block_is_stripped(newline: str, fence: str) -> None:
    """A closing fence closes the block for CRLF files too, so later comments are stripped."""
    injected = _inject_memory(_agents_doc(newline, fence))

    assert "AUTHOR_NOTE" not in injected
    assert "authoring note" not in injected
    # Comment syntax inside the fenced block is code and must survive.
    assert "<!-- inside fence -->" in injected
    assert "Run `pnpm test` before committing." in injected


def test_crlf_comment_between_two_fenced_blocks_is_stripped() -> None:
    """In a CRLF file, only comments outside the fenced blocks are removed."""
    content = (
        "```\r\n"
        "<!-- first code -->\r\n"
        "```\r\n"
        "<!-- between blocks -->\r\n"
        "~~~\r\n"
        "<!-- second code -->\r\n"
        "~~~\r\n"
        "<!-- after blocks -->\r\n"
    )

    injected = _inject_memory(content)

    assert "between blocks" not in injected
    assert "after blocks" not in injected
    assert "<!-- first code -->" in injected
    assert "<!-- second code -->" in injected


async def test_async_agent_strips_comment_after_crlf_fenced_block(tmp_path: Path) -> None:
    """Async agent invocation on a CRLF AGENTS.md file strips the comment after the fence."""
    backend = FilesystemBackend(root_dir=str(tmp_path), virtual_mode=False)
    memory_path = str(tmp_path / "AGENTS.md")
    responses = backend.upload_files([(memory_path, _agents_doc("\r\n", "```").encode("utf-8"))])
    assert responses[0].error is None

    fake_model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    middleware = MemoryMiddleware(backend=backend, sources=[memory_path])
    agent = create_agent(model=fake_model, middleware=[middleware])

    await agent.ainvoke({"messages": [HumanMessage(content="Hello")]})

    system_text = fake_model.call_history[0]["messages"][0].text
    assert "AUTHOR_NOTE" not in system_text
    assert "<!-- inside fence -->" in system_text
