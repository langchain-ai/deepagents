"""Tests for context-doctor report construction."""

from __future__ import annotations

from typing import TYPE_CHECKING

from deepagents.backends.filesystem import FilesystemBackend
from langchain.agents.middleware.types import ModelRequest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from deepagents_code.config import ASCII_GLYPHS
from deepagents_code.context_doctor import (
    _bounded,
    build_context_doctor_report,
    format_memory_prompt,
    format_skills_prompt,
    render_context_doctor_report,
)
from deepagents_code.mcp_tools import MCPServerInfo, MCPToolInfo
from deepagents_code.plugins.adapters.skills_middleware import PluginSkillsMiddleware
from deepagents_code.tool_catalog import ToolEntry

if TYPE_CHECKING:
    import pytest


def test_skill_source_explanation_in_agent_and_context_doctor() -> None:
    middleware = PluginSkillsMiddleware(backend=FilesystemBackend(), sources=[])
    request = ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=[],
        state={"messages": []},
    )
    result = middleware.modify_request(request)
    assert result.system_message is not None
    for prompt in (result.system_message.text, format_skills_prompt([])):
        assert (
            prompt.count('Sources labeled "Deepagents" are specific to this agent tool')
            == 1
        )
        assert '"Agents" are shared across all agent tools on this machine' in prompt
        assert "{skill_script_usage}" not in prompt


def test_skill_script_guidance_follows_shell_access() -> None:
    template = (
        "{skills_locations}{skills_load_warnings}{skills_list}\n{skill_script_usage}"
    )
    request = ModelRequest(
        model=GenericFakeChatModel(messages=iter([])),
        messages=[],
        state={"messages": []},
    )
    for can_execute in (True, False):
        middleware = PluginSkillsMiddleware(
            backend=FilesystemBackend(),
            sources=[],
            system_prompt=template,
            can_execute_scripts=can_execute,
        )
        result = middleware.modify_request(request)
        assert result.system_message is not None
        assert (
            "Run scripts with `execute`" in result.system_message.text
        ) is can_execute
        assert "{skill_script_usage}" not in result.system_message.text


def test_format_memory_prompt_strips_html_comments() -> None:
    prompt = format_memory_prompt(
        [("AGENTS.md", "visible<!-- secret marker -->\ntext")],
        "<agent_memory>\n{agent_memory}\n</agent_memory>",
    )

    assert "secret marker" not in prompt
    assert "AGENTS.md\n\nvisible\ntext" in prompt


def test_report_counts_schemas_and_surfaces_mcp_errors() -> None:
    tools = [
        ToolEntry(
            "read_file",
            "Read a file",
            {"type": "function", "function": {"name": "read_file"}},
        )
    ]
    servers = [
        MCPServerInfo(
            name="docs",
            transport="http",
            tools=(
                MCPToolInfo(
                    name="search",
                    description="Search docs",
                    input_schema={"type": "object", "properties": {}},
                ),
            ),
        ),
        MCPServerInfo(
            name="broken*server",
            transport="http",
            status="error",
            error="connection [failed]",
        ),
        *(
            MCPServerInfo(
                name=name,
                transport="http",
                status="disabled",
                error="Disabled by user (F2 to re-enable).",
            )
            for name in ("notion", "slack")
        ),
        MCPServerInfo(
            name="github",
            transport="http",
            status="disabled",
            error="Reconnect to load tools.",
            pending_reconnect=True,
        ),
    ]

    report = build_context_doctor_report(
        system_prompt="system",
        memory_prompt="memory",
        memory_files=1,
        skills_prompt="skills",
        skills=[],
        built_in_tools=tools,
        mcp_servers=servers,
        conversation_tokens=20,
        provider_tokens=100,
    )
    rendered = render_context_doctor_report(report)

    assert report.injected_tokens > 0
    assert "MCP: docs (1 tool)" in rendered
    assert "MCP: broken*server" in rendered
    assert "connection [failed]" in rendered
    disabled_row = next(
        line
        for line in rendered.splitlines()
        if line.startswith("MCP: 2 disabled servers")
    )
    assert "~0" in disabled_row
    assert "notion, slack" in disabled_row
    assert rendered.count("F2 to re-enable") == 1
    assert "MCP: github" in rendered
    assert "Reconnect to load tools." in rendered
    assert "Provider-reported context" in rendered


def test_bounded_uses_length_aware_ascii_ellipsis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "deepagents_code.context_doctor.get_glyphs", lambda: ASCII_GLYPHS
    )

    result = _bounded("abcdefghij", limit=7)

    assert result == "abcd..."
    assert len(result) == 7


def test_deferred_mcp_schemas_do_not_count_as_injected() -> None:
    from deepagents_code.provider_tool_search import ToolSearchSummary

    servers = [
        MCPServerInfo(
            name="docs",
            transport="http",
            tools=(
                MCPToolInfo(
                    name="search",
                    description="Search docs",
                    input_schema={"type": "object", "properties": {}},
                ),
            ),
        )
    ]

    def report(summary: ToolSearchSummary | None) -> str:
        return render_context_doctor_report(
            build_context_doctor_report(
                system_prompt="system",
                memory_prompt="memory",
                memory_files=1,
                skills_prompt="skills",
                skills=[],
                built_in_tools=[],
                mcp_servers=servers,
                conversation_tokens=None,
                provider_tokens=None,
                tool_search=summary,
            )
        )

    eager = report(ToolSearchSummary(mode="eager", sent=1, deferred=0))
    native = report(ToolSearchSummary(mode="native", sent=1, deferred=1))
    row = next(line for line in native.splitlines() if line.startswith("MCP: docs"))
    assert "~0" in row
    assert "deferred; ~" in row
    assert "if every tool loads" in row
    assert "deferred" not in eager
    assert report(None) == eager
