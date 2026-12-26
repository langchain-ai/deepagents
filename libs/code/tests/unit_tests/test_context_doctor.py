"""Tests for context-doctor report construction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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


def _docs_server() -> MCPServerInfo:
    return MCPServerInfo(
        name="docs",
        transport="http",
        tools=(
            MCPToolInfo(
                name="search",
                description="Search the documentation " * 20,
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "q" * 400}
                    },
                },
            ),
        ),
    )


def _doctor_text(**overrides: Any) -> str:
    kwargs: dict[str, Any] = {
        "system_prompt": "system",
        "memory_prompt": "memory",
        "memory_files": 1,
        "skills_prompt": "skills",
        "skills": [],
        "built_in_tools": [],
        "mcp_servers": [_docs_server()],
        "conversation_tokens": None,
        "provider_tokens": None,
    }
    kwargs.update(overrides)
    return render_context_doctor_report(build_context_doctor_report(**kwargs))


def _row(text: str, prefix: str) -> str:
    return next(line for line in text.splitlines() if line.startswith(prefix))


def _row_tokens(text: str, prefix: str) -> int:
    value = _row(text, prefix)[len(prefix) :].split()[0]
    return int(value.removeprefix("~").replace(",", ""))


def test_deferred_mcp_tools_count_what_the_provider_still_sends() -> None:
    from deepagents_code.provider_tool_search import ToolSearchSummary

    eager = _doctor_text(
        tool_search=ToolSearchSummary(mode="eager", sent=1, deferred=0)
    )
    openai = _doctor_text(
        tool_search=ToolSearchSummary(
            mode="native", sent=1, deferred=1, provider="openai"
        )
    )
    anthropic = _doctor_text(
        tool_search=ToolSearchSummary(
            mode="native", sent=1, deferred=1, provider="anthropic"
        )
    )
    prefix = "MCP: docs (1 tool)"
    full = _row_tokens(eager, prefix)
    assert "deferred" not in eager
    assert _doctor_text() == eager
    # OpenAI keeps names and descriptions; the parameter schema is held back.
    assert 0 < _row_tokens(openai, prefix) < full
    assert f"names and descriptions; ~{full:,} if every tool loads" in _row(
        openai, prefix
    )
    assert _row_tokens(anthropic, prefix) == 0
    assert f"deferred; ~{full:,} if every tool loads" in _row(anthropic, prefix)
    dispatch = _doctor_text(
        tool_search=ToolSearchSummary(mode="dispatch", sent=3, deferred=1)
    )
    assert _row(dispatch, prefix) == _row(anthropic, prefix)


def test_predicted_mode_defers_mcp_tools_before_any_request() -> None:
    """A fresh session is audited as the first request will actually be sent."""
    from deepagents_code.provider_tool_search import ToolSearchSummary

    prefix = "MCP: docs (1 tool)"
    full = _row_tokens(_doctor_text(), prefix)
    assert full > 0
    for mode in ("dispatch", "native"):
        predicted = _doctor_text(predicted_mode=mode)
        assert _row_tokens(predicted, prefix) == 0
        assert f"deferred; ~{full:,} if every tool loads" in _row(predicted, prefix)
    assert _doctor_text(predicted_mode="eager") == _doctor_text()
    # A recorded split is what was sent, so it overrides the prediction.
    recorded = _doctor_text(
        tool_search=ToolSearchSummary(mode="eager", sent=1, deferred=0),
        predicted_mode="dispatch",
    )
    assert _row_tokens(recorded, prefix) == full


def test_request_size_replaces_tool_estimate_and_itemizes_the_rest() -> None:
    from deepagents_code.request_size import RequestSize

    measured = _doctor_text(
        request_size=RequestSize(system_chars=4_000, tool_chars=2_000, tools=3)
    )
    other = _row(measured, "Other system prompt text")
    # 1,000 sent minus the three itemized sections ("system", "memory", "skills").
    assert _row_tokens(measured, "Other system prompt text") == 1_000 - 2 - 2 - 2
    assert "added per request" in other
    assert _row_tokens(measured, "Built-in tool schemas (3 tools)") == 500
    assert "as sent on the latest request" in _row(measured, "Built-in tool schemas")

    custom = _doctor_text(
        system_prompt=None,
        request_size=RequestSize(system_chars=400, tool_chars=0, tools=0),
    )
    assert "not itemized above" in _row(custom, "Other system prompt text")

    covered = _doctor_text(
        request_size=RequestSize(system_chars=8, tool_chars=4, tools=1)
    )
    assert "Other system prompt text" not in covered
    assert "Built-in tool schemas (1 tool)" in covered


def test_tokenizer_counts_sections_and_uses_measured_request_tokens() -> None:
    from deepagents_code.request_size import RequestSize

    def words(text: str) -> int:
        return len(text.split())

    measured = RequestSize(
        system_chars=4_000,
        tool_chars=2_000,
        tools=3,
        system_tokens=900,
        tool_tokens=450,
    )
    text = _doctor_text(request_size=measured, count_tokens=words)
    assert text.startswith("Fresh-session context audit (tokens)")
    assert "provider's tokenizer" in text
    assert _row_tokens(text, "System prompt (base)") == 1
    # 900 measured minus one token each for "system", "memory" and "skills".
    assert _row_tokens(text, "Other system prompt text") == 897
    assert _row_tokens(text, "Built-in tool schemas (3 tools)") == 450


def test_request_without_tokens_keeps_every_section_estimated() -> None:
    from deepagents_code.request_size import RequestSize

    size = RequestSize(system_chars=4_000, tool_chars=2_000, tools=3)
    text = _doctor_text(request_size=size, count_tokens=lambda _: 1)
    assert text == _doctor_text(request_size=size)
    assert "(estimated tokens)" in text


def _value_end(line: str, value: str) -> int:
    return line.index(value) + len(value)


def test_summary_rows_align_with_component_rows() -> None:
    text = _doctor_text(conversation_tokens=21, provider_tokens=50_000)
    component = _row(text, "System prompt (base)")
    total = _row(text, "TOTAL injected before conversation")
    conversation = _row(text, "Conversation history")
    # The tilde sits next to the number, not before the padding.
    assert "~ " not in total
    assert "~ " not in conversation
    ends = {
        _value_end(line, line.split()[-1])
        for line in (total, conversation, _row(text, "Provider-reported context"))
    }
    # Component rows end with their share of the total; the count precedes it.
    assert component.split()[-1].endswith("%")
    ends.add(_value_end(component, component.split()[-2]))
    assert len(ends) == 1


def test_long_details_wrap_under_the_detail_column() -> None:
    servers = [
        MCPServerInfo(
            name=f"server{i}",
            transport="http",
            status="disabled",
            error="Disabled by user (F2 to re-enable).",
        )
        for i in range(12)
    ]
    text = render_context_doctor_report(
        build_context_doctor_report(
            system_prompt="system",
            memory_prompt="memory",
            memory_files=2,
            skills_prompt="skills",
            skills=[],
            built_in_tools=[],
            mcp_servers=servers,
            conversation_tokens=None,
            provider_tokens=None,
        ),
        width=80,
    )
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if "disabled servers" in line)
    detail_column = lines[first].index("Disabled by user")
    continuation = lines[first + 1]
    assert len(continuation) - len(continuation.lstrip()) == detail_column
    assert "server11" in text
    assert all(len(line) <= 80 for line in lines)
    assert "AGENTS.md memory (2 files)" in text


def test_tokenized_counts_drop_the_approximation_mark() -> None:
    text = _doctor_text(count_tokens=lambda _: 1, conversation_tokens=3)
    assert "~1" not in _row(text, "System prompt (base)")
    assert "~" not in _row(text, "TOTAL injected before conversation")
    # Conversation history is always estimated, so it keeps the mark.
    assert "~3" in _row(text, "Conversation history")
    assert "AGENTS.md memory (1 file)" in text
    assert "~" in _row(_doctor_text(), "System prompt (base)")


def test_components_rank_by_size_with_shares_and_named_advice() -> None:
    text = _doctor_text(context_limit=200_000)
    rows = text.splitlines()[2:7]
    assert rows[0].startswith("MCP: docs (1 tool)")
    assert rows[0].split()[-1].endswith("%")
    assert "Largest: MCP: docs (1 tool) at" in text
    assert "Disable it in /mcp (F2)" in text
    assert "of the 200,000-token context window" in _row(
        text, "TOTAL injected before conversation"
    )


def test_tokenized_delta_is_labelled_as_framing() -> None:
    tokenized = _doctor_text(count_tokens=lambda _: 1, provider_tokens=500)
    estimated = _doctor_text(provider_tokens=500)
    assert "Message framing / unattributed" in tokenized
    assert "Unattributed / estimation delta" in estimated


def test_other_row_names_sections_the_itemized_rows_do_not_cover() -> None:
    from deepagents_code.request_size import PromptSection, RequestSize

    size = RequestSize(
        system_chars=6_000,
        tool_chars=0,
        tools=0,
        sections=[
            PromptSection(heading="", chars=6),
            PromptSection(heading="Subagents", chars=4_000),
            PromptSection(heading="Local Context", chars=800),
            # A heading line in the memory text, so the memory row has it.
            PromptSection(heading="Agent Memory", chars=10),
        ],
    )
    other = _row(
        _doctor_text(
            request_size=size,
            # Mentioning "Subagents" in prose doesn't make it itemized.
            system_prompt="Use Subagents for parallel work.",
            memory_prompt="# Agent Memory\nmemory",
        ),
        "Other system prompt text",
    )
    assert "largest: Subagents ~1,000, Local Context ~200" in other
    assert "Agent Memory" not in other

    no_sections = RequestSize(system_chars=6_000, tool_chars=0, tools=0)
    assert "added per request" in _row(
        _doctor_text(request_size=no_sections), "Other system prompt text"
    )


def test_costly_mcp_servers_name_their_costliest_tools() -> None:
    from deepagents_code.provider_tool_search import ToolSearchSummary

    server = MCPServerInfo(
        name="wiki",
        transport="http",
        tools=tuple(
            MCPToolInfo(name=f"tool{i}", description="word " * (200 * i))
            for i in range(1, 6)
        ),
    )
    eager = _doctor_text(mcp_servers=[server])
    assert "costliest: tool5 ~" in _row(eager, "MCP: wiki (5 tools)")
    openai = _doctor_text(
        mcp_servers=[server],
        tool_search=ToolSearchSummary(
            mode="native", sent=0, deferred=5, provider="openai"
        ),
    )
    row = _row(openai, "MCP: wiki (5 tools)")
    assert "names and descriptions;" in row
    assert "; costliest: tool5 ~" in row
    assert ", tool4 ~" in row
    assert "tool1" not in row
    # A small server, or one the provider fully defers, lists nothing.
    assert "costliest" not in _doctor_text()
    anthropic = _doctor_text(
        mcp_servers=[server],
        tool_search=ToolSearchSummary(
            mode="native", sent=0, deferred=5, provider="anthropic"
        ),
    )
    assert "costliest" not in anthropic


def test_skills_detail_labels_built_ins_and_groups_plugins() -> None:
    from deepagents_code.skills.load import ExtendedSkillMetadata

    def skill(name: str, source: str, words: int) -> ExtendedSkillMetadata:
        return ExtendedSkillMetadata(
            path=f"/skills/{name}/SKILL.md",
            name=name,
            description="word " * words,
            license=None,
            compatibility=None,
            metadata={},
            allowed_tools=[],
            source=source,  # ty: ignore[invalid-argument-type]
        )

    skills = [
        skill("chat@market:send", "plugin", 40),
        skill("chat@market:configure", "plugin", 40),
        skill("release-checklist", "user", 50),
        skill("plugin-discovery", "built-in", 90),
        skill("small-bundled-skill", "built-in", 1),
        skill("format-check", "project", 30),
        skill("colon:in-user-skill", "user", 5),
    ]
    text = _doctor_text(skills=skills)
    detail = _row(text, "Skills index (7 loaded)")
    assert "2 built-in (not removable); largest:" in detail
    assert "plugin-discovery (built-in) ~" in detail
    assert "small-bundled-skill" not in detail
    assert "chat@market (2 skills) ~" in detail
    assert "chat@market:send" not in detail
    assert ", release-checklist ~" in detail
    # Only plugin skills group; a user skill keeps its full name.
    assert "colon:in-user-skill ~" in detail
