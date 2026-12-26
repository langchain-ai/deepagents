"""Estimated context audit for the `/context-doctor` command."""

from __future__ import annotations

import json
import math
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING

from deepagents_code.config import get_glyphs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from deepagents_code.mcp_tools import MCPServerInfo
    from deepagents_code.provider_tool_search import ToolSearchMode, ToolSearchSummary
    from deepagents_code.request_size import PromptSection, RequestSize
    from deepagents_code.skills.load import ExtendedSkillMetadata
    from deepagents_code.tool_catalog import ToolEntry


@dataclass(frozen=True, slots=True)
class ContextDoctorRow:
    """One component in the context audit."""

    label: str
    tokens: int | None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ContextDoctorReport:
    """Structured context audit ready for presentation."""

    rows: tuple[ContextDoctorRow, ...]
    injected_tokens: int
    conversation_tokens: int | None
    provider_tokens: int | None
    tokenized: bool = False
    """Whether section counts come from the provider's tokenizer."""
    context_limit: int | None = None
    """The model's context window in tokens, if known."""


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens using the same four-characters-per-token rule as whip.

    Returns:
        Estimated token count.
    """
    return chars_to_tokens(len(text))


def chars_to_tokens(chars: int) -> int:
    """Estimate tokens for a character count at four characters per token.

    Returns:
        Estimated token count.
    """
    return math.ceil(chars / 4)


def _schema_tokens(
    tools: Sequence[ToolEntry], count: Callable[[str], int]
) -> tuple[int, int]:
    schemas = [tool.schema for tool in tools if tool.schema is not None]
    text = "".join(
        json.dumps(schema, separators=(",", ":"), sort_keys=True) for schema in schemas
    )
    return count(text), len(schemas)


def _bounded(text: str, limit: int = 160) -> str:
    ellipsis = get_glyphs().ellipsis
    return text if len(text) <= limit else f"{text[: limit - len(ellipsis)]}{ellipsis}"


def _skill_tokens(skill: ExtendedSkillMetadata, count: Callable[[str], int]) -> int:
    from deepagents_code.skills.index import format_skill_index

    return count(format_skill_index([skill]))


def format_memory_prompt(contents: Sequence[tuple[str, str]], template: str) -> str:
    """Approximate the memory fragment after middleware strips HTML comments.

    Returns:
        The formatted memory prompt.
    """
    sections = [
        f"{path}\n\n{re.sub(r'<!--.*?-->', '', text, flags=re.DOTALL).rstrip()}"
        for path, text in contents
    ]
    body = "\n\n".join(section for section in sections if section.strip())
    return template.format(agent_memory=body or "(No memory loaded)")


def format_skills_locations(sources: Sequence[str | tuple[str, ...]]) -> str:
    """Format skills locations matching SkillsMiddleware display.

    Returns:
        The formatted skills locations text.
    """
    if not sources:
        return ""
    from deepagents.middleware.skills import (
        _derive_source_label,  # noqa: PLC2701  # Matches SkillsMiddleware source label derivation
        _source_path,  # noqa: PLC2701  # Matches SkillsMiddleware source path resolution
    )

    normalized_sources: list[tuple[str, str] | str] = [
        (s[0], s[1]) if isinstance(s, tuple) else s for s in sources
    ]
    paths = [_source_path(s) for s in normalized_sources]
    labels = [_derive_source_label(s) for s in normalized_sources]
    last = len(normalized_sources) - 1
    locations = [
        f"**{label} Skills**: `{path}`{' (higher priority)' if i == last else ''}"
        for i, (path, label) in enumerate(zip(paths, labels, strict=True))
    ]
    return "\n".join(locations)


def format_skills_prompt(
    skills: Sequence[ExtendedSkillMetadata],
    sources: Sequence[str | tuple[str, ...]] = (),
    *,
    can_execute_scripts: bool = False,
) -> str:
    """Approximate the progressive-disclosure skill index sent to the model.

    Args:
        skills: Discovered skills to list.
        sources: Skill source directories, optionally labeled.
        can_execute_scripts: Whether the agent's shell can run skill scripts.

    Returns:
        The formatted skills prompt.
    """
    from deepagents_code.plugins.adapters.skills_middleware import (
        SKILLS_SYSTEM_PROMPT,
        fill_skill_script_usage,
    )
    from deepagents_code.skills.index import format_skill_index

    skills_list = format_skill_index(skills) or "(No skills available yet)"
    skills_locations = format_skills_locations(sources)
    template = fill_skill_script_usage(
        SKILLS_SYSTEM_PROMPT, can_execute_scripts=can_execute_scripts
    )
    return template.format(
        skills_locations=skills_locations,
        skills_load_warnings="",
        skills_list=skills_list,
    )


def _skills_detail(
    skills: Sequence[ExtendedSkillMetadata], count: Callable[[str], int]
) -> str:
    # Plugin skills (`plugin:skill`) are removed together, so rank them per
    # plugin; other skills rank on their own.
    totals: dict[tuple[str, str], int] = defaultdict(int)
    sizes: dict[tuple[str, str], int] = defaultdict(int)
    built_in = 0
    for skill in skills:
        name, source = skill["name"], skill.get("source", "")
        if source == "plugin" and ":" in name:
            name = name.partition(":")[0]
        key = (name, source)
        built_in += source == "built-in"
        sizes[key] += 1
        totals[key] += _skill_tokens(skill, count)
    ranked = sorted(totals.items(), key=itemgetter(1), reverse=True)[:5]
    if not ranked:
        return ""
    prefix = f"{built_in} built-in (not removable); " if built_in else ""
    return (
        prefix
        + "largest: "
        + ", ".join(
            f"{_skill_cost_label(name, source, sizes[name, source])} ~{tokens:,}"
            for (name, source), tokens in ranked
        )
    )


def _skill_cost_label(name: str, source: str, size: int) -> str:
    if source == "built-in":
        return f"{name} (built-in)"
    if source == "plugin":
        return f"{name} ({size} skill{'' if size == 1 else 's'})"
    return name


def _other_sections_detail(
    sections: Sequence[PromptSection],
    itemized: Sequence[str | None],
    *,
    tokenized: bool,
    limit: int = 4,
) -> str:
    """Name the largest prompt sections that no itemized row covers.

    A section is itemized when its heading is a heading line in the base
    prompt, memory or skills text; a mere mention in prose doesn't count. Text
    before the first heading belongs to the base prompt.

    Returns:
        A `largest: ...` detail, or an empty string when nothing is left.
    """
    itemized_headings = {
        match.group(1).strip()
        for text in itemized
        if text
        for match in re.finditer(r"^#{1,6} (\S.*)$", text, re.MULTILINE)
    }
    ranked = sorted(
        (
            (
                section["heading"],
                section["tokens"]
                if tokenized and "tokens" in section
                else chars_to_tokens(section["chars"]),
            )
            for section in sections
            if section["heading"] and section["heading"] not in itemized_headings
        ),
        key=itemgetter(1),
        reverse=True,
    )[:limit]
    if not ranked:
        return ""
    return "largest: " + ", ".join(
        f"{_bounded(heading, 40)} ~{tokens:,}" for heading, tokens in ranked
    )


_COSTLY_SERVER_TOKENS = 1_000
"""Servers that cost at least this much list their most expensive tools."""


def _costliest_tools(
    names: Sequence[str],
    texts: Sequence[str],
    count: Callable[[str], int],
    limit: int = 3,
) -> str:
    ranked = sorted(
        ((name, count(text)) for name, text in zip(names, texts, strict=True)),
        key=itemgetter(1),
        reverse=True,
    )[:limit]
    return "costliest: " + ", ".join(
        f"{_bounded(name, 40)} ~{tokens:,}" for name, tokens in ranked
    )


def _mcp_row(
    server: MCPServerInfo,
    *,
    count: Callable[[str], int] = estimate_text_tokens,
    deferred_by: str | None = None,
) -> ContextDoctorRow:
    if server.status != "ok":
        detail = _bounded(server.error or server.status.replace("_", " "))
        return ContextDoctorRow(_bounded(f"MCP: {server.name}"), 0, detail)
    names = [tool.name for tool in server.tools]
    definitions = [
        json.dumps(
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema
                    or {"type": "object", "properties": {}},
                },
            },
            separators=(",", ":"),
            sort_keys=True,
        )
        for tool in server.tools
    ]
    tool_count = len(server.tools)
    noun = "tool" if tool_count == 1 else "tools"
    label = _bounded(f"MCP: {server.name} ({tool_count} {noun})")
    tokens = count("".join(definitions))

    def row(sent: int, texts: Sequence[str], detail: str = "") -> ContextDoctorRow:
        # Name the tools worth dropping when the server is a real cost.
        if sent >= _COSTLY_SERVER_TOKENS and tool_count > 1:
            costliest = _costliest_tools(names, texts, count)
            detail = f"{detail}; {costliest}" if detail else costliest
        return ContextDoctorRow(label, sent, detail)

    if deferred_by is None or not tool_count:
        return row(tokens, definitions)
    full = f"~{tokens:,} if every tool loads"
    if deferred_by == "openai":
        # OpenAI keeps deferred tools' names and descriptions in the prompt and
        # holds back only their parameter schemas.
        listed = [
            json.dumps(
                {"name": tool.name, "description": tool.description},
                separators=(",", ":"),
            )
            for tool in server.tools
        ]
        return row(count("".join(listed)), listed, f"names and descriptions; {full}")
    return ContextDoctorRow(label, 0, f"deferred; {full}")


def _mcp_rows(
    servers: Sequence[MCPServerInfo],
    *,
    count: Callable[[str], int],
    deferred_by: str | None = None,
) -> list[ContextDoctorRow]:
    rows: list[ContextDoctorRow] = []
    disabled: dict[str, list[MCPServerInfo]] = defaultdict(list)
    for server in servers:
        if server.status == "disabled" and not server.pending_reconnect:
            disabled[server.error or "disabled"].append(server)
        else:
            rows.append(_mcp_row(server, count=count, deferred_by=deferred_by))
    for reason, group in disabled.items():
        if len(group) == 1:
            rows.append(_mcp_row(group[0], count=count))
        else:
            names = ", ".join(server.name for server in group)
            rows.append(
                ContextDoctorRow(
                    f"MCP: {len(group)} disabled servers",
                    0,
                    f"{_bounded(reason).removesuffix('.')}: {names}",
                )
            )
    return rows


def build_context_doctor_report(
    *,
    system_prompt: str | None,
    memory_prompt: str | None,
    memory_files: int,
    skills_prompt: str | None,
    skills: Sequence[ExtendedSkillMetadata],
    built_in_tools: Sequence[ToolEntry] | None,
    mcp_servers: Sequence[MCPServerInfo],
    conversation_tokens: int | None,
    provider_tokens: int | None,
    tool_search: ToolSearchSummary | None = None,
    request_size: RequestSize | None = None,
    count_tokens: Callable[[str], int] | None = None,
    context_limit: int | None = None,
    predicted_mode: ToolSearchMode | None = None,
) -> ContextDoctorReport:
    """Build a fresh-session audit and reconcile it with live usage when available.

    Args:
        system_prompt: Base system prompt, or `None` when unavailable.
        memory_prompt: Formatted AGENTS.md memory, or `None` when unavailable.
        memory_files: Number of memory files read.
        skills_prompt: Formatted skills index, or `None` when unavailable.
        skills: Loaded skills.
        built_in_tools: Built-in tools, or `None` when they cannot be listed.
        mcp_servers: MCP servers and their tools.
        conversation_tokens: Estimated conversation tokens, if known.
        provider_tokens: Provider-reported context tokens, if known.
        tool_search: The latest request's tool split. When it deferred MCP
            tools, only what the request still sends is counted: names and
            descriptions with native search on OpenAI, nothing with native
            search on Anthropic or with client-side dispatch.
        request_size: Sizes measured on the latest request. They replace the
            built-in tool estimate and add a row for system prompt text that
            the sections above don't cover.
        count_tokens: The provider's tokenizer. Without one, or when the
            latest request was measured only in characters, every section is
            estimated at four characters per token.
        context_limit: The model's context window in tokens, if known.
        predicted_mode: How configuration predicts the active model will
            expose MCP tools. Stands in for `tool_search` until a request
            records one, so a fresh session is not audited as though every MCP
            tool were sent in full.

    Returns:
        The structured context audit.
    """
    if request_size is not None and "system_tokens" not in request_size:
        # Mixing tokenizer counts with character estimates would skew the
        # remainder row, so estimate everything until the request has tokens.
        count_tokens = None
    count = count_tokens or estimate_text_tokens
    rows = [
        ContextDoctorRow(
            "System prompt (base)",
            None if system_prompt is None else count(system_prompt),
            "unavailable for custom or remote agent" if system_prompt is None else "",
        ),
        ContextDoctorRow(
            f"AGENTS.md memory ({memory_files} file{'' if memory_files == 1 else 's'})",
            None if memory_prompt is None else count(memory_prompt),
            "unavailable for custom or remote agent" if memory_prompt is None else "",
        ),
        ContextDoctorRow(
            f"Skills index ({len(skills)} loaded)",
            None if skills_prompt is None else count(skills_prompt),
            _skills_detail(skills, count),
        ),
    ]
    if request_size is not None:
        itemized = [row.tokens for row in rows]
        system_tokens = request_size.get("system_tokens")
        tool_tokens = request_size.get("tool_tokens")
        if count_tokens is None or system_tokens is None or tool_tokens is None:
            system_tokens = chars_to_tokens(request_size["system_chars"])
            tool_tokens = chars_to_tokens(request_size["tool_chars"])
        other = system_tokens - sum(tokens or 0 for tokens in itemized)
        if other > 0:
            detail = _other_sections_detail(
                request_size.get("sections", []),
                [system_prompt, memory_prompt, skills_prompt],
                tokenized=count_tokens is not None,
            ) or (
                "added per request: subagents, interpreter, local context"
                if None not in itemized
                else "as sent; not itemized above"
            )
            rows.append(ContextDoctorRow("Other system prompt text", other, detail))
        sent = request_size["tools"]
        rows.append(
            ContextDoctorRow(
                f"Built-in tool schemas ({sent} tool{'' if sent == 1 else 's'})",
                tool_tokens,
                "as sent on the latest request",
            )
        )
    elif built_in_tools is None:
        rows.append(
            ContextDoctorRow(
                "Built-in tool schemas",
                None,
                "unavailable for custom or remote agent",
            )
        )
    else:
        tokens, schemas = _schema_tokens(built_in_tools, count)
        detail = "sent with every request"
        if schemas != len(built_in_tools):
            detail = f"{schemas} of {len(built_in_tools)} schemas available"
        rows.append(
            ContextDoctorRow(
                f"Built-in tool schemas ({len(built_in_tools)} tools)",
                tokens,
                detail,
            )
        )
    deferred_by = _deferred_by(tool_search, predicted_mode)
    rows.extend(_mcp_rows(mcp_servers, count=count, deferred_by=deferred_by))
    injected = sum(row.tokens or 0 for row in rows)
    return ContextDoctorReport(
        rows=tuple(rows),
        injected_tokens=injected,
        conversation_tokens=conversation_tokens,
        provider_tokens=provider_tokens,
        tokenized=count_tokens is not None,
        context_limit=context_limit,
    )


def _deferred_by(
    tool_search: ToolSearchSummary | None, predicted_mode: ToolSearchMode | None
) -> str | None:
    """Name what defers MCP tools, preferring the recorded split to a prediction.

    Returns:
        `dispatch`, the native search provider, or `None` when MCP tools are
        sent in full.
    """
    if tool_search is None:
        # Only Anthropic's native search is ever predicted; see
        # `provider_tool_search.predict_tool_search_mode`.
        if predicted_mode == "dispatch":
            return "dispatch"
        return "anthropic" if predicted_mode == "native" else None
    if tool_search["mode"] == "native":
        return tool_search.get("provider", "unknown")
    return "dispatch" if tool_search["mode"] == "dispatch" else None


def _share(tokens: int | None, total: int) -> str:
    if not tokens or total <= 0:
        return ""
    percent = tokens * 100 / total
    return "<1%" if percent < 1 else f"{round(percent)}%"


def _advice(row: ContextDoctorRow, share: str) -> str:
    """Name the largest component and the usual way to shrink it.

    Returns:
        One footer sentence.
    """
    largest = f"Largest: {row.label} at {share} of the total."
    if row.label.startswith("MCP:"):
        return f"{largest} Disable it in /mcp (F2) or drop tools it doesn't need."
    if row.label.startswith("Skills index"):
        return (
            f"{largest} Remove skills you added, or disable their plugins (/plugins)."
        )
    if row.label.startswith("AGENTS.md memory"):
        return f"{largest} Trim AGENTS.md to what every session needs."
    return f"{largest} Trim skills or disable an MCP server to shrink the rest."


def render_context_doctor_report(
    report: ContextDoctorReport, width: int | None = None
) -> str:
    """Render a plain-text report.

    Components are sorted largest first, each with its share of the injected
    total, and the footer names the largest one.

    Args:
        report: The audit to render.
        width: Columns available; long details wrap under the detail column.
            `None` keeps each detail on one line.

    Returns:
        Text safe for display without markup parsing.
    """
    unit = "tokens" if report.tokenized else "estimated tokens"
    approx = "" if report.tokenized else "~"
    total_label = "TOTAL injected before conversation"
    conversation_label = "Conversation history"
    provider_label = "Provider-reported context"
    # With the provider's tokenizer the sections are exact, so what is left is
    # mostly the provider's own message framing.
    delta_label = (
        "Message framing / unattributed"
        if report.tokenized
        else "Unattributed / estimation delta"
    )
    total = report.injected_tokens
    ranked = sorted(
        report.rows,
        key=lambda row: -1 if row.tokens is None else row.tokens,
        reverse=True,
    )
    rows: list[tuple[str, str, str, str]] = [
        (
            row.label,
            "unavailable" if row.tokens is None else f"{approx}{row.tokens:,}",
            _share(row.tokens, total),
            row.detail,
        )
        for row in ranked
    ]
    window = (
        f"{_share(total, report.context_limit) or '0%'} of the "
        f"{report.context_limit:,}-token context window"
        if report.context_limit
        else ""
    )
    rows.append((total_label, f"{approx}{total:,}", "", window))
    if report.conversation_tokens is not None:
        # Always an estimate (count_tokens_approximately), even with a tokenizer.
        rows.append((conversation_label, f"~{report.conversation_tokens:,}", "", ""))
    if report.provider_tokens is not None:
        explained = total + (report.conversation_tokens or 0)
        remainder = report.provider_tokens - explained
        rows.extend(
            [
                (provider_label, f"{report.provider_tokens:,}", "", ""),
                (delta_label, f"{remainder:+,}", "", ""),
            ]
        )
    label_width = max(len(label) for label, *_ in rows)
    value_width = max(11, *(len(value) for _, value, _, _ in rows))
    share_width = 4
    detail_indent = " " * (label_width + 2 + value_width + 1 + share_width + 2)
    # Keep at least 20 columns for details so a narrow pane still reads.
    detail_width = max(20, (width or 0) - len(detail_indent))
    lines = [f"Fresh-session context audit ({unit})", ""]
    for label, value, share, detail in rows:
        line = f"{label:<{label_width}}  {value:>{value_width}} {share:>{share_width}}"
        if detail and width is None:
            lines.append(f"{line}  {detail}")
        elif detail:
            wrapped = textwrap.wrap(detail, detail_width, break_on_hyphens=False)
            lines.append(f"{line}  {wrapped[0]}")
            lines.extend(f"{detail_indent}{part}" for part in wrapped[1:])
        else:
            lines.append(line.rstrip())
    largest = ranked[0] if ranked and ranked[0].tokens else None
    footer_start = len(lines)
    lines.extend(
        [
            "",
            (
                "Section counts use the provider's tokenizer; the provider also "
                "counts message framing."
                if report.tokenized
                else "Approximate: section counts use about four characters per token."
            ),
        ]
    )
    if largest is not None:
        lines.append(_advice(largest, _share(largest.tokens, total)))
    else:
        lines.append("Trim skills or disable an MCP server to shrink the context.")
    lines.append("Run /context-doctor again after a change to compare.")
    if width is not None:
        # The table wraps its own details; wrap only the prose footer here.
        footer = [
            part
            for line in lines[footer_start:]
            for part in (textwrap.wrap(line, width, subsequent_indent="  ") or [""])
        ]
        lines = [*lines[:footer_start], *footer]
    return "\n".join(lines)
