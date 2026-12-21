"""Tests for the `/context` usage modal."""

from __future__ import annotations

from textual.app import App

from deepagents_code.tui.widgets.context_usage import ContextUsageScreen, _ContextUsage


async def _render(tools_line: str | None) -> str:
    app: App[None] = App()
    async with app.run_test(size=(100, 30)) as pilot:
        app.push_screen(
            ContextUsageScreen(
                context_tokens=60_000,
                conversation_tokens=20_000,
                context_limit=400_000,
                model_spec="openai:gpt-6.2-sol",
                approximate=False,
                tools_line=tools_line,
            )
        )
        await pilot.pause()
        return str(app.screen.query_one(_ContextUsage).render())


async def test_shows_latest_tool_split() -> None:
    rendered = await _render("19 sent in full, 137 MCP deferred (native tool search)")
    assert "Tools: 19 sent in full, 137 MCP deferred (native tool search)" in rendered


async def test_omits_tool_split_until_recorded() -> None:
    assert "Tools:" not in await _render(None)
