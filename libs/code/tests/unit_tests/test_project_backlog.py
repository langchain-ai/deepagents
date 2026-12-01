"""Cross-session behavior of local dcode project tasks."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import pytest

from deepagents_code.configuration import resolver
from deepagents_code.configuration.types import TomlSnapshot
from deepagents_code.project_backlog import configured_backlog, startup_backlog

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.tools import BaseTool

    from unit_tests.conftest import InstallProfileSnapshot


@pytest.fixture
def project(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    install_profile_snapshot: InstallProfileSnapshot,
) -> Path:
    install_profile_snapshot(tmp_path / "profile", launch_home=tmp_path / "home")
    settings = resolver.resolver_from_snapshots(
        managed=TomlSnapshot.from_table("managed config", {}),
        user=TomlSnapshot.from_table("config.toml", {"backlog": {"enabled": True}}),
    )
    monkeypatch.setattr(resolver, "get_config_resolver", lambda: settings)
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "src").mkdir()
    return root


def _tools(cwd: Path) -> dict[str, BaseTool]:
    backlog = configured_backlog(cwd)
    assert backlog is not None
    return {tool.name: tool for tool in backlog.tools()}


def test_backlog_disabled_by_default(tmp_path: Path) -> None:
    assert configured_backlog(tmp_path) is None
    assert startup_backlog(tmp_path) is None


def test_storage_failure_returns_a_notice(project: Path) -> None:
    backlog = configured_backlog(project)
    assert backlog is not None
    backlog.database.mkdir(parents=True)
    tools = _tools(project)
    assert "Could not access" in tools["add_project_task"].invoke({"title": "Plan"})
    assert startup_backlog(project) == "Could not load open project tasks."


def test_open_tasks_can_be_paged_beyond_startup_preview(project: Path) -> None:
    tools = _tools(project)
    for index in range(21):
        tools["add_project_task"].invoke({"title": f"Task {index + 1}"})
    preview = startup_backlog(project)
    assert preview is not None
    assert "#5 Task 5" in preview
    assert "#6 Task 6" not in preview
    assert "after_id=20" in tools["list_project_tasks"].invoke({})
    assert tools["list_project_tasks"].invoke({"after_id": 20}) == "#21 [open] Task 21"


async def test_project_tasks_survive_sessions_and_concurrent_updates(
    project: Path, tmp_path: Path
) -> None:
    first = _tools(project)
    fresh = _tools(project / "src")
    await asyncio.gather(
        first["add_project_task"].ainvoke({"title": "Check the parser"}),
        fresh["add_project_task"].ainvoke({"title": "Write the guide"}),
    )
    assert startup_backlog(project / "src") is not None
    rows = _tools(project)["list_project_tasks"].invoke({}).splitlines()
    assert len(rows) == 2
    assert {row.split("] ", 1)[1] for row in rows} == {
        "Check the parser",
        "Write the guide",
    }
    ids = [int(row.split()[0].removeprefix("#")) for row in rows]

    other = tmp_path / "other"
    other.mkdir()
    outside = _tools(other)
    assert outside["list_project_tasks"].invoke({}) == "No matching project tasks."
    assert "No project task" in outside["set_project_task_status"].invoke(
        {"task_id": ids[0], "done": True}
    )
    await asyncio.gather(
        first["set_project_task_status"].ainvoke({"task_id": ids[0], "done": True}),
        fresh["set_project_task_status"].ainvoke({"task_id": ids[1], "done": True}),
    )
    assert startup_backlog(project) is None
    assert (
        fresh["list_project_tasks"].invoke({"include_done": True}).count("[done]") == 2
    )
    fresh["set_project_task_status"].invoke({"task_id": ids[1], "done": False})
    assert first["list_project_tasks"].invoke({}) == rows[1]


async def test_fresh_local_session_shows_tasks_from_previous_graph(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langgraph.prebuilt.tool_node import ToolNode

    from deepagents_code.agent import create_cli_agent
    from deepagents_code.app import DeepAgentsApp
    from deepagents_code.hooks.models.domain import SessionStartCause
    from deepagents_code.tool_catalog import _CatalogModel

    graph, _ = create_cli_agent(
        _CatalogModel(), "agent", cwd=project, enable_memory=False, enable_skills=False
    )
    node = graph.nodes["tools"].bound
    assert isinstance(node, ToolNode)
    node.tools_by_name["add_project_task"].invoke({"title": "Review the changelog"})

    fresh = DeepAgentsApp(cwd=project / "src", thread_id="new-thread")
    mount = AsyncMock()
    monkeypatch.setattr(fresh, "_mount_message", mount)
    assert await fresh._run_session_start_hook(SessionStartCause.STARTUP)
    assert mount.await_args is not None
    notice = mount.await_args.args[0]
    assert "#1 Review the changelog" in notice.render().plain
    mount.reset_mock()
    assert await fresh._run_session_start_hook(SessionStartCause.COMPACT)
    mount.assert_not_awaited()
