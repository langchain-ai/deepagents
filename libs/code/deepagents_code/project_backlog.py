"""Project-scoped tasks shared by local dcode sessions."""

from __future__ import annotations

import logging
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING

from deepagents_code import _paths
from deepagents_code.unicode_security import sanitize_control_chars

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)
_PAGE_SIZE = 20
_PREVIEW_SIZE = 5


def _report_storage_errors[**P](operation: Callable[P, str]) -> Callable[P, str]:
    """Handle storage failures in a backlog tool.

    Returns:
        The tool callable with storage errors reported to the caller.
    """

    @wraps(operation)
    def run(*args: P.args, **kwargs: P.kwargs) -> str:
        try:
            return operation(*args, **kwargs)
        except OSError, sqlite3.Error:
            logger.warning("Project backlog operation failed", exc_info=True)
            return "Could not access the project backlog."

    return run


@dataclass(frozen=True)
class ProjectBacklog:
    """Bind task operations to a project and the user's profile database."""

    database: Path
    project: str

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        _paths.harden_state_dir(self.database.parent)
        with closing(sqlite3.connect(self.database)) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS tasks "
                "(id INTEGER PRIMARY KEY, project TEXT NOT NULL, title TEXT NOT NULL,"
                " done INTEGER NOT NULL DEFAULT 0)"
            )
            yield conn

    def _tasks(
        self, *, include_done: bool = False, after_id: int = 0, limit: int
    ) -> list[tuple[int, str, bool]]:
        if not self.database.exists():
            return []
        with self._connection() as conn:
            return conn.execute(
                "SELECT id, title, done FROM tasks WHERE project = ? AND id > ? "
                "AND (? OR done = 0) ORDER BY id LIMIT ?",
                (self.project, after_id, include_done, limit),
            ).fetchall()

    def preview(self) -> str | None:
        """Render unfinished tasks for a new session.

        Returns:
            A short preview, or `None` when all tasks are done.
        """
        rows = self._tasks(limit=_PREVIEW_SIZE + 1)
        if not rows:
            return None
        lines = ["Open project tasks:"]
        for task_id, title, _ in rows[:_PREVIEW_SIZE]:
            lines.append(f"#{task_id} {sanitize_control_chars(title, max_length=120)}")
        if len(rows) > _PREVIEW_SIZE:
            lines.append("Ask to list project tasks to see more.")
        return "\n".join(lines)

    def tools(self) -> list[BaseTool]:
        """Return tools bound to this project so callers cannot select another one."""
        from langchain_core.tools import tool

        @tool
        @_report_storage_errors
        def add_project_task(title: str) -> str:
            """Save a task to this project's backlog for future sessions.

            Args:
                title: Work to track.

            Returns:
                The stable task ID, or a message if the title is empty.
            """
            title = sanitize_control_chars(title)
            if not title:
                return "Provide a non-empty task title."
            with self._connection() as conn:
                task_id = conn.execute(
                    "INSERT INTO tasks (project, title) VALUES (?, ?)",
                    (self.project, title),
                ).lastrowid
            return f"Added project task #{task_id}."

        @tool
        @_report_storage_errors
        def list_project_tasks(include_done: bool = False, after_id: int = 0) -> str:
            """List saved tasks in this project.

            Args:
                include_done: Include completed tasks alongside open ones.
                after_id: Start after this task ID when reading the next page.

            Returns:
                A page of task IDs, statuses and titles.
            """
            rows = self._tasks(
                include_done=include_done, after_id=after_id, limit=_PAGE_SIZE + 1
            )
            if not rows:
                return "No matching project tasks."
            lines = [
                f"#{task_id} [{'done' if done else 'open'}] {title}"
                for task_id, title, done in rows[:_PAGE_SIZE]
            ]
            if len(rows) > _PAGE_SIZE:
                lines.append(f"Continue with after_id={rows[_PAGE_SIZE - 1][0]}.")
            return "\n".join(lines)

        @tool
        @_report_storage_errors
        def set_project_task_status(task_id: int, done: bool) -> str:
            """Change the status of a saved task in this project.

            Args:
                task_id: ID returned by add_project_task or list_project_tasks.
                done: True to complete the task, False to reopen it.

            Returns:
                The updated status, or a message if the ID was not found.
            """
            with self._connection() as conn:
                changed = conn.execute(
                    "UPDATE tasks SET done = ? WHERE project = ? AND id = ?",
                    (done, self.project, task_id),
                ).rowcount
            if not changed:
                return f"No project task with ID {task_id}."
            return f"Project task #{task_id} is {'done' if done else 'open'}."

        return [add_project_task, list_project_tasks, set_project_task_status]


def configured_backlog(cwd: Path) -> ProjectBacklog | None:
    """Resolve the backlog for a Git worktree or a standalone directory.

    Args:
        cwd: Working directory for this session.

    Returns:
        The project's backlog, or `None` when the option is disabled.
    """
    from deepagents_code.config_manifest import get_option
    from deepagents_code.configuration.resolver import get_config_resolver
    from deepagents_code.project_utils import ProjectContext

    option = get_option("backlog.enabled")
    if option is None or not get_config_resolver().get(option).value:
        return None
    context = ProjectContext.from_user_cwd(cwd)
    project = os.path.normcase(str(context.project_root or context.user_cwd))
    return ProjectBacklog(
        _paths.PATHS.profile.state_dir / "project-backlog.db", project
    )


def startup_backlog(cwd: Path) -> str | None:
    """Return a startup notice without blocking a new session on a storage failure."""
    try:
        backlog = configured_backlog(cwd)
        return backlog.preview() if backlog is not None else None
    except OSError, sqlite3.Error:
        logger.warning("Could not load the project backlog", exc_info=True)
        return "Could not load open project tasks."
