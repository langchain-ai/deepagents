"""Utilities for project root detection and project-specific configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from deepagents_code._env_vars import SERVER_ENV_PREFIX
from deepagents_code._git import find_git_root

if TYPE_CHECKING:
    from collections.abc import Mapping

import logging

logger = logging.getLogger(__name__)

_INSTRUCTION_NAMES = ("AGENTS.md", "CLAUDE.md")


@dataclass(frozen=True)
class ProjectContext:
    """Explicit user/project path context for project-sensitive behavior.

    Attributes:
        user_cwd: Authoritative working directory from the app invocation.
        project_root: Resolved project root for `user_cwd`, if one exists.
    """

    user_cwd: Path
    project_root: Path | None = None

    def __post_init__(self) -> None:
        """Validate that path fields are absolute.

        Raises:
            ValueError: If `user_cwd` or `project_root` is not absolute.
        """
        if not self.user_cwd.is_absolute():
            msg = f"user_cwd must be absolute, got {self.user_cwd!r}"
            raise ValueError(msg)
        if self.project_root is not None and not self.project_root.is_absolute():
            msg = f"project_root must be absolute, got {self.project_root!r}"
            raise ValueError(msg)

    @classmethod
    def from_user_cwd(cls, user_cwd: str | Path) -> ProjectContext:
        """Build a project context from an explicit user working directory.

        Args:
            user_cwd: User invocation directory.

        Returns:
            Resolved project context.
        """
        resolved_cwd = Path(user_cwd).expanduser().resolve()
        return cls(
            user_cwd=resolved_cwd,
            project_root=find_project_root(resolved_cwd),
        )

    def resolve_user_path(self, path: str | Path) -> Path:
        """Resolve a path relative to the explicit user working directory.

        Args:
            path: Absolute or relative user-facing path.

        Returns:
            Absolute resolved path.
        """
        candidate = Path(path).expanduser()
        if candidate.is_absolute():
            return candidate.resolve()
        return (self.user_cwd / candidate).resolve()

    def project_agent_md_paths(self) -> list[Path]:
        """Return root instructions followed by those on the path to the cwd."""
        if self.project_root is None:
            return []
        root = self.project_root.resolve()
        paths = _root_instruction_paths(root)
        cwd = self.user_cwd.resolve()
        if not cwd.is_relative_to(root):
            return paths

        directory = root
        for part in cwd.relative_to(root).parts:
            directory /= part
            path = _find_instruction_file(directory, root, _INSTRUCTION_NAMES)
            if path is not None and path not in paths:
                paths.append(path)
        return paths

    def project_skills_dir(self) -> Path | None:
        """Return the project `.deepagents/skills` directory, if any."""
        if self.project_root is None:
            return None
        return self.project_root / ".deepagents" / "skills"

    def project_agents_dir(self) -> Path | None:
        """Return the project `.deepagents/agents` directory, if any."""
        if self.project_root is None:
            return None
        return self.project_root / ".deepagents" / "agents"

    def project_agent_skills_dir(self) -> Path | None:
        """Return the project `.agents/skills` directory, if any."""
        if self.project_root is None:
            return None
        return self.project_root / ".agents" / "skills"


def get_server_project_context(
    env: Mapping[str, str] | None = None,
) -> ProjectContext | None:
    """Read the server project context from environment transport data.

    Args:
        env: Environment mapping to read from.

    Returns:
        Reconstructed project context, or `None` if no server context exists.
    """
    environment = os.environ if env is None else env
    raw_cwd = environment.get(f"{SERVER_ENV_PREFIX}CWD")
    if not raw_cwd:
        return None

    try:
        user_cwd = Path(raw_cwd).expanduser().resolve()
        raw_project_root = environment.get(f"{SERVER_ENV_PREFIX}PROJECT_ROOT")
        project_root = (
            Path(raw_project_root).expanduser().resolve()
            if raw_project_root
            else find_project_root(user_cwd)
        )
    except OSError:
        logger.warning(
            "Could not resolve server project context from CWD=%s",
            raw_cwd,
            exc_info=True,
        )
        return None

    return ProjectContext(user_cwd=user_cwd, project_root=project_root)


def find_project_root(start_path: str | Path | None = None) -> Path | None:
    """Find the project root by looking for git metadata.

    Args:
        start_path: Directory to start searching from.
            Defaults to current working directory.

    Returns:
        Path to the project root if found, None otherwise.
    """
    current = Path(start_path or Path.cwd()).expanduser().resolve()
    return find_git_root(current)


def find_project_agent_md(project_root: Path) -> list[Path]:
    """Find root instructions, keeping `.deepagents/AGENTS.md` first.

    At the root, `CLAUDE.md` is a fallback for a missing `AGENTS.md`.

    Args:
        project_root: Path to the project root directory.

    Returns:
        Existing instruction paths, with in-project symlinks resolved.
    """
    return _root_instruction_paths(project_root.resolve())


def _root_instruction_paths(root: Path) -> list[Path]:
    """Collect instructions from an already resolved root.

    Returns:
        Existing root instruction paths in loading order.
    """
    paths = (
        _find_instruction_file(root / ".deepagents", root, ("AGENTS.md",)),
        _find_instruction_file(root, root, _INSTRUCTION_NAMES),
    )
    return [path for path in paths if path is not None]


def _find_instruction_file(
    directory: Path, root: Path, names: tuple[str, ...]
) -> Path | None:
    """Resolve instruction candidates in priority order.

    Returns:
        The first present candidate's resolved path, or `None` if none
        exist or the candidate cannot be safely resolved inside the project.
    """
    for name in names:
        candidate = directory / name
        try:
            resolved = candidate.resolve(strict=True)
        except FileNotFoundError:
            continue
        except (OSError, RuntimeError) as exc:
            logger.warning("Skipping %s candidate %s: %s", name, candidate, exc)
            return None

        if not resolved.is_relative_to(root):
            logger.warning(
                "Skipping %s symlink %s: target %s is outside the project root %s",
                name,
                candidate,
                resolved,
                root,
            )
            return None
        return resolved
    return None
