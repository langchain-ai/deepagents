"""Discover a project's instruction files and skill folders.

These helpers implement the opt-in discovery behind
`create_deep_agent(project_dir=...)`. They return paths only;
[`MemoryMiddleware`][deepagents.middleware.memory.MemoryMiddleware] and
[`SkillsMiddleware`][deepagents.middleware.skills.SkillsMiddleware] keep
ownership of reading, parsing, and injecting the content.

Discovery is opt-in because a cloned repository can contain instructions the
user never reviewed, which makes automatic loading a prompt-injection surface.
"""

from pathlib import Path

_INSTRUCTION_FILENAMES = ("AGENTS.md", "CLAUDE.md")
_SKILL_DIRECTORIES = ((".agents", "skills"), (".claude", "skills"))


def find_instruction_files(project_dir: str | Path) -> list[Path]:
    """Find instruction files from the repository root down to `project_dir`.

    Every directory on the way contributes its `AGENTS.md`, or its `CLAUDE.md`
    when no usable `AGENTS.md` is present. Directories without either file are
    skipped. Outside a Git repository only `project_dir` itself is scanned; the
    user's home directory is never added implicitly.

    Args:
        project_dir: Directory to scan, usually the project's working directory.

    Returns:
        Absolute paths ordered from the repository root down to
        `project_dir`, so the most specific file appears last.

    Raises:
        ValueError: If `project_dir` is missing or is not a directory.
    """
    directory = _validated_project_dir(project_dir)
    files: list[Path] = []
    for folder in _project_directories(directory):
        instruction = _first_readable_instruction(folder)
        if instruction is not None:
            files.append(instruction)
    return files


def find_skill_sources(project_dir: str | Path) -> list[Path]:
    """Find Agent Skills folders from the repository root down to `project_dir`.

    Every directory on the way contributes its existing `.agents/skills` and
    `.claude/skills` folders, in that order. Outside a Git repository only
    `project_dir` itself is scanned; the user's home directory is never added
    implicitly.

    Args:
        project_dir: Directory to scan, usually the project's working directory.

    Returns:
        Absolute paths to existing skill folders, ordered from the repository
        root down to `project_dir`, and within a directory from
        `.agents/skills` to `.claude/skills`.

    Raises:
        ValueError: If `project_dir` is missing or is not a directory.
    """
    directory = _validated_project_dir(project_dir)
    sources: list[Path] = []
    for folder in _project_directories(directory):
        for relative in _SKILL_DIRECTORIES:
            candidate = folder.joinpath(*relative)
            if candidate.is_dir():
                sources.append(candidate)
    return sources


def _validated_project_dir(project_dir: str | Path) -> Path:
    """Resolve `project_dir`, raising when it is not a directory."""
    directory = Path(project_dir).expanduser()
    if not directory.is_dir():
        msg = f"project_dir must be an existing directory: {directory}"
        raise ValueError(msg)
    return directory.resolve()


def _project_directories(project_dir: Path) -> list[Path]:
    """Directories from the repository root down to `project_dir`, root first."""
    root = _repository_root(project_dir)
    if root is None or root == project_dir:
        return [project_dir]
    directories = [project_dir]
    for parent in project_dir.parents:
        directories.append(parent)
        if parent == root:
            directories.reverse()
            return directories
    return [project_dir]


def _repository_root(directory: Path) -> Path | None:
    """Nearest ancestor of `directory` that holds a `.git` entry, if any."""
    for candidate in (directory, *directory.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _first_readable_instruction(folder: Path) -> Path | None:
    """First readable instruction file in `folder`, preferring `AGENTS.md`."""
    for name in _INSTRUCTION_FILENAMES:
        candidate = folder / name
        if _is_readable_file(candidate):
            return candidate
    return None


def _is_readable_file(path: Path) -> bool:
    """Whether `path` is a regular file this process can open for reading."""
    if not path.is_file():
        return False
    try:
        with path.open("rb"):
            return True
    except OSError:
        return False
