"""Unit tests for project instruction and skill discovery."""

from collections.abc import Callable
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.graph import create_deep_agent
from deepagents.project_discovery import find_instruction_files, find_skill_sources
from tests.unit_tests.chat_model import GenericFakeChatModel

Finder = Callable[[str | Path], list[Path]]


def _make_git_repository(root: Path) -> Path:
    """Mark `root` as a Git repository root and return it."""
    (root / ".git").mkdir()
    return root


def _write(path: Path, content: str) -> Path:
    """Write `content` to `path`, creating parents, and return `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _skill(name: str) -> str:
    """Create `SKILL.md` content for a skill named `name`."""
    return f"---\nname: {name}\ndescription: The {name} skill.\n---\n\nInstructions for {name}.\n"


def test_instruction_files_from_repository_root_to_nested_directory(tmp_path: Path) -> None:
    """Every directory on the path contributes its file, root first."""
    repo = _make_git_repository(tmp_path.resolve())
    root_instructions = _write(repo / "AGENTS.md", "Root instructions.")
    package_instructions = _write(repo / "packages" / "AGENTS.md", "Package instructions.")
    nested_instructions = _write(repo / "packages" / "web" / "AGENTS.md", "Web instructions.")

    files = find_instruction_files(repo / "packages" / "web")

    assert files == [root_instructions, package_instructions, nested_instructions]


def test_claude_md_is_used_when_agents_md_is_absent(tmp_path: Path) -> None:
    """A directory falls back to `CLAUDE.md`, and `AGENTS.md` wins when both exist."""
    repo = _make_git_repository(tmp_path.resolve())
    root_claude = _write(repo / "CLAUDE.md", "Root Claude instructions.")
    nested = repo / "service"
    nested_agents = _write(nested / "AGENTS.md", "Service instructions.")
    _write(nested / "CLAUDE.md", "Service Claude instructions.")

    files = find_instruction_files(nested)

    assert files == [root_claude, nested_agents]


def test_agents_md_that_is_not_a_readable_file_is_skipped(tmp_path: Path) -> None:
    """A directory named `AGENTS.md` cannot be read as a file, so `CLAUDE.md` wins."""
    repo = _make_git_repository(tmp_path.resolve())
    (repo / "AGENTS.md").mkdir()
    root_claude = _write(repo / "CLAUDE.md", "Fallback instructions.")

    files = find_instruction_files(repo)

    assert files == [root_claude]


def test_directory_outside_git_repository_scans_only_project_dir(tmp_path: Path) -> None:
    """Without a repository, only `project_dir` itself is scanned."""
    outer = tmp_path.resolve()
    _write(outer / "AGENTS.md", "Outer instructions.")
    _write(outer / ".agents" / "skills" / "outer-skill" / "SKILL.md", _skill("outer-skill"))
    project = outer / "workspace"
    project_instructions = _write(project / "AGENTS.md", "Workspace instructions.")

    assert find_instruction_files(project) == [project_instructions]
    assert find_skill_sources(project) == []


@pytest.mark.parametrize("finder", [find_instruction_files, find_skill_sources])
def test_missing_or_non_directory_project_dir_raises(tmp_path: Path, finder: Finder) -> None:
    """A missing path or a file path is rejected."""
    file_path = _write(tmp_path / "not-a-directory", "content")

    with pytest.raises(ValueError, match="project_dir must be an existing directory"):
        finder(tmp_path / "missing")
    with pytest.raises(ValueError, match="project_dir must be an existing directory"):
        finder(file_path)


def test_skill_sources_follow_the_directory_chain(tmp_path: Path) -> None:
    """Both Agent Skills folders are found in each directory, root first."""
    repo = _make_git_repository(tmp_path.resolve())
    root_agents = repo / ".agents" / "skills"
    root_claude = repo / ".claude" / "skills"
    nested_agents = repo / "packages" / "web" / ".agents" / "skills"
    for folder in (root_agents, root_claude, nested_agents):
        folder.mkdir(parents=True)

    sources = find_skill_sources(repo / "packages" / "web")

    assert sources == [root_agents, root_claude, nested_agents]


def test_create_deep_agent_loads_discovered_instructions_and_skills(tmp_path: Path) -> None:
    """`create_deep_agent(project_dir=...)` injects discovered memory and skills."""
    repo = _make_git_repository(tmp_path.resolve())
    _write(repo / "AGENTS.md", "ROOT-INSTRUCTION")
    nested = repo / "packages" / "web"
    _write(nested / "CLAUDE.md", "NESTED-INSTRUCTION")
    _write(repo / ".claude" / "skills" / "root-skill" / "SKILL.md", _skill("root-skill"))
    _write(nested / ".agents" / "skills" / "web-skill" / "SKILL.md", _skill("web-skill"))

    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    backend = FilesystemBackend(root_dir=str(repo), virtual_mode=False)
    agent = create_deep_agent(model=model, backend=backend, project_dir=nested)

    agent.invoke({"messages": [HumanMessage(content="hi")]})

    system_prompt = model.call_history[0]["messages"][0].text
    assert str(repo / "AGENTS.md") in system_prompt
    assert str(nested / "CLAUDE.md") in system_prompt
    assert "ROOT-INSTRUCTION" in system_prompt
    assert "NESTED-INSTRUCTION" in system_prompt
    assert system_prompt.index("ROOT-INSTRUCTION") < system_prompt.index("NESTED-INSTRUCTION")
    assert "Skills System" in system_prompt
    assert "root-skill" in system_prompt
    assert "web-skill" in system_prompt


def test_create_deep_agent_without_project_dir_ignores_project_files(tmp_path: Path) -> None:
    """Discovery stays opt-in: project files are not loaded without `project_dir`."""
    repo = _make_git_repository(tmp_path.resolve())
    _write(repo / "AGENTS.md", "ROOT-INSTRUCTION")
    _write(repo / ".agents" / "skills" / "root-skill" / "SKILL.md", _skill("root-skill"))

    model = GenericFakeChatModel(messages=iter([AIMessage(content="ok")]))
    backend = FilesystemBackend(root_dir=str(repo), virtual_mode=False)
    agent = create_deep_agent(model=model, backend=backend)

    agent.invoke({"messages": [HumanMessage(content="hi")]})

    prompt_text = "\n".join(message.text for message in model.call_history[0]["messages"])
    assert "ROOT-INSTRUCTION" not in prompt_text
    assert "root-skill" not in prompt_text
