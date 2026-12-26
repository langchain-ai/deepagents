"""CLI commands for skill management."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, assert_never

if TYPE_CHECKING:
    from collections.abc import Callable

    from deepagents.middleware.skills import SkillMetadata

    from deepagents_code.output import OutputFormat

from deepagents_code import theme
from deepagents_code._constants import DEFAULT_AGENT_NAME
from deepagents_code._paths import (
    PATHS,
    ensure_project_skills_dir,
    ensure_user_skills_dir,
    get_built_in_skills_dir,
    get_project_agent_skills_dir,
    get_project_claude_skills_dir,
    get_project_skills_dir,
    get_user_agent_skills_dir,
    get_user_claude_skills_dir,
    get_user_skills_dir,
)

MAX_SKILL_NAME_LENGTH = 64


def _validate_name(name: str) -> tuple[bool, str]:
    """Validate name per Agent Skills spec.

    Requirements (https://agentskills.io/specification):
    - Max 64 characters
    - Unicode lowercase alphanumeric and hyphens only
    - Cannot start or end with hyphen
    - No consecutive hyphens
    - No path traversal sequences

    Unicode lowercase alphanumeric means any character where
    `c.isalpha() and c.islower()` or `c.isdigit()` returns `True`,
    which covers accented Latin characters (e.g., `'cafe'`,
    `'uber-tool'`) and other scripts.  This matches the SDK's
    `_validate_skill_name` implementation.

    Args:
        name: The name to validate.

    Returns:
        Tuple of (is_valid, error_message). If valid, error_message is empty.
    """
    # Check for empty or whitespace-only names
    if not name or not name.strip():
        return False, "cannot be empty"

    # Check length (spec: max 64 chars)
    if len(name) > MAX_SKILL_NAME_LENGTH:
        return False, "cannot exceed 64 characters"

    # Check for path traversal sequences (dcode-specific; the SDK validates
    # against the directory name instead, but dcode accepts user input
    # directly so we need explicit path-safety checks)
    if ".." in name or "/" in name or "\\" in name:
        return False, "cannot contain path components"

    # Structural hyphen checks
    if name.startswith("-") or name.endswith("-") or "--" in name:
        return (
            False,
            "must be lowercase alphanumeric with single hyphens only",
        )

    # Character-by-character check (matches SDK's _validate_skill_name)
    for c in name:
        if c == "-":
            continue
        if (c.isalpha() and c.islower()) or c.isdigit():
            continue
        return (
            False,
            "must be lowercase alphanumeric with single hyphens only",
        )

    return True, ""


def _validate_skill_path(skill_dir: Path, base_dir: Path) -> tuple[bool, str]:
    """Validate that the resolved skill directory is within the base directory.

    Args:
        skill_dir: The skill directory path to validate
        base_dir: The base skills directory that should contain skill_dir

    Returns:
        Tuple of (is_valid, error_message). If valid, error_message is empty.
    """
    try:
        # Resolve both paths to their canonical form
        resolved_skill = skill_dir.resolve()
        resolved_base = base_dir.resolve()

        # Check if skill_dir is within base_dir
        if not resolved_skill.is_relative_to(resolved_base):
            return False, f"Skill directory must be within {base_dir}"
    except (OSError, RuntimeError) as e:
        return False, f"Invalid path: {e}"
    else:
        return True, ""


def _format_info_fields(skill: SkillMetadata) -> list[tuple[str, str]]:
    """Extract non-empty optional metadata fields for display.

    The upstream `_parse_skill_metadata` normalises empty/whitespace license
    and compatibility values to `None`, so the truthy checks below are
    sufficient.

    Args:
        skill: Skill metadata to extract display fields from.

    Returns:
        Ordered list of (label, value) tuples for non-empty fields.
            Fields appear in order: License, Compatibility, Allowed Tools,
            Metadata.
    """
    fields: list[tuple[str, str]] = []
    license_val = skill.get("license")
    if license_val:
        fields.append(("License", license_val))
    compat_val = skill.get("compatibility")
    if compat_val:
        fields.append(("Compatibility", compat_val))
    if skill.get("allowed_tools"):
        fields.append(
            ("Allowed Tools", ", ".join(str(t) for t in skill["allowed_tools"]))
        )
    meta = skill.get("metadata")
    if meta and isinstance(meta, dict):
        formatted = ", ".join(f"{k}={v}" for k, v in meta.items())
        fields.append(("Metadata", formatted))
    return fields


def _list(
    agent: str, *, project: bool = False, output_format: OutputFormat = "text"
) -> None:
    """List all available skills for the specified agent.

    Args:
        agent: Agent identifier for skills.
        project: If True, show only project skills.
            If False, show all skills (user + project).
        output_format: Output format — `'text'` (Rich) or `'json'`.
    """
    from rich.markup import escape as escape_markup

    from deepagents_code.config import Credentials, console, get_glyphs
    from deepagents_code.skills.load import list_skills

    credentials = Credentials.from_environment()
    user_skills_dir = get_user_skills_dir(agent)
    project_skills_dir = get_project_skills_dir(credentials.project_root)
    user_agent_skills_dir = get_user_agent_skills_dir()
    project_agent_skills_dir = get_project_agent_skills_dir(credentials.project_root)
    project_claude_skills_dir = get_project_claude_skills_dir(credentials.project_root)

    # If --project flag is used, only show project skills
    if project:
        if not project_skills_dir:
            if output_format == "json":
                from deepagents_code.output import write_json

                write_json("skills list", [])
                return
            console.print("[yellow]Not in a project directory.[/yellow]")
            console.print(
                "[dim]Project skills require a .git directory "
                "in the project root.[/dim]",
                style=theme.MUTED,
            )
            return

        project_dirs = (
            project_skills_dir,
            project_agent_skills_dir,
            project_claude_skills_dir,
        )
        if not any(
            path and path.is_dir() and any(path.iterdir()) for path in project_dirs
        ):
            if output_format == "json":
                from deepagents_code.output import write_json

                write_json("skills list", [])
                return
            project_skills_display = escape_markup(str(project_skills_dir))
            console.print("[yellow]No project skills found.[/yellow]")
            console.print(
                f"[dim]Project skills will be created in {project_skills_display} "
                "when you add them.[/dim]",
                style=theme.MUTED,
            )
            console.print(
                "\n[dim]Create a project skill:\n"
                "  dcode skills create my-skill --project[/dim]",
                style=theme.MUTED,
            )
            return

        skills = list_skills(
            user_skills_dir=None,
            project_skills_dir=project_skills_dir,
            user_agent_skills_dir=None,
            project_agent_skills_dir=project_agent_skills_dir,
            project_claude_skills_dir=project_claude_skills_dir,
        )

        if output_format == "json":
            from deepagents_code.output import write_json

            write_json("skills list", [dict(s) for s in skills])
            return

        console.print("\n[bold]Project Skills:[/bold]\n", style=theme.PRIMARY)
    else:
        # Load skills from all directories (including built-in)
        skills = list_skills(
            built_in_skills_dir=get_built_in_skills_dir(),
            user_skills_dir=user_skills_dir,
            project_skills_dir=project_skills_dir,
            user_agent_skills_dir=user_agent_skills_dir,
            project_agent_skills_dir=project_agent_skills_dir,
            user_claude_skills_dir=get_user_claude_skills_dir(),
            project_claude_skills_dir=project_claude_skills_dir,
        )

        if output_format == "json":
            from deepagents_code.output import write_json

            write_json("skills list", [dict(s) for s in skills])
            return

        if not skills:
            user_skills_display = escape_markup(PATHS.display(user_skills_dir))
            console.print()
            console.print("[yellow]No skills found.[/yellow]")
            console.print()
            console.print(
                "[dim]Skills are loaded from these directories "
                "(highest precedence first):\n"
                "  1. .claude/skills/                 project Claude (experimental)\n"
                "  2. ~/.claude/skills/               user Claude (experimental)\n"
                "  3. .agents/skills/                 project skills\n"
                "  4. .deepagents/skills/             project skills (alias)\n"
                "  5. ~/.agents/skills/               user skills\n"
                f"  6. {user_skills_display}   user skills (alias)\n"
                "  7. <package>/built_in_skills/      built-in skills[/dim]",
                style=theme.MUTED,
            )
            console.print(
                "\n[dim]Create your first skill:\n  dcode skills create my-skill[/dim]",
                style=theme.MUTED,
            )
            return

        console.print("\n[bold]Available Skills:[/bold]\n", style=theme.PRIMARY)

    # Group skills by source
    user_skills = [s for s in skills if s["source"] == "user"]
    project_skills_list = [s for s in skills if s["source"] == "project"]
    built_in_skills_list = [s for s in skills if s["source"] == "built-in"]
    claude_skills = [s for s in skills if s["source"] == "claude (experimental)"]

    # Show user skills
    if user_skills and not project:
        console.print("[bold cyan]User Skills:[/bold cyan]", style=theme.PRIMARY)
        bullet = get_glyphs().bullet
        for skill in user_skills:
            skill_path = Path(skill["path"])
            name = escape_markup(skill["name"])
            console.print(f"  {bullet} [bold]{name}[/bold]", style=theme.PRIMARY)
            console.print(
                f"    {escape_markup(str(skill_path.parent))}/",
                style=theme.MUTED,
            )
            console.print()
            console.print(
                f"    {escape_markup(skill['description'])}",
                style=theme.MUTED,
            )
            console.print()

    for group, label in (
        (project_skills_list, "[bold green]Project Skills:[/bold green]"),
        (claude_skills, "[bold]Claude Skills (experimental):[/bold]"),
    ):
        if not group:
            continue
        console.print(label, style=theme.PRIMARY)
        bullet = get_glyphs().bullet
        for skill in group:
            skill_path = Path(skill["path"])
            name = escape_markup(skill["name"])
            console.print(f"  {bullet} [bold]{name}[/bold]", style=theme.PRIMARY)
            console.print(
                f"    {escape_markup(str(skill_path.parent))}/",
                style=theme.MUTED,
            )
            console.print()
            console.print(
                f"    {escape_markup(skill['description'])}",
                style=theme.MUTED,
            )
            console.print()

    # Show built-in skills
    if built_in_skills_list and not project:
        if user_skills or project_skills_list or claude_skills:
            console.print()
        console.print(
            "[bold magenta]Built-in Skills:[/bold magenta]", style=theme.PRIMARY
        )
        bullet = get_glyphs().bullet
        for skill in built_in_skills_list:
            name = escape_markup(skill["name"])
            console.print(f"  {bullet} [bold]{name}[/bold]", style=theme.PRIMARY)
            console.print()
            console.print(
                f"    {escape_markup(skill['description'])}",
                style=theme.MUTED,
            )
            console.print()


def _generate_template(skill_name: str) -> str:
    """Generate a `SKILL.md` template for a new skill.

    The template follows the Agent Skills spec
    (https://agentskills.io/specification) and the skill-creator guidance:

    - Description includes "when to use" trigger information (not the body)
    - Body contains only instructions loaded after the skill triggers

    Args:
        skill_name: Name of the skill (used in frontmatter and heading).

    Returns:
        Complete `SKILL.md` content with YAML frontmatter and markdown body.
    """
    title = skill_name.title().replace("-", " ")
    description = (
        "TODO: Explain what this skill does and when to use it. "
        "Include specific triggers — scenarios, file types, or phrases "
        "that should activate this skill. Example: 'Create and edit PDF "
        "documents. Use when the user asks to merge, split, fill, or "
        "annotate PDF files.'"
    )
    return f"""---
name: {skill_name}
description: "{description}"
# (Warning: SKILL.md files exceeding 10 MB are silently skipped at load time.)
# Optional fields per Agent Skills spec:
# license: Apache-2.0
# compatibility: Designed for Deep Agents Code
# metadata:
#   author: your-org
#   version: "1.0"
# allowed-tools: Bash(git:*) Read
---

# {title}

## Overview

[TODO: 1-2 sentences explaining what this skill enables]

## Instructions

### Step 1: [First Action]
[Explain what to do first]

### Step 2: [Second Action]
[Explain what to do next]

### Step 3: [Final Action]
[Explain how to complete the task]

## Best Practices

- [Best practice 1]
- [Best practice 2]
- [Best practice 3]

## Examples

### Example 1: [Scenario Name]

**User Request:** "[Example user request]"

**Approach:**
1. [Step-by-step breakdown]
2. [Using tools and commands]
3. [Expected outcome]
"""


def _create(
    skill_name: str,
    agent: str,
    project: bool = False,
    *,
    output_format: OutputFormat = "text",
) -> None:
    """Create a new skill with a template SKILL.md file.

    Args:
        skill_name: Name of the skill to create.
        agent: Agent identifier for skills
        project: If True, create in project skills directory.
            If False, create in user skills directory.
        output_format: Output format — `'text'` (Rich) or `'json'`.

    Raises:
        SystemExit: If the skill name is invalid or the directory cannot be created.
    """
    from rich.markup import escape as escape_markup

    from deepagents_code.config import Credentials, console, get_glyphs

    # Validate skill name first (per Agent Skills spec)
    is_valid, error_msg = _validate_name(skill_name)
    if not is_valid:
        console.print(f"[bold red]Error:[/bold red] Invalid skill name: {error_msg}")
        console.print(
            "[dim]Per Agent Skills spec: names must be lowercase alphanumeric "
            "with hyphens only.\n"
            "Examples: web-research, code-review, data-analysis[/dim]",
            style=theme.MUTED,
        )
        raise SystemExit(1)

    # Determine target directory
    credentials = Credentials.from_environment()
    if project:
        if not credentials.project_root:
            console.print("[bold red]Error:[/bold red] Not in a project directory.")
            console.print(
                "[dim]Project skills require a .git directory "
                "in the project root.[/dim]",
                style=theme.MUTED,
            )
            raise SystemExit(1)
        skills_dir = ensure_project_skills_dir(credentials.project_root)
        if skills_dir is None:
            console.print(
                "[bold red]Error:[/bold red] Could not create project skills directory."
            )
            raise SystemExit(1)
    else:
        skills_dir = ensure_user_skills_dir(agent)

    skill_dir = skills_dir / skill_name

    # Validate the resolved path is within skills_dir
    is_valid_path, path_error = _validate_skill_path(skill_dir, skills_dir)
    if not is_valid_path:
        console.print(f"[bold red]Error:[/bold red] {path_error}")
        raise SystemExit(1)

    if skill_dir.exists():
        if output_format == "json":
            from deepagents_code.output import write_json

            write_json(
                "skills create",
                {
                    "name": skill_name,
                    "path": str(skill_dir),
                    "project": project,
                    "already_existed": True,
                },
            )
            return
        console.print(
            f"Skill '{skill_name}' already exists at {skill_dir}",
            style=theme.MUTED,
        )
        return

    # Create skill directory
    skill_dir.mkdir(parents=True, exist_ok=True)

    template = _generate_template(skill_name)
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(template, encoding="utf-8")

    if output_format == "json":
        from deepagents_code.output import write_json

        write_json(
            "skills create",
            {
                "name": skill_name,
                "path": str(skill_dir),
                "project": project,
            },
        )
        return

    checkmark = get_glyphs().checkmark
    skill_dir_display = escape_markup(PATHS.display(skill_dir))
    skill_md_display = escape_markup(PATHS.display(skill_md))
    skills_dir_display = escape_markup(PATHS.display(skills_dir))
    console.print(
        f"\n[bold]{checkmark} Skill '{skill_name}' created successfully![/bold]",
        style=theme.PRIMARY,
    )
    console.print(f"Location: {skill_dir_display}\n", style=theme.MUTED)
    console.print(
        "[dim]Edit the SKILL.md file to customize:\n"
        "  1. Update the description in YAML frontmatter\n"
        "  2. Fill in the instructions and examples\n"
        "  3. Add any supporting files (scripts, configs, etc.)\n"
        "\n"
        f"  nano {skill_md_display}\n"
        "\n"
        "  See examples/skills/ in the deepagents-code repo for example skills:\n"
        "   - web-research: Structured research workflow\n"
        "   - langgraph-docs: LangGraph documentation lookup\n"
        "\n"
        "   Copy an example:\n"
        f"   cp -r examples/skills/web-research {skills_dir_display}\n",
        style=theme.MUTED,
    )


def _info(
    skill_name: str,
    *,
    agent: str = DEFAULT_AGENT_NAME,
    project: bool = False,
    output_format: OutputFormat = "text",
) -> None:
    """Show detailed information about a specific skill.

    Args:
        skill_name: Name of the skill to show info for.
        agent: Agent identifier for skills.
        project: If True, only search in project skills.
            If False, search in both user and project skills.
        output_format: Output format — `'text'` (Rich) or `'json'`.

    Raises:
        SystemExit: If the skill is not found or not in a project directory.
    """
    from rich.markup import escape as escape_markup

    from deepagents_code.config import Credentials, console
    from deepagents_code.skills.load import list_skills

    credentials = Credentials.from_environment()
    user_skills_dir = get_user_skills_dir(agent)
    project_skills_dir = get_project_skills_dir(credentials.project_root)
    user_agent_skills_dir = get_user_agent_skills_dir()
    project_agent_skills_dir = get_project_agent_skills_dir(credentials.project_root)
    project_claude_skills_dir = get_project_claude_skills_dir(credentials.project_root)

    # Load skills based on --project flag
    if project:
        if not project_skills_dir:
            console.print("[bold red]Error:[/bold red] Not in a project directory.")
            raise SystemExit(1)
        skills = list_skills(
            user_skills_dir=None,
            project_skills_dir=project_skills_dir,
            user_agent_skills_dir=None,
            project_agent_skills_dir=project_agent_skills_dir,
            project_claude_skills_dir=project_claude_skills_dir,
        )
    else:
        skills = list_skills(
            built_in_skills_dir=get_built_in_skills_dir(),
            user_skills_dir=user_skills_dir,
            project_skills_dir=project_skills_dir,
            user_agent_skills_dir=user_agent_skills_dir,
            project_agent_skills_dir=project_agent_skills_dir,
            user_claude_skills_dir=get_user_claude_skills_dir(),
            project_claude_skills_dir=project_claude_skills_dir,
        )

    # Find the skill
    skill = next((s for s in skills if s["name"] == skill_name), None)

    if not skill:
        console.print(f"[bold red]Error:[/bold red] Skill '{skill_name}' not found.")
        console.print("\n[dim]Available skills:[/dim]", style=theme.MUTED)
        for s in skills:
            console.print(f"  - {s['name']}", style=theme.MUTED)
        raise SystemExit(1)

    if output_format == "json":
        from deepagents_code.output import write_json

        write_json("skills info", dict(skill))
        return

    # Read the full SKILL.md file
    skill_path = Path(skill["path"])
    skill_content = skill_path.read_text(encoding="utf-8")

    # Determine source label
    source_labels = {
        "project": ("Project Skill", "green"),
        "user": ("User Skill", "cyan"),
        "built-in": ("Built-in Skill", "magenta"),
        "claude (experimental)": ("Claude Skill (experimental)", "cyan"),
    }
    source_label, source_color = source_labels.get(skill["source"], ("Skill", "dim"))

    # Check if this project skill shadows a user skill with the same name.
    # This is a cosmetic hint — if the second list_skills() call fails
    # (e.g. permission error reading user dirs) we silently skip the warning
    # rather than crashing the entire `skills info` display.
    shadowed_user_skill = False
    if skill["source"] == "project" and not project:
        try:
            user_only = list_skills(
                user_skills_dir=user_skills_dir,
                project_skills_dir=None,
                user_agent_skills_dir=user_agent_skills_dir,
                project_agent_skills_dir=None,
            )
            shadowed_user_skill = any(s["name"] == skill_name for s in user_only)
        except Exception:  # noqa: BLE001, S110  # Shadow detection is cosmetic, safe to swallow
            pass

    console.print(
        f"\n[bold]Skill: {escape_markup(skill['name'])}[/bold] "
        f"[bold {source_color}]({source_label})[/bold {source_color}]\n",
        style=theme.PRIMARY,
    )
    if shadowed_user_skill:
        console.print(
            f"[yellow]Note: Overrides user skill '{escape_markup(skill_name)}' "
            "of the same name[/yellow]\n"
        )
    console.print(
        f"[bold]Location:[/bold] {escape_markup(str(skill_path.parent))}/\n",
        style=theme.MUTED,
    )
    console.print(
        f"[bold]Description:[/bold] {escape_markup(skill['description'])}\n",
        style=theme.MUTED,
    )

    # Show optional metadata fields
    for label, value in _format_info_fields(skill):
        console.print(
            f"[bold]{label}:[/bold] {escape_markup(value)}\n",
            style=theme.MUTED,
        )

    # List supporting files
    skill_dir = skill_path.parent
    supporting_files = [f for f in skill_dir.iterdir() if f.name != "SKILL.md"]

    if supporting_files:
        console.print("[bold]Supporting Files:[/bold]", style=theme.MUTED)
        for file in supporting_files:
            console.print(f"  - {escape_markup(file.name)}", style=theme.MUTED)
        console.print()

    # Show the full SKILL.md content
    console.print("[bold]Full SKILL.md Content:[/bold]\n", style=theme.PRIMARY)
    console.print(skill_content, style=theme.MUTED)
    console.print()


def _delete(
    skill_name: str,
    *,
    agent: str = DEFAULT_AGENT_NAME,
    project: bool = False,
    force: bool = False,
    dry_run: bool = False,
    output_format: OutputFormat = "text",
) -> None:
    """Delete a skill directory after validation and optional user confirmation.

    Validates the skill name, locates the skill in user or project directories,
    confirms the deletion with the user (unless `force` is `True`), and
    recursively removes the skill directory. If the name resolves to a Claude
    skill, neither that skill nor a shadowed copy is deleted.

    Args:
        skill_name: Name of the skill to delete.
        agent: Agent identifier for skills.
        project: If `True`, only search in project skills.

            If `False`, search in both user and project skills.
        force: If `True`, skip confirmation prompt.
        dry_run: If `True`, print what would be removed without deleting.
        output_format: Output format — `'text'` (Rich) or `'json'`.

    Raises:
        SystemExit: If the deletion fails or a safety check is violated.
    """
    from rich.markup import escape as escape_markup

    from deepagents_code.config import Credentials, console, get_glyphs
    from deepagents_code.skills.load import list_skills

    # Validate skill name first (per Agent Skills spec)
    is_valid, error_msg = _validate_name(skill_name)
    if not is_valid:
        console.print(f"[bold red]Error:[/bold red] Invalid skill name: {error_msg}")
        raise SystemExit(1)

    credentials = Credentials.from_environment()
    user_skills_dir = get_user_skills_dir(agent)
    project_skills_dir = get_project_skills_dir(credentials.project_root)
    user_agent_skills_dir = get_user_agent_skills_dir()
    project_agent_skills_dir = get_project_agent_skills_dir(credentials.project_root)
    project_claude_skills_dir = get_project_claude_skills_dir(credentials.project_root)

    # Load skills based on --project flag
    if project:
        if not project_skills_dir:
            console.print("[bold red]Error:[/bold red] Not in a project directory.")
            raise SystemExit(1)
        skills = list_skills(
            user_skills_dir=None,
            project_skills_dir=project_skills_dir,
            user_agent_skills_dir=None,
            project_agent_skills_dir=project_agent_skills_dir,
            project_claude_skills_dir=project_claude_skills_dir,
        )
    else:
        skills = list_skills(
            user_skills_dir=user_skills_dir,
            project_skills_dir=project_skills_dir,
            user_agent_skills_dir=user_agent_skills_dir,
            project_agent_skills_dir=project_agent_skills_dir,
            user_claude_skills_dir=get_user_claude_skills_dir(),
            project_claude_skills_dir=project_claude_skills_dir,
        )

    # Find the skill
    skill = next((s for s in skills if s["name"] == skill_name), None)

    if not skill:
        console.print(f"[bold red]Error:[/bold red] Skill '{skill_name}' not found.")
        console.print("\n[dim]Available skills:[/dim]", style=theme.MUTED)
        for s in skills:
            source_tag = "[project]" if s["source"] == "project" else "[user]"
            console.print(f"  - {s['name']} {source_tag}", style=theme.MUTED)
        raise SystemExit(1)

    skill_path = Path(skill["path"])
    skill_dir = skill_path.parent

    if skill["source"] == "claude (experimental)":
        console.print(
            "[bold red]Error:[/bold red] Cannot delete Claude skill "
            f"'{escape_markup(skill_name)}' at {escape_markup(str(skill_dir))}."
        )
        raise SystemExit(1)

    # Validate the path is safe to delete
    base_dir = project_skills_dir if skill["source"] == "project" else user_skills_dir
    if not base_dir:
        console.print(
            "[bold red]Error:[/bold red] Cannot determine base skills directory. "
            "Refusing to delete."
        )
        raise SystemExit(1)
    is_valid_path, path_error = _validate_skill_path(skill_dir, base_dir)
    if not is_valid_path:
        console.print(f"[bold red]Error:[/bold red] {path_error}")
        raise SystemExit(1)

    if dry_run:
        if output_format == "json":
            from deepagents_code.output import write_json

            write_json(
                "skills delete",
                {
                    "name": skill_name,
                    "path": str(skill_dir),
                    "dry_run": True,
                },
            )
            return
        console.print(
            f"Would delete skill '{skill_name}' at {skill_dir}",
        )
        console.print("No changes made.", style=theme.MUTED)
        return

    # Display confirmation summary (text mode only)
    if output_format != "json":
        source_label = "Project Skill" if skill["source"] == "project" else "User Skill"
        source_color = "green" if skill["source"] == "project" else "cyan"

        # Count files for the confirmation summary (display-only; a permission
        # error in a subdirectory should not abort the entire delete flow).
        try:
            file_count = sum(1 for f in skill_dir.rglob("*") if f.is_file())
        except OSError:
            file_count = -1

        console.print(
            f"\n[bold]Skill:[/bold] {escape_markup(skill_name)}"
            f" [bold {source_color}]({source_label})[/bold {source_color}]",
            style=theme.PRIMARY,
        )
        console.print(
            f"[bold]Location:[/bold] {escape_markup(str(skill_dir))}/",
            style=theme.MUTED,
        )
        if file_count >= 0:
            console.print(
                f"[bold]Files:[/bold] {file_count} file(s) will be deleted\n",
                style=theme.MUTED,
            )
        else:
            console.print(
                "[bold]Files:[/bold] (unable to count files)\n",
                style=theme.MUTED,
            )

    # Confirmation (skip in JSON mode — no interactive prompt)
    if not force and output_format != "json":
        console.print(
            "[yellow]Are you sure you want to delete this skill? (y/N)[/yellow] ",
            end="",
        )
        try:
            response = input().strip().lower()
        except EOFError, KeyboardInterrupt:
            console.print("\n[dim]Cancelled.[/dim]")
            return

        if response not in {"y", "yes"}:
            console.print("[dim]Cancelled.[/dim]")
            return

    # Re-validate immediately before deletion to narrow the TOCTOU window
    # (the user may have paused at the confirmation prompt).
    if skill_dir.is_symlink():
        console.print(
            "[bold red]Error:[/bold red] Skill directory is a symlink. "
            "Refusing to delete for safety."
        )
        raise SystemExit(1)

    is_valid_path, path_error = _validate_skill_path(skill_dir, base_dir)
    if not is_valid_path:
        console.print(f"[bold red]Error:[/bold red] {path_error}")
        raise SystemExit(1)

    # Delete the skill directory
    try:
        shutil.rmtree(skill_dir)
    except OSError as e:
        console.print(
            f"[bold red]Error:[/bold red] Failed to fully delete skill: {e}\n"
            f"[yellow]Warning:[/yellow] Some files may have been partially removed.\n"
            f"Please inspect: {skill_dir}/"
        )
        raise SystemExit(1) from e

    if output_format == "json":
        from deepagents_code.output import write_json

        write_json(
            "skills delete",
            {
                "name": skill_name,
                "path": str(skill_dir),
                "deleted": True,
            },
        )
        return

    checkmark = get_glyphs().checkmark
    console.print(
        f"{checkmark} Skill '{skill_name}' deleted successfully!",
        style=theme.PRIMARY,
    )


def _trust(args: argparse.Namespace) -> None:
    """Handle `skills trust list|revoke|clear`.

    Args:
        args: Parsed arguments with a `trust_command` attribute.

    Raises:
        SystemExit: If the trust store cannot be read, or trust entries cannot
            be revoked or cleared.
    """
    from rich.markup import escape

    from deepagents_code.config import console, get_glyphs
    from deepagents_code.skills.trust import (
        RevokeResult,
        clear_trusted_skill_dirs,
        list_trusted_skill_dir_entries,
        revoke_skill_dir_trust,
    )

    command = getattr(args, "trust_command", None)
    output_format = getattr(args, "output_format", "text")
    checkmark = get_glyphs().checkmark

    if command in {"list", "ls"}:
        # Read strictly so an unreadable store surfaces as an error instead of
        # falsely reporting "No trusted skill directories" — the whole point of
        # the audit command is to show what is trusted so it can be revoked.
        try:
            entries = list_trusted_skill_dir_entries(strict=True)
        except (OSError, ValueError) as exc:
            console.print(
                f"[bold red]Error:[/bold red] Could not read the skill trust "
                f"store: {escape(str(exc))}"
            )
            raise SystemExit(1) from exc
        if output_format == "json":
            from deepagents_code.output import write_json

            write_json(
                "skills trust list",
                [
                    {"dir": path, "trusted_at": trusted_at}
                    for path, trusted_at in entries
                ],
            )
            return
        if not entries:
            console.print()
            console.print("[yellow]No trusted skill directories.[/yellow]")
            console.print(
                "[dim]Directories are trusted when you approve a skill that "
                "resolves outside the standard skill roots.[/dim]",
                style=theme.MUTED,
            )
            console.print()
            return
        console.print(
            "\n[bold]Trusted skill directories:[/bold]\n", style=theme.PRIMARY
        )
        for path, trusted_at in entries:
            console.print(f"  {escape(str(path))}")
            if trusted_at:
                console.print(
                    f"    [dim]trusted {escape(trusted_at)}[/dim]", style=theme.MUTED
                )
        console.print()
    elif command == "revoke":
        target = args.dir
        result = revoke_skill_dir_trust(target)
        # An I/O/read failure is a hard error regardless of output format
        # (matching `list`): print red and exit non-zero without emitting a
        # success envelope a script might misread.
        if result is RevokeResult.ERROR:
            console.print(
                "[bold red]Error:[/bold red] Could not revoke trust for: "
                f"{escape(str(target))}"
            )
            raise SystemExit(1)
        if output_format == "json":
            from deepagents_code.output import write_json

            write_json(
                "skills trust revoke",
                {"dir": str(target), "result": result.value},
            )
            return
        # `ERROR` was handled above (early exit), so only `REMOVED`/`NOT_FOUND`
        # remain. Match exhaustively with `assert_never` so adding a future
        # `RevokeResult` member is a static error here rather than a silent
        # success that prints nothing yet exits 0.
        match result:
            case RevokeResult.REMOVED:
                console.print(
                    f"{checkmark} Revoked trust for: {escape(str(target))}",
                    style=theme.PRIMARY,
                )
            case RevokeResult.NOT_FOUND:
                # Report honestly, not a false success.
                console.print(
                    f"[yellow]No trust entry found for:[/yellow] {escape(str(target))}"
                )
            case _:  # pragma: no cover - exhaustiveness guard
                assert_never(result)
    elif command == "clear":
        if not clear_trusted_skill_dirs():
            console.print(
                "[bold red]Error:[/bold red] Could not clear trusted directories."
            )
            raise SystemExit(1)
        if output_format == "json":
            from deepagents_code.output import write_json

            write_json("skills trust clear", {"cleared": True})
            return
        console.print(
            f"{checkmark} Cleared all trusted skill directories.",
            style=theme.PRIMARY,
        )
    else:
        from deepagents_code.ui import show_skills_trust_help

        show_skills_trust_help()


def setup_skills_parser(
    subparsers: Any,  # noqa: ANN401  # argparse subparsers uses dynamic typing
    *,
    make_help_action: Callable[[Callable[[], None]], type[argparse.Action]],
    add_output_args: Callable[[argparse.ArgumentParser], None] | None = None,
) -> argparse.ArgumentParser:
    """Setup the skills subcommand parser with all its subcommands.

    Each subcommand gets a dedicated help screen so that
    `deepagents skills -h` shows skills-specific help, not the
    global help.

    Args:
        subparsers: The parent subparsers object to add the skills parser to.
        make_help_action: Factory that accepts a zero-argument help
            callable and returns an argparse Action class wired to it.
        add_output_args: Optional hook to add a shared `--json` flag.

    Returns:
        The skills subparser for argument handling.
    """

    # Lazy wrapper: defers ui import until the help action fires.
    def _lazy_help(fn_name: str) -> Callable[[], None]:
        def _show() -> None:
            from deepagents_code import ui

            getattr(ui, fn_name)()

        return _show

    def help_parent(help_fn: Callable[[], None]) -> list[argparse.ArgumentParser]:
        parent = argparse.ArgumentParser(add_help=False)
        parent.add_argument("-h", "--help", action=make_help_action(help_fn))
        return [parent]

    skills_parser = subparsers.add_parser(
        "skills",
        help="Manage agent skills",
        description="Manage agent skills - list, create, view, and delete skills.",
        add_help=False,
        parents=help_parent(_lazy_help("show_skills_help")),
    )
    if add_output_args is not None:
        add_output_args(skills_parser)
    skills_subparsers = skills_parser.add_subparsers(
        dest="skills_command", help="Skills command"
    )

    # Skills list
    list_parser = skills_subparsers.add_parser(
        "list",
        aliases=["ls"],
        help="List all available skills",
        description=(
            "List skills from all four skill directories "
            "(user, user alias, project, project alias)."
        ),
        add_help=False,
        parents=help_parent(_lazy_help("show_skills_list_help")),
    )
    if add_output_args is not None:
        add_output_args(list_parser)
    list_parser.add_argument(
        "--agent",
        default=DEFAULT_AGENT_NAME,
        help="Agent identifier for skills (default: %(default)s)",
    )
    list_parser.add_argument(
        "--project",
        action="store_true",
        help="Show only project-level skills",
    )

    # Skills create
    create_parser = skills_subparsers.add_parser(
        "create",
        help="Create a new skill",
        description=(
            "Create a new skill with a template SKILL.md file. "
            "By default, skills are created in "
            f"{PATHS.display(PATHS.profile.agent_skills_dir('<agent>'))}. "
            "Use --project to create in the project's "
            ".deepagents/skills/ directory."
        ),
        add_help=False,
        parents=help_parent(_lazy_help("show_skills_create_help")),
    )
    if add_output_args is not None:
        add_output_args(create_parser)
    create_parser.add_argument(
        "name",
        help="Name of the skill to create (e.g., web-research)",
    )
    create_parser.add_argument(
        "--agent",
        default=DEFAULT_AGENT_NAME,
        help="Agent identifier for skills (default: %(default)s)",
    )
    create_parser.add_argument(
        "--project",
        action="store_true",
        help="Create skill in project directory instead of user directory",
    )

    # Skills info
    info_parser = skills_subparsers.add_parser(
        "info",
        help="Show detailed information about a skill",
        description="Show detailed information about a specific skill",
        add_help=False,
        parents=help_parent(_lazy_help("show_skills_info_help")),
    )
    if add_output_args is not None:
        add_output_args(info_parser)
    info_parser.add_argument("name", help="Name of the skill to show info for")
    info_parser.add_argument(
        "--agent",
        default=DEFAULT_AGENT_NAME,
        help="Agent identifier for skills (default: %(default)s)",
    )
    info_parser.add_argument(
        "--project",
        action="store_true",
        help="Search only in project skills",
    )

    # Skills delete
    delete_parser = skills_subparsers.add_parser(
        "delete",
        help="Delete a skill",
        description="Delete a skill directory and all its contents",
        add_help=False,
        parents=help_parent(_lazy_help("show_skills_delete_help")),
    )
    if add_output_args is not None:
        add_output_args(delete_parser)
    delete_parser.add_argument("name", help="Name of the skill to delete")
    delete_parser.add_argument(
        "--agent",
        default=DEFAULT_AGENT_NAME,
        help="Agent identifier for skills (default: %(default)s)",
    )
    delete_parser.add_argument(
        "--project",
        action="store_true",
        help="Search only in project skills",
    )
    delete_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Skip confirmation prompt",
    )
    delete_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would happen without making changes",
    )

    # Skills trust — manage directories approved to be read outside the
    # standard skill roots (the persistent counterpart to the in-TUI prompt).
    trust_parser = skills_subparsers.add_parser(
        "trust",
        help="Manage trusted skill directories",
        description=(
            "List, revoke, or clear skill directories that have been trusted "
            "to be read even though they resolve outside the standard skill "
            "roots (for example, symlink targets approved at invocation time)."
        ),
        add_help=False,
        parents=help_parent(_lazy_help("show_skills_trust_help")),
    )
    if add_output_args is not None:
        add_output_args(trust_parser)
    trust_subparsers = trust_parser.add_subparsers(
        dest="trust_command", help="Trust command"
    )
    trust_list_parser = trust_subparsers.add_parser(
        "list",
        aliases=["ls"],
        help="List trusted skill directories",
    )
    if add_output_args is not None:
        add_output_args(trust_list_parser)
    revoke_parser = trust_subparsers.add_parser(
        "revoke",
        help="Revoke trust for a directory",
    )
    revoke_parser.add_argument("dir", help="Directory path to revoke")
    if add_output_args is not None:
        add_output_args(revoke_parser)
    clear_parser = trust_subparsers.add_parser(
        "clear",
        help="Remove all trusted skill directories",
    )
    if add_output_args is not None:
        add_output_args(clear_parser)
    return skills_parser


def execute_skills_command(args: argparse.Namespace) -> None:
    """Execute skills subcommands based on parsed arguments.

    Args:
        args: Parsed command line arguments with skills_command attribute

    Raises:
        SystemExit: If the agent name is invalid.
    """
    from deepagents_code.config import console

    # The `trust` subcommand manages directory paths, not agent-scoped skills,
    # so it has no `--agent` and is dispatched before agent validation.
    if args.skills_command == "trust":
        _trust(args)
        return

    # validate agent argument
    if getattr(args, "agent", None):
        is_valid, error_msg = _validate_name(args.agent)
        if not is_valid:
            console.print(
                f"[bold red]Error:[/bold red] Invalid agent name: {error_msg}"
            )
            console.print(
                "[dim]Agent names must only contain letters, numbers, "
                "hyphens, and underscores.[/dim]",
                style=theme.MUTED,
            )
            raise SystemExit(1)

    output_format = getattr(args, "output_format", "text")

    # "ls" is an argparse alias for "list" — argparse stores the alias
    # as-is in the namespace, so we must match both values.
    if args.skills_command in {"list", "ls"}:
        _list(agent=args.agent, project=args.project, output_format=output_format)
    elif args.skills_command == "create":
        _create(
            args.name,
            agent=args.agent,
            project=args.project,
            output_format=output_format,
        )
    elif args.skills_command == "info":
        _info(
            args.name,
            agent=args.agent,
            project=args.project,
            output_format=output_format,
        )
    elif args.skills_command == "delete":
        _delete(
            args.name,
            agent=args.agent,
            project=args.project,
            force=args.force,
            dry_run=args.dry_run,
            output_format=output_format,
        )
    else:
        # No subcommand provided, show skills help screen
        from deepagents_code.ui import show_skills_help

        show_skills_help()


__all__ = [
    "execute_skills_command",
    "setup_skills_parser",
]
