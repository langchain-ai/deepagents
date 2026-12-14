"""Multi-agent PR review fleet sharing a mounted Azure Files RWX workspace on AKS.

Demonstrates routing persistent project and review paths through ``CompositeBackend``
to a mounted ``ReadWriteMany`` (RWX) NFS volume while keeping internal Deep Agents
state ephemeral in ``StateBackend``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from deepagents import create_deep_agent
from deepagents.backends import CompositeBackend, FilesystemBackend, StateBackend

REVIEW_ROLES: dict[str, str] = {
    "security": "Audit `/workspace/` for injection risks, unsafe HTML rendering, and secret exposure.",
    "auth": "Audit `/workspace/` for authentication, authorization, and session-handling regressions.",
    "performance": "Audit `/workspace/` for N+1 queries, blocking I/O, and hot-loop inefficiencies.",
    "tests": "Audit `/workspace/` for missing edge-case coverage and fragile test assertions.",
}


def build_workspace_backend(mount_root: str | Path) -> CompositeBackend:
    """Create a hybrid CompositeBackend backed by a mounted RWX persistent volume.

    Routes ``/workspace/``, ``/reviews/``, and ``/memories/`` to subdirectories on
    the mounted RWX PVC with ``virtual_mode=True`` while keeping internal Deep
    Agents artifacts (such as ``/large_tool_results/`` and ``/conversation_history/``)
    ephemeral in ``StateBackend``.

    Args:
        mount_root: Absolute mount path of the shared persistent volume (for example,
            ``/mnt/azurefiles``).

    Returns:
        Configured ``CompositeBackend`` routing shared paths to ``FilesystemBackend``.

    Raises:
        ValueError: If ``mount_root`` is empty or not an absolute path.
    """
    root = Path(mount_root)
    if not str(mount_root).strip() or not root.is_absolute():
        msg = f"mount_root must be an absolute path, got {mount_root!r}"
        raise ValueError(msg)

    workspace_dir = root / "workspace"
    reviews_dir = root / "reviews"
    memories_dir = root / "memories"
    for directory in (workspace_dir, reviews_dir, memories_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return CompositeBackend(
        default=StateBackend(),
        routes={
            "/workspace/": FilesystemBackend(root_dir=str(workspace_dir), virtual_mode=True),
            "/reviews/": FilesystemBackend(root_dir=str(reviews_dir), virtual_mode=True),
            "/memories/": FilesystemBackend(root_dir=str(memories_dir), virtual_mode=True),
        },
    )


def build_reviewer_prompt(role: str) -> str:
    """Return the system prompt for a specialist PR reviewer role.

    Args:
        role: Specialist role key defined in ``REVIEW_ROLES``.

    Returns:
        System prompt instructing the agent where to read code and save findings.

    Raises:
        ValueError: If ``role`` is not in ``REVIEW_ROLES``.
    """
    if role not in REVIEW_ROLES:
        valid = ", ".join(sorted(REVIEW_ROLES))
        msg = f"Unknown reviewer role {role!r}; choose from: {valid}"
        raise ValueError(msg)

    focus = REVIEW_ROLES[role]
    return (
        f"You are the {role} specialist on a parallel PR review fleet.\n"
        f"Focus: {focus}\n"
        "Inspect source files under `/workspace/` using filesystem search tools.\n"
        f"Write a concise Markdown report to `/reviews/review-{role}.md`."
    )


def build_synthesizer_prompt() -> str:
    """Return the system prompt for the lead PR synthesizer agent.

    Returns:
        System prompt instructing the lead agent to merge specialist reports.
    """
    return (
        "You are the lead PR review synthesizer.\n"
        "List and read every `review-*.md` file under `/reviews/`.\n"
        "Compile a deduplicated, prioritized summary at `/reviews/FINAL_PR_SUMMARY.md`."
    )


def create_fleet_agent(
    *,
    mode: str,
    mount_root: str | Path,
    role: str | None = None,
    model: str | None = None,
) -> Any:
    """Create a Deep Agent configured for either specialist review or synthesis.

    Args:
        mode: Execution mode, either ``"reviewer"`` or ``"synthesizer"``.
        mount_root: Absolute mount path of the shared RWX persistent volume.
        role: Specialist role name (required when ``mode == "reviewer"``).
        model: Optional model identifier overriding ``DEEPAGENTS_MODEL``.

    Returns:
        Compiled Deep Agent graph ready for invocation.

    Raises:
        ValueError: If ``mode`` is invalid or ``role`` is missing for reviewer mode.
    """
    if mode == "reviewer":
        if not role:
            msg = "role is required when mode is 'reviewer'"
            raise ValueError(msg)
        system_prompt = build_reviewer_prompt(role)
    elif mode == "synthesizer":
        system_prompt = build_synthesizer_prompt()
    else:
        msg = f"Unsupported mode {mode!r}; expected 'reviewer' or 'synthesizer'"
        raise ValueError(msg)

    backend = build_workspace_backend(mount_root)
    kwargs: dict[str, Any] = {"backend": backend, "system_prompt": system_prompt}
    resolved_model = model or os.environ.get("DEEPAGENTS_MODEL")
    if resolved_model:
        kwargs["model"] = resolved_model
    return create_deep_agent(**kwargs)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the AKS shared-workspace Deep Agent."""
    parser = argparse.ArgumentParser(
        description="Run a Deep Agent reviewer or synthesizer against a shared RWX PVC.",
    )
    parser.add_argument(
        "--mode",
        choices=("reviewer", "synthesizer"),
        required=True,
        help="Run a specialist reviewer pod or the lead synthesizer pod.",
    )
    parser.add_argument(
        "--role",
        choices=sorted(REVIEW_ROLES),
        help="Specialist review role (required when --mode=reviewer).",
    )
    parser.add_argument(
        "--mount-root",
        default=os.environ.get("WORKSPACE_MOUNT_ROOT", "/mnt/azurefiles"),
        help="Absolute path where the shared RWX volume is mounted.",
    )
    parser.add_argument(
        "--prompt",
        default="Complete your assigned review task and write your Markdown output.",
        help="User instruction passed to the Deep Agent.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the requested Deep Agent mode against the mounted shared workspace."""
    args = parse_args()
    agent = create_fleet_agent(
        mode=args.mode,
        mount_root=args.mount_root,
        role=args.role,
    )
    result = agent.invoke({"messages": [{"role": "user", "content": args.prompt}]})
    final_message = result["messages"][-1]
    print(getattr(final_message, "content", str(final_message)))


if __name__ == "__main__":
    main()
