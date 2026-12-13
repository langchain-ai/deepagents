"""Standalone cleanup preflight prototype for synthetic paths."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import PurePosixPath


def dispatch_cleanup(
    targets: tuple[PurePosixPath, ...],
    protected_roots: tuple[PurePosixPath, ...],
    launch: Callable[[PurePosixPath], None],
) -> None:
    """Send synthetic targets to the injected callback after validation."""
    if not all(_is_unambiguous(path) for path in (*protected_roots, *targets)) or any(
        target.is_relative_to(root) or root.is_relative_to(target)
        for target in targets
        for root in protected_roots
    ):
        msg = "Cleanup batch refused"
        raise ValueError(msg)
    for target in targets:
        launch(target)


def _is_unambiguous(path: PurePosixPath) -> bool:
    return path.anchor == "/" and ".." not in path.parts
