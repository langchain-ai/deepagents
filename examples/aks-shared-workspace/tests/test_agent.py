from pathlib import Path

import pytest

from agent import (
    REVIEW_ROLES,
    build_reviewer_prompt,
    build_synthesizer_prompt,
    build_workspace_backend,
)


def test_build_workspace_backend_creates_shared_routes(tmp_path: Path) -> None:
    backend = build_workspace_backend(tmp_path)

    assert (tmp_path / "workspace").is_dir()
    assert (tmp_path / "reviews").is_dir()
    assert (tmp_path / "memories").is_dir()
    assert set(backend.routes) == {"/workspace/", "/reviews/", "/memories/"}


def test_build_workspace_backend_rejects_relative_path() -> None:
    with pytest.raises(ValueError, match="absolute path"):
        build_workspace_backend("relative/workspace")


def test_cross_agent_review_handoff_via_shared_mount(tmp_path: Path) -> None:
    reviewer_backend = build_workspace_backend(tmp_path)
    synthesizer_backend = build_workspace_backend(tmp_path)

    write_result = reviewer_backend.write(
        "/reviews/review-security.md",
        "# Security Review\n\nNo issues found.\n",
    )
    assert write_result.error is None

    read_back = synthesizer_backend.read("/reviews/review-security.md")
    assert read_back.error is None
    assert read_back.file_data is not None
    raw_content = read_back.file_data["content"]
    text = "\n".join(raw_content) if isinstance(raw_content, list) else raw_content
    assert "No issues found." in text


def test_virtual_mode_blocks_path_traversal(tmp_path: Path) -> None:
    backend = build_workspace_backend(tmp_path)
    with pytest.raises(ValueError, match="Path traversal not allowed"):
        backend.read("/workspace/../../etc/passwd")


def test_build_reviewer_prompt_validates_role() -> None:
    for role in REVIEW_ROLES:
        prompt = build_reviewer_prompt(role)
        assert f"/reviews/review-{role}.md" in prompt

    with pytest.raises(ValueError, match="Unknown reviewer role"):
        build_reviewer_prompt("unknown-role")


def test_build_synthesizer_prompt_targets_final_summary() -> None:
    prompt = build_synthesizer_prompt()
    assert "/reviews/FINAL_PR_SUMMARY.md" in prompt
