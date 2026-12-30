"""End-to-end coverage for pytest options forwarded by the trial CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

from deepagents_evals import cli

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_pytest_filter_runs_selected_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    test_file = tmp_path / "test_selection.py"
    test_file.write_text(
        "def test_kept():\n    pass\n\ndef test_excluded():\n    raise AssertionError('deselected case ran')\n",
        encoding="utf-8",
    )
    (tmp_path / "conftest.py").write_text(
        "def pytest_addoption(parser):\n    parser.addoption('--model')\n", encoding="utf-8"
    )
    monkeypatch.setenv("LANGSMITH_TEST_SUITE", "")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.delenv("PYTEST_ADDOPTS", raising=False)
    run = subprocess.run

    def run_installed_pytest(
        cmd: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[bytes]:
        # Run only the offline fixture, keeping the caller's pytest options.
        pytest_args = cmd[cmd.index("tests/evals") + 1 :]
        return run(
            [sys.executable, "-m", "pytest", str(test_file), *pytest_args],
            cwd=cwd,
            env=env,
            check=check,
            timeout=60,
        )

    monkeypatch.setattr(subprocess, "run", run_installed_pytest)
    rc = cli.main(
        [
            "trials",
            "--model",
            "offline",
            "--trials",
            "1",
            "--out-dir",
            str(tmp_path),
            "--",
            "-k",
            "test_kept",
            "-p",
            "tests.evals.pytest_reporter",
            "-p",
            "pytest_socket",
            "--disable-socket",
        ]
    )
    assert rc == cli.EXIT_OK
    report = json.loads((tmp_path / "evals_report_trial_001.json").read_text(encoding="utf-8"))
    assert (report["passed"], report["failed"], report["total"]) == (1, 0, 1)
