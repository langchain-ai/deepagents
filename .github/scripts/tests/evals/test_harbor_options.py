"""Tests for the `extra_options` parser of the Harbor workflow.

Import-by-path, stdlib + pytest only, so it runs under CI's
`pytest .github/scripts/tests` (see `.github/workflows/ci.yml`).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "evals" / "harbor_options.py"


@pytest.fixture(scope="module")
def mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location("gha_harbor_options", SCRIPT)
    if spec is None or spec.loader is None:
        msg = f"Could not load module spec for {SCRIPT}"
        raise AssertionError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_empty_gives_defaults(mod: ModuleType) -> None:
    assert mod.parse_options("  ") == {
        "override_storage_mb": "0",
        "disable_verification": "false",
        "langsmith_dataset": "",
    }


def test_all_options(mod: ModuleType) -> None:
    text = (
        "override_storage_mb=65536  disable_verification=True\nlangsmith_dataset=my-ds"
    )
    assert mod.parse_options(text) == {
        "override_storage_mb": "65536",
        "disable_verification": "true",
        "langsmith_dataset": "my-ds",
    }


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("force_build=true", "unknown option"),
        ("override_storage_mb", "expected key=value"),
        ("override_storage_mb=64GB", "whole number"),
        ("disable_verification=yes", "true or false"),
        ("langsmith_dataset=", "needs a value"),
        ("langsmith_dataset=a langsmith_dataset=b", "more than once"),
    ],
)
def test_rejects_bad_options(mod: ModuleType, text: str, error: str) -> None:
    with pytest.raises(ValueError, match=error):
        mod.parse_options(text)


def test_main_writes_outputs(
    mod: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    monkeypatch.setenv("EXTRA_OPTIONS", "disable_verification=true")
    mod.main()
    assert out.read_text().splitlines() == [
        "override_storage_mb=0",
        "disable_verification=true",
        "langsmith_dataset=",
    ]


def test_main_fails_on_bad_options(
    mod: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setenv("EXTRA_OPTIONS", "bogus=1")
    with pytest.raises(SystemExit):
        mod.main()
    assert "::error" in capsys.readouterr().out
