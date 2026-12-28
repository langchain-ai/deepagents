"""Tests for the background update check module."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from collections.abc import (  # noqa: TC003
    Awaitable,
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager, nullcontext
from functools import partial
from itertools import starmap
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepagents_code import _paths, update_check
from deepagents_code._version import __version__
from deepagents_code.extras_info import ExtrasIntrospectionError, installed_extra_names
from deepagents_code.update_check import (
    CACHE_TTL,
    ExtraInstallOutcome,
    ExtraRemovalOutcome,
    InstallMethod,
    InstallOutcome,
    ShadowedDcode,
    ToolRequirementIntrospectionError,
    _extract_release_times,
    _install_extra_uv_tool_command,
    _note_install_baseline,
    _prerelease_constraints_file,
    _prerelease_pin_requirements,
    _terminate_install_process,
    _uv_tool_bin_dir,
    _write_release_prerelease_pins,
    cached_release_requires_prereleases,
    cleanup_update_logs,
    clear_resume_auto_update_deferral,
    clear_startup_auto_update_failure,
    dependency_refresh_dry_run_command,
    detect_shadowed_dcode,
    editable_extra_hint,
    format_log_follow_command,
    format_shadowed_dcode_fix_command,
    format_shadowed_dcode_warning,
    get_cached_update_available,
    get_last_update_check_time,
    get_latest_version,
    get_release_time,
    get_sdk_release_time,
    get_seen_version,
    install_extra_command,
    install_extra_recovery_command,
    install_extras_command,
    install_package_command,
    is_auto_update_enabled,
    is_auto_update_explicitly_set,
    is_installation_stale,
    is_installed_version_at_least,
    is_update_available,
    is_update_cache_fresh,
    is_update_check_enabled,
    is_valid_package_name,
    mark_auto_update_default_acknowledged,
    mark_startup_auto_update_failed,
    mark_update_notified,
    mark_version_seen,
    perform_dependency_refresh,
    perform_install_extra,
    perform_install_package,
    perform_uninstall_extra,
    perform_upgrade,
    read_installed_distribution_version,
    release_prerelease_pins,
    release_requires_prereleases,
    safe_install_extra_recovery_command,
    should_announce_auto_update_default,
    should_defer_startup_auto_update_for_resume,
    should_notify_update,
    should_skip_startup_auto_update_after_failure,
    startup_auto_update_was_deferred,
    update_install_lock,
    upgrade_install_command,
)
from unit_tests.conftest import redirect_managed_config


@pytest.fixture(autouse=True)
def isolated_installation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep migration lock creation away from the test runner's installation."""
    with patch.object(sys, "prefix", str(tmp_path / "tools" / "deepagents-code")):
        snapshot = _paths._capture_paths(
            str(tmp_path / "profile"), launch_home=tmp_path
        )
    monkeypatch.setattr(update_check, "PATHS", snapshot)


@pytest.fixture
def cache_file(tmp_path):
    """Override CACHE_FILE to use a temporary directory."""
    path = tmp_path / "latest_version.json"
    with patch("deepagents_code.update_check.CACHE_FILE", path):
        yield path


@pytest.fixture
def update_log_dir(tmp_path):
    """Override UPDATE_LOG_DIR to use a temporary directory."""
    path = tmp_path / "update_logs"
    with patch("deepagents_code.update_check.UPDATE_LOG_DIR", path):
        yield path


def _mock_pypi_response(
    version: str = "99.0.0",
    releases: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
    release_times: dict[str, str] | None = None,
    requires_dist: Sequence[str] | None = None,
) -> MagicMock:
    if releases is None:
        releases = {version: [{"filename": "fake.tar.gz"}]}
    releases_data = {
        ver: [dict(file) for file in files] for ver, files in releases.items()
    }
    release_times = release_times or {}
    # Stamp upload_time_iso_8601 onto the first file of each release so the
    # real extraction path runs in tests.
    for ver, iso in release_times.items():
        files = releases_data.get(ver)
        if files:
            files[0]["upload_time_iso_8601"] = iso
    info: dict[str, object] = {"version": version}
    if requires_dist is not None:
        info["requires_dist"] = list(requires_dist)
    resp = MagicMock()
    resp.json.return_value = {
        "info": info,
        "releases": releases_data,
    }
    resp.raise_for_status = MagicMock()
    return resp


def _write_dist_info(
    root: Path,
    name: str,
    *,
    version: str = "1.0.0",
    requires: tuple[str, ...] = (),
) -> None:
    normalized = name.replace("-", "_")
    dist_info = root / f"{normalized}-{version}.dist-info"
    dist_info.mkdir()
    metadata = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    metadata.extend(f"Requires-Dist: {req}" for req in requires)
    dist_info.joinpath("METADATA").write_text("\n".join(metadata), encoding="utf-8")


def _write_uv_receipt(
    root: Path,
    requirements: str,
    *,
    python: str | None = None,
) -> None:
    python_line = f'python = "{python}"\n' if python is not None else ""
    root.joinpath("uv-receipt.toml").write_text(
        f"[tool]\n{python_line}requirements = [{requirements}]\n",
        encoding="utf-8",
    )


class TestInstalledVersionAtLeast:
    def test_true_when_distribution_metadata_matches_target(self) -> None:
        with patch("importlib.metadata.version", return_value="2.0.0"):
            assert is_installed_version_at_least("2.0.0") is True

    def test_true_when_distribution_metadata_is_newer(self) -> None:
        with patch("importlib.metadata.version", return_value="2.0.1"):
            assert is_installed_version_at_least("2.0.0") is True

    def test_false_when_distribution_metadata_is_older(self) -> None:
        with patch("importlib.metadata.version", return_value="1.9.9"):
            assert is_installed_version_at_least("2.0.0") is False


class TestReadInstalledDistributionVersion:
    """Readback of the on-disk tool environment after an upgrade."""

    @staticmethod
    def _fake_tool_env(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *dist_info_names: str,
    ) -> Path:
        site_packages = tmp_path / "site-packages"
        site_packages.mkdir(parents=True)
        for name in dist_info_names:
            (site_packages / name).mkdir()
        monkeypatch.setattr(sysconfig, "get_path", lambda _key: str(site_packages))
        return site_packages

    def test_reads_dist_info_from_disk(self, tmp_path, monkeypatch) -> None:
        """The version comes from the dist-info directory, not `__version__`."""
        self._fake_tool_env(tmp_path, monkeypatch, "deepagents_code-2.0.1.dist-info")
        with patch("deepagents_code.update_check.__version__", "1.0.0"):
            assert read_installed_distribution_version() == "2.0.1"

    def test_missing_dist_info_returns_none(self, tmp_path, monkeypatch) -> None:
        self._fake_tool_env(tmp_path, monkeypatch)
        assert read_installed_distribution_version() is None

    def test_multiple_dist_infos_are_ambiguous(self, tmp_path, monkeypatch) -> None:
        self._fake_tool_env(
            tmp_path,
            monkeypatch,
            "deepagents_code-2.0.0.dist-info",
            "deepagents_code-2.0.1.dist-info",
        )
        assert read_installed_distribution_version() is None

    def test_unparseable_dist_info_version_returns_none(
        self, tmp_path, monkeypatch
    ) -> None:
        self._fake_tool_env(
            tmp_path, monkeypatch, "deepagents_code-not.a.version.dist-info"
        )
        assert read_installed_distribution_version() is None

    def test_unreadable_site_packages_returns_none(self, tmp_path, monkeypatch) -> None:
        site_packages = self._fake_tool_env(tmp_path, monkeypatch)
        site_packages.rmdir()
        site_packages.write_text("not a directory", encoding="utf-8")
        assert read_installed_distribution_version() is None

    def test_windows_layout_resolves(self, tmp_path, monkeypatch) -> None:
        """Windows tool envs live at `<prefix>/Lib/site-packages`, not POSIX's.

        Regression guard for the hard-coded `lib/pythonX.Y/site-packages`
        layout that made every Windows readback return `None`: the reader must
        go through `sysconfig`'s purelib instead of building the path by hand.
        """
        site_packages = tmp_path / "Lib" / "site-packages"
        site_packages.mkdir(parents=True)
        (site_packages / "deepagents_code-2.0.1.dist-info").mkdir()
        monkeypatch.setattr(sysconfig, "get_path", lambda _key: str(site_packages))
        assert read_installed_distribution_version() == "2.0.1"


class TestCachedReleaseRequiresPrereleases:
    def test_stale_cache_does_not_report_prerelease_pin(self, cache_file) -> None:
        """Stale prerequisite metadata is not treated as authoritative."""
        cache_file.write_text(
            json.dumps(
                {
                    "checked_at": time.time() - CACHE_TTL - 1,
                    "release_prerelease_pins": {"99.0.0": ["deepagents==0.7.0a7"]},
                }
            ),
            encoding="utf-8",
        )

        assert cached_release_requires_prereleases("99.0.0") is None

    def test_invalid_cached_pin_is_rejected(self, cache_file) -> None:
        """Untrusted cache directives never influence the upgrade command."""
        cache_file.write_text(
            json.dumps(
                {
                    "checked_at": time.time(),
                    "release_prerelease_pins": {"99.0.0": ["-r /tmp/evil"]},
                }
            ),
            encoding="utf-8",
        )

        assert cached_release_requires_prereleases("99.0.0") is None


class TestCachedUpdateAvailable:
    def test_fresh_cache_reports_update_without_http(self, cache_file) -> None:
        """Fresh cache can drive startup auto-update without network access."""
        cache_file.write_text(
            json.dumps({"version": "99.0.0", "checked_at": time.time()}),
            encoding="utf-8",
        )

        with patch("requests.get") as mock_get:
            assert get_cached_update_available() == (True, "99.0.0")

        mock_get.assert_not_called()

    def test_stale_cache_returns_no_answer_without_http(self, cache_file) -> None:
        """Stale cache must not trigger a startup network request."""
        cache_file.write_text(
            json.dumps(
                {"version": "99.0.0", "checked_at": time.time() - CACHE_TTL - 1}
            ),
            encoding="utf-8",
        )

        with patch("requests.get") as mock_get:
            assert get_cached_update_available() == (False, None)

        mock_get.assert_not_called()

    @pytest.mark.parametrize("checked_at", [float("nan"), float("inf"), 1e100])
    def test_invalid_numeric_checked_at_returns_no_answer_without_http(
        self, cache_file, checked_at: float
    ) -> None:
        """Corrupt numeric timestamps must not be treated as fresh cache."""
        cache_file.write_text(
            json.dumps({"version": "99.0.0", "checked_at": checked_at}),
            encoding="utf-8",
        )

        with patch("requests.get") as mock_get:
            assert get_cached_update_available() == (False, None)

        mock_get.assert_not_called()

    def test_missing_cache_returns_no_answer_without_http(self, cache_file) -> None:
        """Missing cache should not block startup on a network request."""
        assert not cache_file.exists()
        with patch("requests.get") as mock_get:
            assert get_cached_update_available() == (False, None)

        mock_get.assert_not_called()

    def test_fresh_current_cache_reports_no_update(self, cache_file) -> None:
        """A fresh cache at the installed version should not update."""
        cache_file.write_text(
            json.dumps({"version": __version__, "checked_at": time.time()}),
            encoding="utf-8",
        )

        assert get_cached_update_available() == (False, __version__)


class TestIsUpdateCacheFresh:
    """Unit tests for `is_update_cache_fresh`."""

    def test_recent_stamp_is_fresh(self) -> None:
        """A stamp inside the TTL window is fresh."""
        assert is_update_cache_fresh(time.time() - 60) is True

    def test_expired_stamp_is_not_fresh(self) -> None:
        """A stamp at or past the TTL boundary is not fresh."""
        assert is_update_cache_fresh(time.time() - CACHE_TTL) is False
        assert is_update_cache_fresh(time.time() - CACHE_TTL - 1) is False

    def test_missing_stamp_is_not_fresh(self) -> None:
        """No recorded check cannot be fresh."""
        assert is_update_cache_fresh(None) is False

    def test_separates_fresh_cache_from_missing_answer(self, cache_file) -> None:
        """A pins-only cache is fresh yet yields no cached version answer.

        `_write_release_prerelease_pins` seeds `checked_at` without any version
        keys, so freshness and "has an answer" genuinely differ and callers
        cannot infer staleness from a `None` answer.
        """
        _write_release_prerelease_pins("1.1.0", ["deepagents==0.7.0a2"])

        assert get_cached_update_available() == (False, None)
        assert is_update_cache_fresh(get_last_update_check_time()) is True
        assert cache_file.exists()


class TestGetLatestVersion:
    def test_fresh_fetch_caches_prerelease_dependency_pins(self, cache_file) -> None:
        """Stable dcode releases can intentionally pin pre-release dependencies."""
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "2.0.0",
                requires_dist=("deepagents==0.7.0a2", "litellm<1.93.0a0"),
            ),
        ):
            result = get_latest_version()

        assert result == "2.0.0"
        # Only the mandatory exact pre-release pin is cached; the pre-release
        # upper bound on litellm is not a targeted constraint.
        assert release_prerelease_pins("2.0.0") == ["deepagents==0.7.0a2"]
        data = json.loads(cache_file.read_text())
        assert data["release_prerelease_pins"] == {"2.0.0": ["deepagents==0.7.0a2"]}

    def test_corrupt_cache(self, cache_file) -> None:
        """Malformed cache JSON triggers PyPI fetch instead of crashing."""
        cache_file.write_text("not valid json")
        with patch("requests.get", return_value=_mock_pypi_response("3.0.0")):
            result = get_latest_version()

        assert result == "3.0.0"

    def test_fresh_fetch_preserves_other_release_prerelease_entries(
        self, cache_file
    ) -> None:
        """A refresh keeps cached pre-release pins for unrelated versions."""
        cache_file.write_text(
            json.dumps(
                {
                    "release_prerelease_pins": {"1.0.0": ["deepagents==0.6.0a1"]},
                    "checked_at": time.time(),
                }
            ),
            encoding="utf-8",
        )
        with patch("requests.get", return_value=_mock_pypi_response("2.0.0")):
            result = get_latest_version()

        assert result == "2.0.0"
        data = json.loads(cache_file.read_text())
        assert data["release_prerelease_pins"] == {
            "1.0.0": ["deepagents==0.6.0a1"],
            "2.0.0": [],
        }

    def test_fresh_fetch_non_dict_info_returns_cached(self, cache_file) -> None:
        """A PyPI payload whose `info` is not an object falls back to cache."""
        resp = MagicMock()
        resp.json.return_value = {"info": "not-a-dict", "releases": {}}
        resp.raise_for_status = MagicMock()
        with patch("requests.get", return_value=resp):
            result = get_latest_version()

        assert result is None
        assert not cache_file.exists()

    def test_fresh_fetch_non_str_version_returns_cached(self, cache_file) -> None:
        """A PyPI payload whose `info.version` is not a string falls back."""
        resp = MagicMock()
        resp.json.return_value = {"info": {"version": 123}, "releases": {}}
        resp.raise_for_status = MagicMock()
        with patch("requests.get", return_value=resp):
            result = get_latest_version()

        assert result is None
        assert not cache_file.exists()


class TestPrereleasePinRequirements:
    """Unit tests for the targeted `Requires-Dist` pre-release pin extractor.

    The supported contract is deliberately narrow: only a mandatory,
    unconditional (marker-free), positive exact (`==`) pin of a pre-release
    version is admitted, because that is the only shape safe to hand uv as a
    first-party constraint without widening the candidate set. Everything
    else — upper bounds, exclusions, extra-gated pins, interpreter/platform
    markers — is ignored so a global `--prerelease allow` is never needed.
    """

    @pytest.mark.parametrize(
        ("requirements", "expected"),
        [
            (None, []),
            ((), []),
            # (1) Unconditional exact pre-release pin is extracted (canonical).
            (("deepagents==0.7.0a7",), ["deepagents==0.7.0a7"]),
            (("deepagents==0.7.0rc1",), ["deepagents==0.7.0rc1"]),
            # A valid `===` (arbitrary-equality) pin is also admitted and
            # normalized to `==`.
            (("deepagents===0.7.0a7",), ["deepagents==0.7.0a7"]),
            # (2) A stable exact pin is ignored.
            (("deepagents==0.7.0",), []),
            # (3) A prerelease upper bound is ignored.
            (("pydantic<2.14.0a0",), []),
            (("deepagents>=0.7.0a2",), []),
            (("deepagents~=0.7.0a2",), []),
            # (4) A prerelease exclusion is ignored.
            (("package!=1.0rc1",), []),
            (("deepagents!=0.7.0a1",), []),
            # (5) An extra-only prerelease requirement is ignored (not mandatory).
            (('package==1.0rc1; extra == "unused-extra"',), []),
            (('deepagents==0.7.0a2; extra=="x"',), []),
            # (6) Environment markers are outside the unconditional-pin contract:
            # both an applicable-looking and an inapplicable marker are ignored,
            # because evaluating them here could target the wrong interpreter.
            (('deepagents==0.7.0a7; python_version >= "3.8"',), []),
            (('deepagents==0.7.0a7; python_version < "3.0"',), []),
            # Compound specifiers are not a single positive exact pin.
            (("deepagents>=0.7.0a2,<0.8",), []),
            (("deepagents",), []),  # no version specifier
            # One qualifying pin among many is still extracted.
            (("requests>=2", "deepagents==0.7.0a2"), ["deepagents==0.7.0a2"]),
            (("not a valid requirement !!!",), []),  # unparseable -> skipped
            (("deepagents===not.a.version",), []),  # unparseable version
            ((123, "deepagents==0.7.0a2"), ["deepagents==0.7.0a2"]),  # non-str skip
            ((123, 456), []),  # all non-str entries
        ],
    )
    def test_extracts_targeted_pins(self, requirements, expected) -> None:
        assert _prerelease_pin_requirements(requirements) == expected

    def test_names_are_canonicalized(self) -> None:
        """Pin names are normalized so downstream constraints match uv output."""
        assert _prerelease_pin_requirements(("Deep_Agents==0.7.0a7",)) == [
            "deep-agents==0.7.0a7"
        ]

    def test_multiple_pins_sorted(self) -> None:
        """Several qualifying pins come back sorted and de-duplicated."""
        assert _prerelease_pin_requirements(
            ("zeta==2.0rc1", "alpha==1.0a1", "alpha==1.0a1")
        ) == ["alpha==1.0a1", "zeta==2.0rc1"]


class TestPrereleaseConstraintsFile:
    """Unit tests for the temporary uv constraints-file context manager."""

    def test_empty_pins_yield_none(self) -> None:
        """No pins means no file and a `None` handle for a single code path."""
        with _prerelease_constraints_file([]) as path:
            assert path is None

    def test_writes_pins_and_cleans_up(self) -> None:
        """The file lists one pin per line and is removed on exit."""
        with _prerelease_constraints_file(["deepagents==0.7.0a7"]) as path:
            assert path is not None
            assert path.exists()
            assert path.read_text(encoding="utf-8") == "deepagents==0.7.0a7\n"
            captured = path
        assert not captured.exists()

    def test_removes_file_even_on_error(self) -> None:
        """A raised body still triggers cleanup in `finally`."""
        captured: Path | None = None
        err = RuntimeError("install blew up")
        with (  # noqa: PT012
            pytest.raises(RuntimeError),
            _prerelease_constraints_file(["deepagents==0.7.0a7"]) as path,
        ):
            captured = path
            assert path is not None
            assert path.exists()
            raise err
        assert captured is not None
        assert not captured.exists()

    def test_cleanup_error_is_swallowed(self, caplog) -> None:
        """A failing unlink is logged, not raised — it can't mask a result."""
        captured: Path | None = None
        with caplog.at_level(logging.DEBUG, logger="deepagents_code.update_check"):
            with (
                patch(
                    "deepagents_code.update_check.Path.unlink",
                    side_effect=OSError("busy"),
                ),
                _prerelease_constraints_file(["deepagents==0.7.0a7"]) as path,
            ):
                assert path is not None
                captured = path
                # Exiting the context did not raise despite the unlink failure.
            assert any(
                "constraints file" in record.message for record in caplog.records
            )
        # The patched unlink blocked the context manager's own cleanup; remove
        # the real temp file now that the patch is lifted so nothing leaks.
        if captured is not None:
            captured.unlink(missing_ok=True)

    def test_write_failure_unlinks_and_raises(self) -> None:
        """A failed write removes the temp file and propagates the OSError.

        Distinct from the body-raise and unlink-failure paths: here the write to
        the freshly created `mkstemp` file fails, so the context manager must
        clean up the file and re-raise (callers treat that as a
        constraint-generation failure rather than falling back to a global
        `--prerelease allow`).
        """
        created: list[Path] = []
        real_mkstemp = tempfile.mkstemp

        def _tracking_mkstemp(
            *, prefix: str | None = None, suffix: str | None = None
        ) -> tuple[int, str]:
            fd, name = real_mkstemp(prefix=prefix, suffix=suffix)
            created.append(Path(name))
            return fd, name

        with (
            patch(
                "deepagents_code.update_check.tempfile.mkstemp",
                side_effect=_tracking_mkstemp,
            ),
            patch(
                "deepagents_code.update_check.os.fdopen",
                side_effect=OSError("disk full"),
            ),
            pytest.raises(OSError, match="disk full"),
            _prerelease_constraints_file(["deepagents==0.7.0a7"]),
        ):
            pass

        assert created, "mkstemp should have created a file"
        assert all(not path.exists() for path in created)


class TestReleasePrereleasePins:
    """Unit tests for `release_prerelease_pins` and its boolean wrapper."""

    def test_none_version_is_empty(self) -> None:
        """A missing version never needs pre-release admission."""
        assert release_prerelease_pins(None) == []
        assert release_requires_prereleases(None) is False

    def test_cache_hit_pins(self, cache_file) -> None:
        """A cached pin list short-circuits without a network call."""
        cache_file.write_text(
            json.dumps({"release_prerelease_pins": {"1.1.0": ["deepagents==0.7.0a2"]}}),
            encoding="utf-8",
        )
        with patch("requests.get") as get_mock:
            assert release_prerelease_pins("1.1.0") == ["deepagents==0.7.0a2"]
            assert release_requires_prereleases("1.1.0") is True
        get_mock.assert_not_called()

    def test_cache_hit_empty(self, cache_file) -> None:
        """A cached empty list short-circuits without a network call."""
        cache_file.write_text(
            json.dumps({"release_prerelease_pins": {"1.1.0": []}}),
            encoding="utf-8",
        )
        with patch("requests.get") as get_mock:
            assert release_prerelease_pins("1.1.0") == []
            assert release_requires_prereleases("1.1.0") is False
        get_mock.assert_not_called()

    def test_legacy_boolean_cache_is_ignored(self, cache_file) -> None:
        """The stale marker-agnostic boolean key is not read as authoritative.

        A pre-migration cache may still carry `release_requires_prereleases`
        booleans. Those cannot name a pin, so the new lookup ignores them and
        re-fetches structured metadata instead.
        """
        cache_file.write_text(
            json.dumps({"release_requires_prereleases": {"1.1.0": True}}),
            encoding="utf-8",
        )
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "1.1.0", requires_dist=("deepagents==0.7.0a2",)
            ),
        ) as get_mock:
            assert release_prerelease_pins("1.1.0") == ["deepagents==0.7.0a2"]
        get_mock.assert_called_once()

    def test_corrupt_cache_falls_through_to_fetch(self, cache_file) -> None:
        """Undecodable cache JSON is ignored and structured metadata re-fetched."""
        cache_file.write_text("{ not valid json", encoding="utf-8")
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "1.1.0", requires_dist=("deepagents==0.7.0a2",)
            ),
        ) as get_mock:
            assert release_prerelease_pins("1.1.0") == ["deepagents==0.7.0a2"]
        get_mock.assert_called_once()

    def test_cached_non_string_entries_are_not_trusted(self, cache_file) -> None:
        """A cached list with a non-string element re-fetches instead of trusting."""
        cache_file.write_text(
            json.dumps(
                {"release_prerelease_pins": {"1.1.0": ["deepagents==0.7.0a2", 123]}}
            ),
            encoding="utf-8",
        )
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "1.1.0", requires_dist=("deepagents==0.7.0a2",)
            ),
        ) as get_mock:
            assert release_prerelease_pins("1.1.0") == ["deepagents==0.7.0a2"]
        get_mock.assert_called_once()

    def test_cached_out_of_contract_entry_is_revalidated(self, cache_file) -> None:
        """A drifted/tampered cache entry is re-validated, not fed to uv verbatim.

        The stored strings are written verbatim into a uv constraints file, which
        honors directives like `-r`/`-c`. A value that no longer parses as a
        targeted pin (here an `-r` injection) must not be trusted: the lookup
        drops it, the length check fails, and it re-fetches structured metadata.
        """
        cache_file.write_text(
            json.dumps({"release_prerelease_pins": {"1.1.0": ["-r /etc/passwd"]}}),
            encoding="utf-8",
        )
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "1.1.0", requires_dist=("deepagents==0.7.0a2",)
            ),
        ) as get_mock:
            assert release_prerelease_pins("1.1.0") == ["deepagents==0.7.0a2"]
        get_mock.assert_called_once()

    def test_cache_miss_fetches_and_writes(self, cache_file) -> None:
        """A cache miss fetches per-version metadata and caches the pins."""
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "1.1.0", requires_dist=("deepagents==0.7.0a2",)
            ),
        ) as get_mock:
            assert release_prerelease_pins("1.1.0") == ["deepagents==0.7.0a2"]
        assert get_mock.call_args.args[0].endswith("/deepagents-code/1.1.0/json")
        data = json.loads(cache_file.read_text())
        assert data["release_prerelease_pins"]["1.1.0"] == ["deepagents==0.7.0a2"]

    def test_bypass_cache_forces_fetch(self, cache_file) -> None:
        """`bypass_cache` re-fetches even when a cached value exists."""
        cache_file.write_text(
            json.dumps({"release_prerelease_pins": {"1.1.0": []}}),
            encoding="utf-8",
        )
        with patch(
            "requests.get",
            return_value=_mock_pypi_response(
                "1.1.0", requires_dist=("deepagents==0.7.0a2",)
            ),
        ) as get_mock:
            result = release_prerelease_pins("1.1.0", bypass_cache=True)
        assert result == ["deepagents==0.7.0a2"]
        get_mock.assert_called_once()

    def test_network_failure_returns_empty(self, cache_file) -> None:
        """A PyPI failure conservatively reports no pre-release admission."""
        import requests

        with patch("requests.get", side_effect=requests.RequestException("boom")):
            assert release_prerelease_pins("1.1.0") == []
        # Nothing cached, so a later successful lookup can still self-correct.
        assert not cache_file.exists()

    def test_missing_requests_returns_empty(self, cache_file) -> None:
        """Without `requests`, the lookup degrades to no pre-release admission."""
        with patch.dict(sys.modules, {"requests": None}):
            assert release_prerelease_pins("1.1.0") == []
        assert not cache_file.exists()

    def test_malformed_info_returns_empty(self, cache_file) -> None:
        """A payload with a non-object `info` is treated as no pins."""
        resp = MagicMock()
        resp.json.return_value = {"info": "not-a-dict"}
        resp.raise_for_status = MagicMock()
        with patch("requests.get", return_value=resp):
            assert release_prerelease_pins("1.1.0") == []
        data = json.loads(cache_file.read_text())
        assert data["release_prerelease_pins"]["1.1.0"] == []


class TestIsUpdateAvailable:
    def test_invalid_installed_version(self) -> None:
        """Non-PEP 440 installed version disables update check gracefully."""
        with patch("deepagents_code.update_check.__version__", "not-a-version"):
            available, latest = is_update_available()

        assert available is False
        assert latest is None


class TestExtractReleaseTimes:
    def test_stable_lookup_independent_of_info_version(self) -> None:
        """Stable timestamp is read from `releases[stable]`, not `info.version`.

        Regression guard: an earlier implementation used `payload["urls"][0]`,
        which reflects the project's `info.version` and could diverge from
        the requested `stable` when the newest release on PyPI is a
        pre-release.
        """
        payload = {
            "info": {"version": "1.1.0a1"},
            "urls": [{"upload_time_iso_8601": "2026-04-20T00:00:00Z"}],
            "releases": {
                "1.0.0": [
                    {
                        "filename": "a.tar.gz",
                        "upload_time_iso_8601": "2026-04-15T12:00:00Z",
                    }
                ],
                "1.1.0a1": [
                    {
                        "filename": "b.tar.gz",
                        "upload_time_iso_8601": "2026-04-20T00:00:00Z",
                    }
                ],
            },
        }
        times = _extract_release_times(payload, stable="1.0.0", prerelease=None)
        assert times == {"1.0.0": "2026-04-15T12:00:00Z"}


class TestGetReleaseTime:
    def test_corrupted_cache_json(self, cache_file) -> None:
        """Unparseable cache contents return `None` without raising."""
        cache_file.write_text("{not valid json")
        assert get_release_time("1.0.0") is None


class TestIsInstallationStale:
    @pytest.mark.parametrize(("days", "expected"), [(6, False), (7, True)])
    def test_seven_day_threshold(self, days: int, expected: bool) -> None:
        """The persistent warning begins when the installed release is a week old."""
        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "2.0.0"),
            ),
            patch(
                "deepagents_code.update_check.installed_days_old",
                return_value=days,
            ),
        ):
            assert is_installation_stale() is expected

    def test_false_when_editable_check_raises(self, cache_file) -> None:  # noqa: ARG002
        """A raising editable check degrades to `False`, never aborting startup."""
        with patch(
            "deepagents_code.config._is_editable_install",
            side_effect=PermissionError("direct_url.json unreadable"),
        ):
            assert is_installation_stale() is False

    def test_false_for_version_control_install(self) -> None:
        """An install from a git branch is not measured against releases."""
        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.config._get_vcs_install_source",
                return_value=_VCS_SOURCE,
            ),
            patch(
                "deepagents_code.update_check.is_update_check_enabled",
                return_value=True,
            ),
            patch(
                "deepagents_code.update_check.get_cached_update_available",
                return_value=(True, "2.0.0"),
            ),
            patch("deepagents_code.update_check.installed_days_old", return_value=30),
        ):
            assert is_installation_stale() is False


_VCS_SOURCE = "git+https://github.com/langchain-ai/deepagents@main"
"""Display form of a git install, as `_get_vcs_install_source` returns it."""


class _DirectUrlDist:
    """Stand-in distribution that serves one `direct_url.json` body."""

    def __init__(self, raw: str | None) -> None:
        self._raw = raw

    def read_text(self, filename: str) -> str | None:
        assert filename == "direct_url.json"
        return self._raw


class TestVcsInstallSource:
    """`_get_vcs_install_source` reads the PEP 610 record of a git install."""

    @staticmethod
    def _source(monkeypatch: pytest.MonkeyPatch, raw: str | None) -> str | None:
        from deepagents_code import config

        monkeypatch.setattr(config, "_vcs_source_cache", None)
        monkeypatch.setattr(config, "distribution", lambda _name: _DirectUrlDist(raw))
        return config._get_vcs_install_source()

    def test_git_branch_install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """`uv tool install git+...@main` is reported with its branch."""
        raw = json.dumps(
            {
                "url": "https://github.com/langchain-ai/deepagents",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "e81a51f7c3e016c5f7adc62bc1dfd0d246e2f126",
                    "requested_revision": "main",
                },
                "subdirectory": "libs/code",
            }
        )
        assert self._source(monkeypatch, raw) == _VCS_SOURCE

    def test_commit_names_the_source_without_a_requested_revision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = json.dumps(
            {
                "url": "https://github.com/langchain-ai/deepagents",
                "vcs_info": {
                    "vcs": "git",
                    "commit_id": "e81a51f7c3e016c5f7adc62bc1dfd0d246e2f126",
                },
            }
        )
        assert (
            self._source(monkeypatch, raw)
            == "git+https://github.com/langchain-ai/deepagents@e81a51f7c3e0"
        )

    def test_credentials_are_not_displayed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A token left in the recorded URL must not reach the terminal."""
        raw = json.dumps(
            {
                "url": "https://user:s3cret-token@github.com/org/private?t=abc#frag",
                "vcs_info": {"vcs": "git", "requested_revision": "main"},
            }
        )
        source = self._source(monkeypatch, raw)
        assert source == "git+https://github.com/org/private@main"

    def test_unsafe_source_is_not_displayed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Markup or control characters fall back to a generic name."""
        raw = json.dumps(
            {
                "url": "https://example.com/[red]repo\u001b[0m",
                "vcs_info": {"vcs": "git", "requested_revision": "main"},
            }
        )
        assert self._source(monkeypatch, raw) == "version control"

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            "",
            "not json",
            "[]",
            json.dumps(
                {"url": "file:///src/libs/code", "dir_info": {"editable": True}}
            ),
            json.dumps({"url": "https://example.com/x.whl", "archive_info": {}}),
            json.dumps({"vcs_info": {"vcs": "git"}}),
        ],
        ids=[
            "index-install",
            "empty",
            "malformed",
            "not-a-table",
            "editable",
            "archive",
            "no-url",
        ],
    )
    def test_none_when_not_installed_from_version_control(
        self, monkeypatch: pytest.MonkeyPatch, raw: str | None
    ) -> None:
        assert self._source(monkeypatch, raw) is None

    def test_result_is_cached(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Hot paths (every update check) must not re-read metadata."""
        from deepagents_code import config

        assert self._source(monkeypatch, None) is None
        monkeypatch.setattr(
            config,
            "distribution",
            lambda _name: pytest.fail("metadata re-read despite cache"),
        )
        assert config._get_vcs_install_source() is None


class TestVcsInstallUpgradeRefusal:
    """A git install is told why it is not updated, not to repair its receipt."""

    async def test_perform_upgrade_refuses_before_reading_the_receipt(self) -> None:
        notices: list[str] = []

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.config._get_vcs_install_source",
                return_value=_VCS_SOURCE,
            ),
            patch("deepagents_code.update_check.get_latest_version") as latest_mock,
            patch(
                "deepagents_code.update_check.upgrade_install_command"
            ) as command_mock,
        ):
            success, output, installed = await perform_upgrade(on_notice=notices.append)

        assert success is False
        assert installed is None
        assert _VCS_SOURCE in output
        assert "release updates are turned off" in output
        assert update_check.INSTALL_SCRIPT_COMMAND in output
        assert "receipt" not in output
        assert notices == [output]
        latest_mock.assert_not_called()
        command_mock.assert_not_called()


class TestUvToolBinDir:
    """Coverage for uv's documented executable-directory precedence chain.

    `detect_shadowed_dcode` compares the user's PATH against whatever
    `_uv_tool_bin_dir` returns, so any drift between this helper and uv's
    actual install location causes false-positive shadow warnings *and*
    skipped auto-update restarts. Each candidate in uv's precedence list
    gets explicit coverage.
    """

    def test_local_bin_fallback_when_no_env_vars(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`~/.local/bin` is the documented final fallback on Unix and Windows.

        The path most real users hit: no env vars set, default home,
        `~/.local/bin` exists. Without coverage here a regression that
        broke the fallback would only show up in production.
        """
        home = tmp_path / "home"
        local_bin = home / ".local" / "bin"
        local_bin.mkdir(parents=True)
        monkeypatch.delenv("UV_TOOL_BIN_DIR", raising=False)
        monkeypatch.delenv("XDG_BIN_HOME", raising=False)
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))

        assert _uv_tool_bin_dir() == local_bin.resolve()

    def test_resolve_failure_falls_through_to_next_candidate(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A candidate that raises on `resolve()` must not bind the answer.

        Distinct from the "missing candidate" case: here the higher-precedence
        candidate exists but `resolve()` raises `OSError` (a vanished mount,
        a permission glitch). The helper's `except OSError: continue` exists so
        a transient failure doesn't downgrade the answer to a less-preferred
        path *or* poison it with the bad candidate — it must keep walking to
        the next entry, exactly like the missing-candidate path.
        """
        override = tmp_path / "uv-tool-bin"
        override.mkdir()
        home = tmp_path / "home"
        local_bin = home / ".local" / "bin"
        local_bin.mkdir(parents=True)
        monkeypatch.setenv("UV_TOOL_BIN_DIR", str(override))
        monkeypatch.delenv("XDG_BIN_HOME", raising=False)
        monkeypatch.delenv("XDG_DATA_HOME", raising=False)
        monkeypatch.setattr(Path, "home", classmethod(lambda _cls: home))

        real_resolve = Path.resolve

        def _resolve(self: Path, strict: bool = False) -> Path:
            # Only the first (UV_TOOL_BIN_DIR) candidate raises; everything
            # else — including the eventual `~/.local/bin` winner — resolves
            # normally so the test pins fallthrough, not a blanket failure.
            if self == override:
                msg = "simulated resolve failure"
                raise OSError(msg)
            return real_resolve(self, strict)

        monkeypatch.setattr(Path, "resolve", _resolve)

        assert _uv_tool_bin_dir() == real_resolve(local_bin)


class TestDetectShadowedDcode:
    """Regression coverage for the post-upgrade shadowing detector.

    The detector is the only thing standing between a successful `uv tool
    upgrade` and the user silently relaunching into a pre-uv `dcode` earlier on
    PATH, so each branch of the comparison is covered explicitly.
    """

    def test_returns_none_for_uv_symlink_shim(self, tmp_path) -> None:
        """A uv-style symlink shim under the user bin dir is NOT a shadow.

        On a healthy uv tool install, `~/.local/bin/dcode` is a symlink to
        `~/.local/share/uv/tools/deepagents-code/bin/dcode`. If we followed
        that symlink the parent would be the tool venv's internal bin dir,
        which differs from uv's user-facing bin dir and would make every
        healthy install look shadowed. The detector must compare the
        PATH-entry directory, not the symlink target.
        """
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        tool_internal_bin = tmp_path / "tools" / "deepagents-code" / "bin"
        tool_internal_bin.mkdir(parents=True)
        real_entry_point = tool_internal_bin / "dcode"
        real_entry_point.write_text("")
        shim = uv_bin / "dcode"
        shim.symlink_to(real_entry_point)

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", return_value=str(shim)),
        ):
            assert detect_shadowed_dcode() is None

    def test_returns_shadow_when_path_resolves_outside_uv_bin_dir(
        self, tmp_path
    ) -> None:
        """A different `dcode` earlier on PATH is the bug we're protecting against.

        Also pins the reported `shadowing_bin` to the PATH-visible path
        (not the resolved symlink target), since that's the file the user
        needs to act on.
        """
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        (uv_bin / "dcode").write_text("")  # the upgraded shim uv would install
        stale_bin = tmp_path / "stale-bin"
        stale_bin.mkdir()
        stale = stale_bin / "dcode"
        stale.write_text("")

        def _which(name: str) -> str | None:
            return str(stale) if name == "dcode" else None

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", side_effect=_which),
        ):
            shadow = detect_shadowed_dcode()

        assert shadow == ShadowedDcode(
            shadowing_bin=stale,
            upgraded_bin_dir=uv_bin.resolve(),
        )

    def test_returns_shadow_for_symlink_shim_in_wrong_directory(self, tmp_path) -> None:
        """A symlinked `dcode` outside uv's bin dir is still a real shadow.

        Distinguishes the genuine shadow case (symlink in some other PATH
        directory) from the false-positive case the previous test covers
        (uv's own symlinks under its bin dir). Without separating these,
        a fix for either could regress the other.
        """
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        (uv_bin / "dcode").write_text("")
        other_bin = tmp_path / "homebrew-bin"
        other_bin.mkdir()
        target = tmp_path / "Cellar" / "dcode" / "bin"
        target.mkdir(parents=True)
        real_dcode = target / "dcode"
        real_dcode.write_text("")
        stale_shim = other_bin / "dcode"
        stale_shim.symlink_to(real_dcode)

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", return_value=str(stale_shim)),
        ):
            shadow = detect_shadowed_dcode()

        assert shadow is not None
        # The reported path is the PATH-entry symlink, not the resolved
        # target — that's what the user needs to delete or demote.
        assert shadow.shadowing_bin == stale_shim
        assert shadow.upgraded_bin_dir == uv_bin.resolve()

    def test_returns_none_for_convenience_symlink_to_upgraded_shim(
        self, tmp_path
    ) -> None:
        """A symlink outside uv's bin dir pointing at uv's own shim is no shadow.

        Users (and package managers) re-expose uv's shim from another bin dir on
        PATH. The directory comparison alone flags that as a conflict, but the
        launch it produces runs the upgraded entry point, so there is nothing to
        fix — and reporting it made the caller skip the post-upgrade restart.
        """
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        tool_internal_bin = tmp_path / "tools" / "deepagents-code" / "bin"
        tool_internal_bin.mkdir(parents=True)
        other_bin = tmp_path / "usr-local-bin"
        other_bin.mkdir()
        for name in ("dcode", "deepagents-code"):
            real_entry_point = tool_internal_bin / name
            real_entry_point.write_text("")
            (uv_bin / name).symlink_to(real_entry_point)
            (other_bin / name).symlink_to(real_entry_point)

        def _which(name: str) -> str | None:
            candidate = other_bin / name
            return str(candidate) if candidate.exists() else None

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", side_effect=_which),
        ):
            assert detect_shadowed_dcode() is None

    def test_returns_none_for_windows_convenience_symlink_to_upgraded_shim(
        self, tmp_path
    ) -> None:
        """A `.cmd` alias to uv's `.exe` shim is not a Windows PATH shadow."""
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        other_bin = tmp_path / "usr-local-bin"
        other_bin.mkdir()
        upgraded_shim = uv_bin / "dcode.exe"
        upgraded_shim.write_text("")
        alias = other_bin / "dcode.cmd"
        alias.symlink_to(upgraded_shim)

        def _which(name: str) -> str | None:
            return str(alias) if name == "dcode" else None

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(
                os.environ,
                {"UV_TOOL_BIN_DIR": str(uv_bin), "PATHEXT": ".exe;.cmd"},
            ),
            patch("deepagents_code.update_check._is_windows", return_value=True),
            patch("shutil.which", side_effect=_which),
        ):
            assert detect_shadowed_dcode() is None

    def test_reports_shadow_when_resolution_cannot_be_verified(self, tmp_path) -> None:
        """An unresolvable PATH entry falls back to reporting the shadow.

        `Path.resolve` is non-strict, so a missing target does not raise — an
        `OSError` here means something abnormal (`ELOOP`, `EACCES` on a path
        component), which no realistic fixture produces. Patch it directly: the
        fallback direction is the point. Suppressing the warning on an
        unverifiable alias could strand the user on an old binary with no
        explanation, while a false positive only costs an extra notice.
        """
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        other_bin = tmp_path / "usr-local-bin"
        other_bin.mkdir()
        stale = other_bin / "dcode"
        stale.write_text("")

        def _which(name: str) -> str | None:
            return str(stale) if name == "dcode" else None

        real_resolve = Path.resolve

        def _resolve(self: Path, strict: bool = False) -> Path:
            # Fail only for the shadowing entry point. Failing every `resolve`
            # would also break `_uv_tool_bin_dir`, which bails out earlier and
            # would make this pass for the wrong reason.
            if self == stale:
                msg = "too many levels of symlinks"
                raise OSError(msg)
            return real_resolve(self, strict)

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", side_effect=_which),
            patch.object(Path, "resolve", _resolve),
        ):
            shadow = detect_shadowed_dcode()

        assert shadow is not None
        assert shadow.shadowing_bin == stale

    def test_returns_none_when_no_dcode_on_path(self, tmp_path) -> None:
        """Without any `dcode` on PATH there's nothing to be shadowed by."""
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", return_value=None),
        ):
            assert detect_shadowed_dcode() is None

    def test_falls_back_to_deepagents_code_binary_name(self, tmp_path) -> None:
        """The `deepagents-code` binary is checked when `dcode` is missing.

        Mirrors the install-script verification loop so an install that only
        exposes `deepagents-code` (e.g. an older `uv tool install` that
        predates the `dcode` entry point) still gets shadow-checked.
        """
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        (uv_bin / "deepagents-code").write_text("")
        stale_bin = tmp_path / "stale-bin"
        stale_bin.mkdir()
        stale = stale_bin / "deepagents-code"
        stale.write_text("")

        def _which(name: str) -> str | None:
            if name == "dcode":
                return None
            if name == "deepagents-code":
                return str(stale)
            return None

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch.dict(os.environ, {"UV_TOOL_BIN_DIR": str(uv_bin)}),
            patch("shutil.which", side_effect=_which),
        ):
            shadow = detect_shadowed_dcode()

        assert shadow is not None
        assert shadow.shadowing_bin == stale
        assert shadow.upgraded_bin_dir == uv_bin.resolve()

    def test_warning_text_includes_both_paths(self, tmp_path) -> None:
        """The user-facing warning must name the shadowing binary AND the shim.

        Without both paths the user can't tell which one is wrong or how to
        fix their PATH, so this guards the message contract callers rely on.
        The suggested command is intentionally session-scoped and
        non-destructive because the shadowing binary may be package-managed.
        """
        shadow = ShadowedDcode(
            shadowing_bin=tmp_path / "old-bin" / "dcode",
            upgraded_bin_dir=tmp_path / "uv-bin",
        )
        rendered = format_shadowed_dcode_warning(shadow)
        assert str(shadow.shadowing_bin) in rendered
        assert str(shadow.upgraded_bin_dir / "dcode") in rendered
        assert "earlier on your PATH" in rendered
        command = format_shadowed_dcode_fix_command(shadow)
        assert command.replace("\n", "\n  ") in rendered
        assert "hash -r" in rendered
        assert "rm " not in rendered

    def test_upgraded_bin_resolves_windows_shim_not_shadow_suffix(
        self, tmp_path
    ) -> None:
        """The direct restart target uses uv's `.exe`, not a stale `.cmd`."""
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        upgraded_shim = uv_bin / "dcode.exe"
        upgraded_shim.write_text("")
        shadow = ShadowedDcode(
            shadowing_bin=tmp_path / "old-bin" / "dcode.cmd",
            upgraded_bin_dir=uv_bin,
            entry_point="dcode",
        )

        with (
            patch.dict(os.environ, {"PATHEXT": ".exe;.cmd"}),
            patch("deepagents_code.update_check._is_windows", return_value=True),
        ):
            assert shadow.upgraded_bin == upgraded_shim

    def test_upgraded_bin_does_not_search_current_directory_on_windows(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A project-local shim cannot become the auto-update restart target."""
        uv_bin = tmp_path / "uv-bin"
        uv_bin.mkdir()
        project = tmp_path / "project"
        project.mkdir()
        project_shim = project / "dcode.exe"
        project_shim.write_text("")
        shadow = ShadowedDcode(
            shadowing_bin=tmp_path / "old-bin" / "dcode.cmd",
            upgraded_bin_dir=uv_bin,
            entry_point="dcode",
        )
        monkeypatch.chdir(project)

        with (
            patch.dict(os.environ, {"PATHEXT": ".exe;.cmd"}),
            patch("deepagents_code.update_check._is_windows", return_value=True),
        ):
            assert shadow.upgraded_bin == uv_bin / "dcode"
        assert shadow.upgraded_bin != project_shim

    def test_warning_text_quotes_fix_command_path(self, tmp_path) -> None:
        """The suggested PATH command must be safe to copy with odd paths."""
        shadow = ShadowedDcode(
            shadowing_bin=tmp_path / "old bin" / "dcode",
            upgraded_bin_dir=tmp_path / "uv bin's dir",
        )

        rendered = format_shadowed_dcode_warning(shadow)
        command = format_shadowed_dcode_fix_command(shadow)
        quoted_bin_dir = shlex.quote(str(shadow.upgraded_bin_dir))

        assert (
            command
            == f"export PATH={quoted_bin_dir}:$PATH\nhash -r 2>/dev/null || true"
        )
        assert command.replace("\n", "\n  ") in rendered

    def test_windows_fix_command_uses_powershell_literal_path(self, tmp_path) -> None:
        """PowerShell paths must not expand `$` or evaluate subexpressions."""
        shadow = ShadowedDcode(
            shadowing_bin=tmp_path / "old-bin" / "dcode",
            upgraded_bin_dir=tmp_path / "uv $dcode's $(bin)",
        )

        with patch("deepagents_code.update_check.os.name", "nt"):
            command = format_shadowed_dcode_fix_command(shadow)

        quoted_bin_dir = str(shadow.upgraded_bin_dir).replace("'", "''")
        assert command == f"$env:PATH = '{quoted_bin_dir};' + $env:PATH"

    def test_canonicalize_failure_continues_to_deepagents_code_name(
        self, tmp_path
    ) -> None:
        """A `resolve()` failure on `dcode` must not hide another shadow.

        The detector deliberately `continue`s to the `deepagents-code` name
        when canonicalizing `dcode`'s PATH directory raises, rather than
        returning `None` (which would silently report "no shadow"). This pins
        that fall-through: `dcode`'s directory raises, but `deepagents-code`
        resolves to a stale directory and is still reported as the shadow. A
        regression that turned the `continue` into `return None` would
        re-introduce the exact silent-hide bug the inline comment warns about.
        """
        uv_bin = (tmp_path / "uv-bin").resolve()
        uv_bin.mkdir()
        bad_dir = tmp_path / "bad-dir"
        bad_dir.mkdir()
        (bad_dir / "dcode").write_text("")
        stale_bin = tmp_path / "stale-bin"
        stale_bin.mkdir()
        stale_deepagents_code = stale_bin / "deepagents-code"
        stale_deepagents_code.write_text("")

        def _which(name: str) -> str | None:
            if name == "dcode":
                return str(bad_dir / "dcode")
            if name == "deepagents-code":
                return str(stale_deepagents_code)
            return None

        real_resolve = Path.resolve

        def _resolve(self: Path, strict: bool = False) -> Path:
            # Only `dcode`'s PATH-entry directory raises; the other binary's
            # directory resolves cleanly so the loop can reach a real answer.
            if self == bad_dir:
                msg = "simulated resolve failure"
                raise OSError(msg)
            return real_resolve(self, strict)

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check._uv_tool_bin_dir",
                return_value=uv_bin,
            ),
            patch("shutil.which", side_effect=_which),
            patch.object(Path, "resolve", _resolve),
        ):
            shadow = detect_shadowed_dcode()

        assert shadow is not None
        assert shadow.shadowing_bin == stale_deepagents_code
        assert shadow.upgraded_bin_dir == uv_bin


class TestDetectShadowedDcodeSafe:
    """The never-raises wrapper used at every post-upgrade call site.

    Shadow detection only decorates an already-successful upgrade, so a
    detector defect must degrade to "no shadow" rather than turning a working
    upgrade into a user-facing failure.
    """


class TestUpdateLogs:
    def test_format_log_follow_command_escapes_powershell_quotes(self) -> None:
        """PowerShell escapes a literal single quote by doubling it."""
        with patch("deepagents_code.update_check.sys.platform", "win32"):
            assert format_log_follow_command("C:\\o'brien.log") == (
                "Get-Content -Wait -LiteralPath 'C:\\o''brien.log'"
            )

    def test_cleanup_update_logs_removes_old_and_excess(self, update_log_dir) -> None:
        update_log_dir.mkdir(parents=True)
        now = time.time()
        paths = []
        for idx in range(4):
            path = update_log_dir / f"{idx}-update.log"
            path.write_text(str(idx))
            os.utime(path, (now - idx, now - idx))
            paths.append(path)
        old = update_log_dir / "old-update.log"
        old.write_text("old")
        os.utime(old, (now - 30 * 86_400, now - 30 * 86_400))

        cleanup_update_logs(retention_days=14, max_files=2)

        remaining = {path.name for path in update_log_dir.glob("*.log")}
        assert remaining == {paths[0].name, paths[1].name}

    async def test_perform_upgrade_runs_when_log_cannot_be_created(
        self, tmp_path
    ) -> None:
        """Log persistence is best-effort and must not block the updater."""
        blocked_parent = tmp_path / "not-a-dir"
        blocked_parent.write_text("file")
        log_path = blocked_parent / "update.log"

        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            # Stub the receipt-aware command builder so the test doesn't
            # depend on a real `uv-receipt.toml`; the assertion is about
            # log-creation failure surfacing through.
            patch(
                "deepagents_code.update_check.upgrade_install_command",
                return_value="printf 'ok\\n'",
            ),
            patch("deepagents_code.update_check._upgrade_python", return_value=None),
            patch(
                "deepagents_code.update_check.release_prerelease_pins", return_value=[]
            ),
            patch(
                "deepagents_code.update_check.read_installed_distribution_version",
                return_value="2.0.0",
            ),
        ):
            success, output, _installed = await perform_upgrade(
                log_path=log_path, target_version="2.0.0"
            )

        assert success is True
        assert output == "ok"

    def test_dependency_refresh_dry_run_ignores_phantom_metadata_extras(
        self, tmp_path, monkeypatch
    ) -> None:
        """Base dependencies must not add unselected extras to the preview."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.extras_info.installed_extra_names",
            return_value=frozenset({"media", "nvidia"}),
        ):
            command = dependency_refresh_dry_run_command(
                version="1.2.3", python="/opt/dcode/bin/python"
            )

        assert command == (
            "uv pip install --dry-run --python /opt/dcode/bin/python "
            "-U deepagents-code==1.2.3"
        )


class TestUpdateInstallLock:
    """Cross-process serialization of dcode self-upgrades."""

    @pytest.fixture
    def lock_file(self, tmp_path):
        """Override UPDATE_LOCK_FILE to use a temporary path."""
        path = tmp_path / "state" / "update.lock"
        with patch("deepagents_code.update_check.UPDATE_LOCK_FILE", path):
            yield path

    @pytest.fixture
    def legacy_lock_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Model a lock file left behind by an older session."""
        root = tmp_path / "tools" / "deepagents-code"
        monkeypatch.setattr(sys, "prefix", str(root))
        snapshot = _paths._capture_paths(
            str(tmp_path / "profile"), launch_home=tmp_path
        )
        monkeypatch.setattr(update_check, "PATHS", snapshot)
        legacy = root.parent / f".{root.name}.deepagents-code-locks" / "update.lock"
        legacy.parent.mkdir(parents=True)
        legacy.touch()
        return legacy

    def test_older_process_blocks_new_install(
        self, lock_file: Path, legacy_lock_file: Path
    ) -> None:
        """An older session's lock excludes new sessions throughout migration."""
        from filelock import FileLock

        with self._lock_held_by_subprocess(legacy_lock_file):
            with update_install_lock() as holding:
                assert holding is False
            # A refused attempt must release the new lock too.
            with FileLock(lock_file, timeout=0):
                pass
        with update_install_lock() as holding:
            assert holding is True

    @pytest.mark.parametrize("predicate", ["is_symlink", "is_file"])
    @pytest.mark.parametrize("fallback", [False, True])
    def test_inaccessible_legacy_lock_preserves_working_lock(
        self,
        lock_file: Path,
        legacy_lock_file: Path,
        monkeypatch: pytest.MonkeyPatch,
        predicate: str,
        fallback: bool,
    ) -> None:
        """Legacy discovery errors do not bypass a usable primary or fallback lock."""
        from filelock import FileLock, Timeout

        original = getattr(Path, predicate)

        def inspect(path: Path) -> bool:
            if path == legacy_lock_file:
                raise PermissionError
            return original(path)

        monkeypatch.setattr(Path, predicate, inspect)
        if fallback:
            blocker = lock_file.parent / "blocker"
            blocker.parent.mkdir(parents=True, exist_ok=True)
            blocker.touch()
            monkeypatch.setattr(
                update_check, "UPDATE_LOCK_FILE", blocker / "update.lock"
            )
            monkeypatch.setattr(update_check, "FALLBACK_UPDATE_LOCK_FILE", lock_file)
        with update_install_lock() as holding:
            assert holding is True
            with pytest.raises(Timeout), FileLock(lock_file, timeout=0):
                pass
        with FileLock(lock_file, timeout=0):
            pass

    @pytest.mark.parametrize("raise_in_body", [False, True])
    def test_new_install_holds_and_releases_legacy_lock(
        self, lock_file: Path, legacy_lock_file: Path, raise_in_body: bool
    ) -> None:
        """Older sessions cannot install until the new session exits its body."""
        from filelock import FileLock, Timeout

        expected = (
            pytest.raises(RuntimeError, match="install failed")
            if raise_in_body
            else nullcontext()
        )
        with expected, update_install_lock() as holding:
            assert holding is True
            for path in (lock_file, legacy_lock_file):
                with pytest.raises(Timeout), FileLock(path, timeout=0):
                    pass
            if raise_in_body:
                msg = "install failed"
                raise RuntimeError(msg)
        for path in (lock_file, legacy_lock_file):
            with FileLock(path, timeout=0):
                pass

    def test_older_session_first_update_is_excluded(
        self,
        lock_file: Path,
        legacy_lock_file: Path,
    ) -> None:
        """An existing legacy root reserves even an initially absent update lock."""
        legacy_lock_file.unlink()
        script = (
            "import sys\n"
            "from filelock import FileLock, Timeout\n"
            "try:\n"
            "    with FileLock(sys.argv[1], timeout=0):\n"
            "        sys.exit(1)\n"
            "except Timeout:\n"
            "    sys.exit(0)\n"
        )
        with update_install_lock() as holding:
            assert holding is True
            assert lock_file.exists()
            inode = legacy_lock_file.stat().st_ino
            contender = subprocess.run(
                [sys.executable, "-c", script, str(legacy_lock_file)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert contender.returncode == 0, contender.stderr
        with update_install_lock() as holding:
            assert holding is True
            assert legacy_lock_file.stat().st_ino == inode

    @staticmethod
    @contextmanager
    def _lock_held_by_subprocess(path: Path) -> Iterator[None]:
        """Hold `path` locked in another process for the body's duration.

        Exercises the real cross-process exclusion rather than asserting on a
        patched filelock: the child takes a plain `FileLock` on the same path,
        the way a second `dcode` install would. A context manager so both pipes
        and the child are always cleaned up — a leaked `stdout` raises
        `ResourceWarning`, which `filterwarnings = ["error"]` turns into a
        failure on whichever unrelated test happens to trigger the collection.
        """
        script = (
            "import sys\n"
            "from filelock import FileLock\n"
            "with FileLock(sys.argv[1], timeout=30):\n"
            "    print('held', flush=True)\n"
            "    sys.stdin.readline()\n"
        )
        with subprocess.Popen(
            [sys.executable, "-c", script, str(path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        ) as proc:
            assert proc.stdin is not None
            assert proc.stdout is not None
            try:
                ready = proc.stdout.readline()
                assert ready.strip() == "held", "helper never acquired the lock"
                yield
            finally:
                # Closing stdin ends the child's `readline`, which releases the
                # lock. `kill` on the way out covers a child wedged before it
                # ever read, so a failure here cannot hang the suite.
                try:
                    proc.stdin.close()
                    proc.wait(timeout=30)
                except OSError, subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=30)

    def test_holder_is_granted_the_lock(self, lock_file) -> None:  # noqa: ARG002
        """The first caller may install."""
        with update_install_lock() as holding:
            assert holding is True

    def test_lock_is_released_on_exit(self, lock_file) -> None:  # noqa: ARG002
        """A completed install leaves the lock free for the next one."""
        with update_install_lock() as first:
            assert first is True
        with update_install_lock() as second:
            assert second is True

    def test_lock_is_released_after_an_exception(self, lock_file) -> None:  # noqa: ARG002
        """A failed install must not wedge every later update attempt."""
        msg = "install blew up"

        def _fail_while_holding() -> None:
            with update_install_lock() as holding:
                assert holding is True
                raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match=msg):
            _fail_while_holding()

        with update_install_lock() as retried:
            assert retried is True

    def test_lock_is_not_reentrant(self, lock_file) -> None:  # noqa: ARG002
        """Re-entering must be refused, not silently granted.

        The lock is a plain `threading.Lock` rather than an `RLock` precisely so
        this is refused; swapping in an `RLock` would let one process start a
        second install on top of a running one.
        """
        with update_install_lock() as outer:
            assert outer is True
            with update_install_lock() as inner:
                assert inner is False

    def test_second_thread_is_refused(self, lock_file) -> None:  # noqa: ARG002
        """Two threads in one dcode process must not both install.

        The file lock alone would not catch this: `update_install_lock` builds
        its `FileLock` with `thread_local=False`, so a second thread would be
        handed the same underlying lock. `_UPDATE_INSTALL_THREAD_LOCK` is what
        refuses it.
        """
        second_thread_result: list[bool] = []
        release_holder = threading.Event()
        holder_ready = threading.Event()

        def _hold() -> None:
            with update_install_lock() as holding:
                assert holding is True
                holder_ready.set()
                release_holder.wait(timeout=30)

        holder = threading.Thread(target=_hold)
        holder.start()
        try:
            assert holder_ready.wait(timeout=30), "holder thread never acquired"
            with update_install_lock() as holding:
                second_thread_result.append(holding)
        finally:
            release_holder.set()
            holder.join(timeout=30)

        assert second_thread_result == [False]

    def test_other_process_is_refused_while_lock_is_held(self, lock_file) -> None:
        """A genuinely concurrent dcode process is excluded."""
        with self._lock_held_by_subprocess(lock_file), update_install_lock() as holding:
            assert holding is False

    def test_lock_is_available_once_other_process_exits(self, lock_file) -> None:
        """The winner's install does not lock this machine out afterwards."""
        with self._lock_held_by_subprocess(lock_file):
            pass

        with update_install_lock() as holding:
            assert holding is True

    def test_lock_file_lands_in_the_installation_lock_directory(self) -> None:
        """The production path is installation-scoped, not profile-scoped.

        Checked in a subprocess because the autouse state-dir fixture patches
        `UPDATE_LOCK_FILE` for every test in this suite, so the real value is
        otherwise never asserted anywhere — and a lock file that resolved
        somewhere per-process would exclude nothing.
        """
        probe = (
            "from deepagents_code._paths import PATHS\n"
            "from deepagents_code.update_check import UPDATE_LOCK_FILE\n"
            "print(UPDATE_LOCK_FILE == PATHS.installation.locks_dir / 'update.lock')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )

        assert result.stdout.strip() == "True"

    def test_profiles_share_the_same_update_lock(self, tmp_path: Path) -> None:
        """Two profile homes using this tool environment contend on one lock."""
        probe = (
            "from deepagents_code.update_check import UPDATE_LOCK_FILE\n"
            "print(UPDATE_LOCK_FILE)\n"
        )
        paths = []
        for profile in (tmp_path / "first", tmp_path / "second"):
            env = os.environ.copy()
            env["DEEPAGENTS_HOME"] = str(profile)
            result = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )
            paths.append(result.stdout.strip())

        assert paths[0] == paths[1]
        assert str(tmp_path) not in paths[0]

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
    def test_lock_directory_is_owner_only(self, tmp_path) -> None:
        """A world-writable state dir would let any local user wedge updates."""
        lock_path = tmp_path / "state" / "update.lock"
        with (
            patch("deepagents_code.update_check.UPDATE_LOCK_FILE", lock_path),
            update_install_lock() as holding,
        ):
            assert holding is True

        assert stat.S_IMODE(lock_path.parent.stat().st_mode) == 0o700

    def test_unusable_lock_directory_fails_open(self, tmp_path, caplog) -> None:
        """Only an unusable *pair* of lock locations may disable the lock.

        An unwritable installation directory alone now falls back to the
        profile (see `TestUpdateLockLocationFallback`), so both must be
        unusable before updates proceed unserialized.
        """
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        fallback_blocker = tmp_path / "fallback-blocker"
        fallback_blocker.write_text("not a directory", encoding="utf-8")
        with (
            patch(
                "deepagents_code.update_check.UPDATE_LOCK_FILE",
                blocker / "update.lock",
            ),
            patch(
                "deepagents_code.update_check.FALLBACK_UPDATE_LOCK_FILE",
                fallback_blocker / "update.lock",
            ),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
            update_install_lock() as holding,
        ):
            assert holding is True

        assert "could not create" in caplog.text

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
    def test_unchmodable_directory_still_locks(self, lock_file, caplog) -> None:
        """A `chmod` refusal is a hardening failure, not a locking failure.

        CIFS/exFAT mounts routinely refuse `chmod` while locking works fine.
        Treating that as unusable would fail open on every launch forever.
        """
        with (
            patch.object(Path, "chmod", side_effect=PermissionError("read-only")),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
            update_install_lock() as holding,
        ):
            assert holding is True

        assert "Could not restrict permissions" in caplog.text
        # The lock was genuinely taken, so a concurrent holder is still refused.
        with self._lock_held_by_subprocess(lock_file), update_install_lock() as second:
            assert second is False

    def test_unacquirable_lock_fails_open(self, lock_file, caplog) -> None:  # noqa: ARG002
        """`flock` refused by the OS must not disable updates permanently.

        The realistic trigger — an NFS/SMB home directory, or a lock file left
        root-owned by a `sudo dcode` — is permanent, so failing closed would
        mean this machine never self-updates again. Distinct from the `Timeout`
        branch directly above it in the source, which must keep yielding
        `False`.
        """
        with (
            patch(
                "filelock.FileLock.acquire",
                side_effect=PermissionError("flock refused"),
            ),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
            update_install_lock() as holding,
        ):
            assert holding is True

        assert "could not acquire" in caplog.text

    def test_failed_release_is_logged_and_does_not_propagate(
        self,
        lock_file,  # noqa: ARG002
        caplog,
    ) -> None:
        """A release failure must not mask the install's own outcome.

        It must still be logged: `UnixFileLock._release` drops its fd handle
        before unlocking, so a raising `flock` leaks an fd that still holds the
        lock, and every later attempt in the session reports a phantom
        concurrent install. Without the log that is undiagnosable.
        """
        # A real lock would also call the failing release from its destructor,
        # leaking the lock and emitting an unraisable-exception warning.
        lock = MagicMock()
        lock.release.side_effect = OSError("unlock failed")
        with (
            patch("filelock.FileLock", return_value=lock),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
            update_install_lock() as holding,
        ):
            assert holding is True

        assert "Failed to release the update lock" in caplog.text

    def test_missing_filelock_fails_open(self, lock_file, caplog) -> None:  # noqa: ARG002
        """A clobbered `site-packages` must not raise out of the lock.

        A self-upgrade replaces the environment this process imports from, so
        this is the one function that has to survive it. Callers treat any
        exception here as an update failure.
        """
        with (
            patch.dict(sys.modules, {"filelock": None}),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
            update_install_lock() as holding,
        ):
            assert holding is True

        assert "filelock is unavailable" in caplog.text


@pytest.mark.usefixtures("posix_host")
class TestUpgradeInstallCommand:
    """Direct coverage for the receipt-aware unpinned-upgrade command builder.

    `perform_upgrade`'s uv path delegates to `upgrade_install_command`, but its
    tests stub `_uv_tool_python`/`_uv_tool_with_packages` to empty, so the
    `--python` and `--with` assembly branches are never exercised through this
    function there. The structurally-similar `dependency_refresh_command` has
    its own coverage, but it is a different function — a `shlex.quote` slip in
    this builder would pass every `perform_upgrade` test. These pin the command
    string end-to-end against a real receipt.
    """

    def test_unpinned_bare_command(self, tmp_path, monkeypatch) -> None:
        """No extras, no `--with`, no recorded python → the bare unpinned form.

        The version pin is *always* stripped (unlike `dependency_refresh_command`),
        because clearing a stale receipt pin is the entire point of routing
        `/update` through this builder.
        """
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.extras_info.installed_extra_names",
            return_value=frozenset(),
        ):
            assert upgrade_install_command() == "uv tool install -U deepagents-code"

    def test_pins_target_version_when_requested(self, tmp_path, monkeypatch) -> None:
        """Target pins prevent prerelease dependency mode from floating the app."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.update_check._uv_tool_selected_extras",
            return_value=frozenset({"openai"}),
        ):
            assert upgrade_install_command(
                version="1.1.0",
                include_prereleases=True,
            ) == (
                "uv tool install -U 'deepagents-code[openai]==1.1.0' --prerelease allow"
            )

    def test_preserves_extras_and_prerelease(self, tmp_path, monkeypatch) -> None:
        """Installed extras survive the unpinned reinstall; prerelease opt-in too."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.update_check._uv_tool_selected_extras",
            return_value=frozenset({"quickjs", "nvidia"}),
        ):
            assert upgrade_install_command(include_prereleases=True) == (
                "uv tool install -U 'deepagents-code[nvidia,quickjs]' "
                "--prerelease allow"
            )

    def test_targeted_flags_take_precedence_over_global_allow(
        self, tmp_path, monkeypatch
    ) -> None:
        """Constraints + strategy win over the `include_prereleases` global allow.

        In the real `perform_upgrade` flow the targeted-pins path and the
        `include_prereleases` channel are mutually exclusive, so this guards the
        documented precedence directly: even with `include_prereleases=True`, a
        supplied constraints file and strategy must emit the scoped form and
        never a global `--prerelease allow`.
        """
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.extras_info.installed_extra_names",
            return_value=frozenset(),
        ):
            cmd = upgrade_install_command(
                include_prereleases=True,
                constraints_path=Path("/tmp/pins.txt"),
                prerelease_strategy="if-necessary-or-explicit",
            )
        assert "--constraints /tmp/pins.txt" in cmd
        assert "--prerelease if-necessary-or-explicit" in cmd
        assert "--prerelease allow" not in cmd

    def test_quotes_constraints_path_with_spaces(self, tmp_path, monkeypatch) -> None:
        """A constraints path containing spaces is shell-quoted, not word-split.

        Every production path reaches this builder with a `mkstemp` path that has
        no spaces, so a dropped `shlex.quote` would only surface on a temp dir
        containing a space. Lock it explicitly.
        """
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        spaced = tmp_path / "dir with space" / "pins.txt"
        with patch(
            "deepagents_code.extras_info.installed_extra_names",
            return_value=frozenset(),
        ):
            cmd = upgrade_install_command(
                constraints_path=spaced,
                prerelease_strategy="if-necessary-or-explicit",
            )
        assert f"--constraints {shlex.quote(str(spaced))}" in cmd
        assert f"--constraints {spaced}" not in cmd

    def test_preserves_with_packages(self, tmp_path, monkeypatch) -> None:
        """Packages installed via `--with` must survive the unpinned reinstall."""
        _write_uv_receipt(
            tmp_path,
            (
                '{ name = "deepagents-code" }, '
                '{ name = "langchain-custom" }, '
                '{ name = "langchain.another_provider" }'
            ),
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.extras_info.installed_extra_names",
            return_value=frozenset(),
        ):
            assert upgrade_install_command() == (
                "uv tool install -U deepagents-code "
                "--with langchain-custom --with langchain.another_provider"
            )

    def test_quotes_uv_python(self, tmp_path, monkeypatch) -> None:
        """A recorded interpreter path with spaces is shell-quoted, not split.

        This is the branch `perform_upgrade`'s tests never reach (they stub
        `_uv_tool_python` to `None`). A dropped `shlex.quote` here would shell
        out to a broken, word-split `--python` argument.
        """
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code" }, { name = "langchain-custom" }',
            python="/opt/Python 3.13/bin/python",
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with patch(
            "deepagents_code.extras_info.installed_extra_names",
            return_value=frozenset(),
        ):
            assert upgrade_install_command() == (
                "uv tool install -U --python '/opt/Python 3.13/bin/python' "
                "deepagents-code --with langchain-custom"
            )

    def test_propagates_extras_introspection_error(self, tmp_path, monkeypatch) -> None:
        """Unreadable extras metadata propagates rather than silently dropping.

        `perform_upgrade` refuses the upgrade rather than dropping extras;
        the builder surfaces the failure for that safe caller decision.
        """
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with (
            patch(
                "deepagents_code.update_check._uv_tool_receipt_data",
                return_value={},
            ),
            patch(
                "deepagents_code.update_check._uv_tool_selected_extras",
                side_effect=ExtrasIntrospectionError("metadata unreadable"),
            ),
            pytest.raises(ExtrasIntrospectionError),
        ):
            upgrade_install_command()

    def test_invalid_metadata_extra_reraised_as_introspection_error(
        self, tmp_path, monkeypatch
    ) -> None:
        """A malformed extra name from metadata surfaces as the typed error.

        `_dcode_extras_requirement` raises a bare `ValueError` on a PEP
        508-invalid extra name. Since the extras here come from the
        distribution's own metadata, such a name signals malformed metadata —
        the builder re-raises it as `ExtrasIntrospectionError` so `perform_upgrade`
        refuses the upgrade through its typed error handling rather than a broad
        `ValueError` catch that could also mask an unrelated builder bug.
        """
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with (
            patch(
                "deepagents_code.update_check._uv_tool_receipt_data",
                return_value={},
            ),
            patch(
                "deepagents_code.update_check._uv_tool_selected_extras",
                return_value=frozenset({"not a valid extra"}),
            ),
            pytest.raises(ExtrasIntrospectionError),
        ):
            upgrade_install_command()


class TestParseDependencyChanges:
    """`parse_dependency_changes` collapses uv's env diff into changes."""


class TestFormatDependencyChanges:
    """`format_dependency_changes` renders an aligned summary."""


class TestDependencyChangeKind:
    """`DependencyChange.kind` classifies the three legal shapes."""


class TestDependencyChangeAnnotations:
    """`parse_dependency_changes` tolerates uv's source annotations."""


class TestDependencyRefreshSupported:
    """`dependency_refresh_supported` gates the dependency-only refresh."""


@pytest.mark.usefixtures("posix_host")
class TestInstallExtraCommand:
    """`install_extra_command` builds the promoted install-script string."""

    def test_installed_extra_names_missing_distribution_returns_empty(self) -> None:
        """Display-only introspection stays forgiving when metadata is absent."""
        assert installed_extra_names("does-not-exist-pkg-xyz-abc") == set()

    def test_install_extra_command_ignores_missing_distribution(self) -> None:
        """Display-only commands tolerate missing distribution metadata."""
        assert (
            install_extra_command("quickjs", distribution_name="missing-dcode-test")
            == "curl -LsSf https://langch.in/dcode | "
            "DEEPAGENTS_CODE_EXTRAS=quickjs bash"
        )

    def test_no_installed_extras_from_clean_metadata(
        self, tmp_path, monkeypatch
    ) -> None:
        """Clean metadata with no installed optional deps is distinct from failure."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        _write_dist_info(
            tmp_path,
            "deepagents-code",
            requires=('definitely-absent-dcode-test-quickjs-xyz; extra == "quickjs"',),
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.syspath_prepend(str(tmp_path))

        assert installed_extra_names("deepagents-code") == set()
        assert (
            install_extra_command("quickjs") == "curl -LsSf https://langch.in/dcode | "
            "DEEPAGENTS_CODE_EXTRAS=quickjs bash"
        )

    def test_install_extra_command_preserves_detected_extras(
        self, tmp_path, monkeypatch
    ) -> None:
        """Install-script guidance keeps existing extras when metadata reveals them."""
        _write_dist_info(tmp_path, "definitely-present-dcode-test-nvidia")
        _write_dist_info(
            tmp_path,
            "deepagents-code",
            requires=(
                'definitely-present-dcode-test-nvidia; extra == "nvidia"',
                'definitely-absent-dcode-test-quickjs-xyz; extra == "quickjs"',
            ),
        )
        monkeypatch.syspath_prepend(str(tmp_path))

        assert installed_extra_names("deepagents-code") == {"nvidia"}
        assert (
            install_extra_command("quickjs") == "curl -LsSf https://langch.in/dcode | "
            "DEEPAGENTS_CODE_EXTRAS=nvidia,quickjs bash"
        )

    def test_recovery_command_preserves_uv_receipt_context(
        self, tmp_path, monkeypatch
    ) -> None:
        """UV recovery guidance matches the automatic context-preserving install."""
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["nvidia"] }, '
            '{ name = "langchain-custom" }',
            python="/opt/Python 3.13/bin/python",
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.setattr(
            "deepagents_code.update_check.detect_install_method", lambda: "uv"
        )

        assert install_extra_recovery_command("quickjs") == (
            "uv tool install --reinstall -U --python '/opt/Python 3.13/bin/python' "
            f"'deepagents-code[nvidia,quickjs]=={__version__}' "
            "--with langchain-custom --prerelease allow"
        )

    def test_recovery_command_uses_script_for_non_uv_without_receipt(
        self, tmp_path, monkeypatch
    ) -> None:
        """Unsupported install recovery does not require uv receipt introspection."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }, "bad"')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.setattr(
            "deepagents_code.update_check.detect_install_method", lambda: "other"
        )
        monkeypatch.setattr(
            "deepagents_code.extras_info.installed_extra_names",
            lambda _distribution_name="deepagents-code": set(),
        )

        assert install_extra_recovery_command("quickjs") == (
            "curl -LsSf https://langch.in/dcode | DEEPAGENTS_CODE_EXTRAS=quickjs bash"
        )

    def test_uv_install_extra_command_preserves_installed_extras(
        self, tmp_path, monkeypatch
    ) -> None:
        """Installing a new extra keeps already-selected extras selected."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code", extras = ["nvidia"] }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        assert _install_extra_uv_tool_command(
            "baseten", distribution_name="deepagents-code"
        ) == (
            "uv tool install --reinstall -U "
            f"'deepagents-code[baseten,nvidia]=={__version__}' --prerelease allow"
        )

    def test_uv_install_extra_command_dedupes_existing_extra(
        self, tmp_path, monkeypatch
    ) -> None:
        """Installing an already-selected extra does not duplicate it."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code", extras = ["nvidia"] }')
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        assert _install_extra_uv_tool_command(
            "nvidia", distribution_name="deepagents-code"
        ) == (
            "uv tool install --reinstall -U "
            f"'deepagents-code[nvidia]=={__version__}' --prerelease allow"
        )

    def test_uv_install_extra_command_preserves_receipt_python_and_with_packages(
        self, tmp_path, monkeypatch
    ) -> None:
        """Installing an extra preserves the uv tool interpreter and `--with` deps."""
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["nvidia"] }, '
            '{ name = "langchain-custom" }',
            python="/opt/Python 3.13/bin/python",
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        command = _install_extra_uv_tool_command(
            "baseten", distribution_name="deepagents-code"
        )

        assert command == (
            "uv tool install --reinstall -U --python '/opt/Python 3.13/bin/python' "
            f"'deepagents-code[baseten,nvidia]=={__version__}' "
            "--with langchain-custom --prerelease allow"
        )

    def test_sorts_extras_deterministically(self) -> None:
        assert (
            install_extras_command({"quickjs", "baseten", "nvidia"})
            == "curl -LsSf https://langch.in/dcode | "
            "DEEPAGENTS_CODE_EXTRAS=baseten,nvidia,quickjs bash"
        )

    def test_uv_install_extra_command_preserves_composite_extras(
        self, tmp_path, monkeypatch
    ) -> None:
        """A composite extra selected in the receipt survives the reinstall.

        `installed_extra_names` filtered composites out because build backends
        flatten them in metadata. The receipt records the requirement as the user
        wrote it, so `all-providers` must be echoed back — dropping it would
        deselect every provider it expands to.
        """
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["all-providers"] }',
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        assert _install_extra_uv_tool_command(
            "daytona", distribution_name="deepagents-code"
        ) == (
            "uv tool install --reinstall -U "
            f"'deepagents-code[all-providers,daytona]=={__version__}' "
            "--prerelease allow"
        )

    def test_uv_install_extra_command_refuses_invalid_receipt_extras(
        self, tmp_path, monkeypatch
    ) -> None:
        """A malformed receipt must not drop selected extras.

        The selected set drives the rebuilt requirement, so an unreadable
        receipt has to fail closed rather than silently reinstall a plain
        `deepagents-code` and deselect everything the user asked for.
        """
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["not a valid extra"] }',
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        with pytest.raises(ToolRequirementIntrospectionError, match="invalid extras"):
            _install_extra_uv_tool_command(
                "quickjs", distribution_name="deepagents-code"
            )


class TestSafeInstallExtraRecoveryCommand:
    """`safe_install_extra_recovery_command` guards recovery-hint call sites."""

    def test_returns_recovery_command_on_success(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "deepagents_code.update_check.install_extra_recovery_command",
            lambda _extra: "uv tool install recovery",
        )
        assert (
            safe_install_extra_recovery_command("quickjs", fallback="fallback cmd")
            == "uv tool install recovery"
        )

    def test_falls_back_on_value_error(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "deepagents_code.update_check.install_extra_recovery_command",
            MagicMock(side_effect=ValueError("bad extra")),
        )
        assert (
            safe_install_extra_recovery_command("quickjs", fallback="fallback cmd")
            == "fallback cmd"
        )

    def test_falls_back_on_introspection_error(self, monkeypatch) -> None:
        monkeypatch.setattr(
            "deepagents_code.update_check.install_extra_recovery_command",
            MagicMock(side_effect=ExtrasIntrospectionError("metadata unreadable")),
        )
        assert (
            safe_install_extra_recovery_command("quickjs", fallback="fallback cmd")
            == "fallback cmd"
        )

    def test_falls_back_on_unexpected_error(self, monkeypatch) -> None:
        """Unexpected recovery errors must not escape the helper."""
        monkeypatch.setattr(
            "deepagents_code.update_check.install_extra_recovery_command",
            MagicMock(side_effect=RuntimeError("metadata broken")),
        )
        assert (
            safe_install_extra_recovery_command("quickjs", fallback="fallback cmd")
            == "fallback cmd"
        )


class TestEditableExtraHint:
    """`editable_extra_hint` is the shared editable-install action hint."""

    def test_contains_uv_command_and_bracketed_extra(self) -> None:
        hint = editable_extra_hint("quickjs")
        assert "uv tool install --editable" in hint
        assert "--with 'deepagents-code[quickjs]'" in hint

    def test_extra_is_interpolated_into_brackets(self) -> None:
        # The bracket fragment is load-bearing — Rich-markup call sites
        # must `escape()` this output, so the bracketed extra must always
        # be present in the hint (callers rely on this contract).
        assert "[fireworks]" in editable_extra_hint("fireworks")


@pytest.mark.usefixtures("posix_host")
class TestInstallPackageCommand:
    """`install_package_command` builds a uv tool package install string."""

    def test_preserves_receipt_python_and_with_packages(
        self, tmp_path, monkeypatch
    ) -> None:
        """Adding a package keeps uv receipt interpreter and `--with` packages."""
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["nvidia"] }, '
            '{ name = "langchain-first" }',
            python="/opt/Python 3.13/bin/python",
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        command = install_package_command(
            "langchain-second", distribution_name="deepagents-code"
        )

        assert command == (
            "uv tool install --reinstall -U --python '/opt/Python 3.13/bin/python' "
            f"'deepagents-code[nvidia]=={__version__}' --with langchain-first "
            "--with langchain-second --prerelease allow"
        )

    def test_does_not_duplicate_existing_receipt_package(
        self, tmp_path, monkeypatch
    ) -> None:
        """Reinstalling an existing package does not emit duplicate `--with` args."""
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code" }, { name = "langchain-custom" }',
        )
        _write_dist_info(tmp_path, "deepagents-code")
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.syspath_prepend(str(tmp_path))

        command = install_package_command(
            "LangChain_Custom", distribution_name="deepagents-code"
        )

        assert command == (
            "uv tool install --reinstall -U "
            f"deepagents-code=={__version__} --with langchain-custom "
            "--prerelease allow"
        )

    def test_pins_prerelease_app_version(self, tmp_path, monkeypatch) -> None:
        """Adding a package to a pre-release install keeps that exact app version."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        _write_dist_info(tmp_path, "deepagents-code")
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.syspath_prepend(str(tmp_path))

        with patch("deepagents_code.update_check.__version__", "1.0.0a1"):
            command = install_package_command(
                "langchain-custom", distribution_name="deepagents-code"
            )

        assert command == (
            "uv tool install --reinstall -U deepagents-code==1.0.0a1 "
            "--with langchain-custom --prerelease allow"
        )

    def test_stable_install_pins_app_and_allows_prerelease_deps(
        self, tmp_path, monkeypatch
    ) -> None:
        """A stable app reinstall keeps the app pinned while allowing rc deps."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        _write_dist_info(tmp_path, "deepagents-code")
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.syspath_prepend(str(tmp_path))

        with patch("deepagents_code.update_check.__version__", "1.0.0"):
            command = install_package_command(
                "langchain-custom", distribution_name="deepagents-code"
            )

        assert command == (
            "uv tool install --reinstall -U deepagents-code==1.0.0 "
            "--with langchain-custom --prerelease allow"
        )

    def test_appends_new_with_package_after_sorted_receipt_packages(
        self, tmp_path, monkeypatch
    ) -> None:
        """A new `--with` package is appended after preserved ones, not re-sorted.

        Preserved receipt packages come back sorted, and the new package is
        appended afterward regardless of where it would sort. Using a new name
        (`langchain-alpha`) that sorts *before* the receipt's (`langchain-zeta`)
        distinguishes this append-after-preserved contract from a plain
        alphabetical sort of the union, which the same-order cases cannot.
        """
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code" }, { name = "langchain-zeta" }',
        )
        _write_dist_info(tmp_path, "deepagents-code")
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.syspath_prepend(str(tmp_path))

        command = install_package_command(
            "langchain-alpha", distribution_name="deepagents-code"
        )

        assert command == (
            "uv tool install --reinstall -U "
            f"deepagents-code=={__version__} --with langchain-zeta "
            "--with langchain-alpha --prerelease allow"
        )

    def test_unpreservable_receipt_with_requirement_raises(
        self, tmp_path, monkeypatch
    ) -> None:
        """A `--with` requirement uv can't re-express by name aborts the build.

        Exercises the `unsupported_keys` arm through `install_package_command`'s
        newly-added receipt read: a source-pinned `--with` entry (e.g. an
        editable install) carries keys beyond `name`, so it cannot be safely
        re-expressed as a `--with <name>` and must raise rather than be silently
        dropped from the rebuilt command.
        """
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code" }, '
            '{ name = "langchain-custom", editable = true }',
        )
        _write_dist_info(tmp_path, "deepagents-code")
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        monkeypatch.syspath_prepend(str(tmp_path))

        with pytest.raises(
            ToolRequirementIntrospectionError,
            match="cannot be preserved automatically",
        ):
            install_package_command(
                "langchain-new", distribution_name="deepagents-code"
            )

    def test_refuses_invalid_receipt_extras(self, tmp_path, monkeypatch) -> None:
        """A malformed receipt must not drop selected extras."""
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["not a valid extra"] }',
        )
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        with pytest.raises(ToolRequirementIntrospectionError, match="invalid extras"):
            install_package_command(
                "langchain-custom", distribution_name="deepagents-code"
            )

    def test_refuses_missing_receipt(self, tmp_path, monkeypatch) -> None:
        """Reinstalls must not drop extras when the receipt is unavailable."""
        monkeypatch.setattr("sys.prefix", str(tmp_path))

        with pytest.raises(
            ToolRequirementIntrospectionError, match="receipt not found"
        ):
            install_package_command(
                "langchain-custom", distribution_name="deepagents-code"
            )


@pytest.mark.usefixtures("posix_host")
class TestPerformInstallExtra:
    """`perform_install_extra` execution paths."""

    @pytest.mark.parametrize(
        ("method", "needle"),
        [
            ("brew", "Homebrew install detected"),
            ("other", "Unsupported install method detected"),
        ],
    )
    async def test_non_uv_install_refuses_before_reading_uv_receipt(
        self,
        method: InstallMethod,
        needle: str,
        tmp_path,
        monkeypatch,
    ) -> None:
        """Unsupported install guidance wins over uv receipt introspection errors."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }, "bad"')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        # Isolate from the host's installed extras so the script command is
        # deterministic — install_extra_command merges real distribution
        # metadata, which would otherwise leak the dev env's extras in.
        monkeypatch.setattr(
            "deepagents_code.extras_info.installed_extra_names",
            lambda _distribution_name="deepagents-code": set(),
        )
        with patch(
            "deepagents_code.update_check.detect_install_method",
            return_value=method,
        ):
            success, output, _safe, _deferred = await perform_install_extra("quickjs")
        assert success is False
        assert needle in output
        assert "ToolRequirementIntrospectionError" not in output
        assert "curl -LsSf https://langch.in/dcode" in output
        assert "DEEPAGENTS_CODE_EXTRAS=quickjs bash" in output

    async def test_uv_install_runs(self, tmp_path) -> None:
        """`uv` method runs the subprocess and returns success."""
        log_path = tmp_path / "install.log"
        # Inject a no-op command in place of the real uv tool install so the
        # subprocess actually exits 0 without touching the environment.
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.update_check._install_extra_uv_tool_command",
                return_value="printf 'ok\\n'",
            ),
        ):
            success, output, _safe, _deferred = await perform_install_extra(
                "quickjs", log_path=log_path
            )
        assert success is True
        assert output == "ok"

    async def test_uv_receipt_failure_is_reported(self, tmp_path, monkeypatch) -> None:
        """A malformed uv receipt is reported instead of dropping install context."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }, "bad"')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.extras_info.installed_extra_names",
                return_value=frozenset(),
            ),
        ):
            success, output, _safe, _deferred = await perform_install_extra("quickjs")
        assert success is False
        assert "ToolRequirementIntrospectionError" in output
        assert "non-table requirement" in output

    async def test_contended_lock_skips_receipt_read_and_subprocess(self) -> None:
        """A concurrent mutation wins before this install reads the receipt."""
        command = MagicMock()
        run = AsyncMock()
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.update_check.update_install_lock",
                return_value=nullcontext(False),
            ),
            patch(
                "deepagents_code.update_check._install_extra_uv_tool_command",
                command,
            ),
            patch("deepagents_code.update_check._run_install_subprocess", run),
        ):
            outcome = await perform_install_extra("quickjs")

        assert isinstance(outcome, ExtraInstallOutcome)
        assert outcome.success is False
        assert "already running" in outcome.output
        assert outcome.manual_recovery_safe is False
        command.assert_not_called()
        run.assert_not_awaited()

    async def test_lock_wraps_command_generation_and_subprocess(self) -> None:
        """Receipt inspection and the rebuild share one lock hold."""
        events: list[str] = []

        @contextmanager
        def lock() -> Iterator[bool]:
            events.append("acquire")
            try:
                yield True
            finally:
                events.append("release")

        def command(_extra: str) -> str:
            events.append("command")
            return "uv tool install safe-command"

        def run_subprocess(*_args: object, **_kwargs: object) -> tuple[bool, str]:
            events.append("run")
            return True, "installed"

        run = AsyncMock(side_effect=run_subprocess)
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch("deepagents_code.update_check.update_install_lock", lock),
            patch(
                "deepagents_code.update_check._install_extra_uv_tool_command",
                side_effect=command,
            ),
            patch("deepagents_code.update_check._run_install_subprocess", run),
        ):
            success, output, _safe, _deferred = await perform_install_extra("quickjs")

        assert (success, output) == (True, "installed")
        assert events == ["acquire", "command", "run", "release"]


class TestIsValidPackageName:
    """`is_valid_package_name` accepts PEP 508 names, rejects the rest."""

    def test_rejects_option_injection_leading_dash(self) -> None:
        """A leading dash would smuggle uv options into `--with <name>`.

        The command is `uv tool install --reinstall -U deepagents-code==<version>
        --with <name>`; a name
        like `-rreqs.txt` or `--editable` would be parsed by uv as a flag, not a
        package. The validator must reject these regardless of `--force`/`--yes`.
        """
        assert not is_valid_package_name("-rreqs.txt")
        assert not is_valid_package_name("--force")
        assert not is_valid_package_name("-e.")


class TestEditablePackageHint:
    """`editable_package_hint` names the package without a raw `uv` command."""


@pytest.mark.usefixtures("posix_host")
class TestPerformInstallPackage:
    """`perform_install_package` execution paths."""

    async def test_uv_install_runs(self, tmp_path) -> None:
        """`uv` method runs the subprocess and returns success."""
        log_path = tmp_path / "install.log"
        # Inject a no-op command in place of the real uv tool install so the
        # subprocess actually exits 0 without touching the environment.
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.update_check.install_package_command",
                return_value="printf 'ok\\n'",
            ),
        ):
            success, output, _deferred = await perform_install_package(
                "langchain-custom", log_path=log_path
            )
        assert success is True
        assert output == "ok"

    async def test_extras_introspection_failure_is_reported_and_logged(
        self, caplog
    ) -> None:
        """Unreadable distribution metadata surfaces as a reported, logged error.

        Guards the `ExtrasIntrospectionError` arm distinctly from the
        `ValueError` arm: a narrowing back to `except ValueError` would let the
        error escape unhandled, and dropping the log would erase the only
        breadcrumb for what is an environment-corruption signal.
        """
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.update_check._uv_tool_receipt_data",
                return_value={},
            ),
            patch(
                "deepagents_code.update_check._uv_tool_selected_extras",
                side_effect=ExtrasIntrospectionError("metadata unreadable"),
            ),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
        ):
            success, output, _deferred = await perform_install_package(
                "langchain-custom"
            )
        assert success is False
        assert "ExtrasIntrospectionError" in output
        assert "metadata unreadable" in output
        assert "introspect installed extras" in caplog.text

    async def test_uv_receipt_failure_is_reported_and_logged(
        self, tmp_path, monkeypatch, caplog
    ) -> None:
        """An unreadable uv receipt surfaces as a reported, logged error.

        `install_package_command` now reads the uv tool receipt to preserve the
        interpreter and `--with` packages, so a malformed receipt raises
        `ToolRequirementIntrospectionError`. The executor must report it rather
        than let it escape unhandled — narrowing back to `except
        ExtrasIntrospectionError` would let the error crash the caller.
        """
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }, "bad"')
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.extras_info.installed_extra_names",
                return_value=frozenset(),
            ),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
        ):
            success, output, _deferred = await perform_install_package(
                "langchain-custom"
            )
        assert success is False
        assert "ToolRequirementIntrospectionError" in output
        assert "non-table requirement" in output
        assert "uv receipt" in caplog.text

    async def test_invalid_app_version_is_reported(self, tmp_path, monkeypatch) -> None:
        """A malformed app version pin is reported instead of escaping."""
        _write_uv_receipt(tmp_path, '{ name = "deepagents-code" }')
        _write_dist_info(tmp_path, "deepagents-code")
        monkeypatch.setattr("sys.prefix", str(tmp_path))
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch("deepagents_code.update_check.__version__", "not-a-version"),
        ):
            success, output, _deferred = await perform_install_package(
                "langchain-custom"
            )
        assert success is False
        assert "ValueError" in output
        assert "Invalid deepagents-code version" in output

    async def test_contended_lock_skips_receipt_read_and_subprocess(self) -> None:
        """A concurrent mutation wins before this install reads the receipt."""
        command = MagicMock()
        run = AsyncMock()
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch(
                "deepagents_code.update_check.update_install_lock",
                return_value=nullcontext(False),
            ),
            patch("deepagents_code.update_check.install_package_command", command),
            patch("deepagents_code.update_check._run_install_subprocess", run),
        ):
            success, output, _deferred = await perform_install_package(
                "langchain-custom"
            )

        assert success is False
        assert "already running" in output
        command.assert_not_called()
        run.assert_not_awaited()

    async def test_lock_wraps_command_generation_and_subprocess(self) -> None:
        """Receipt inspection and the package rebuild share one lock hold."""
        events: list[str] = []

        @contextmanager
        def lock() -> Iterator[bool]:
            events.append("acquire")
            try:
                yield True
            finally:
                events.append("release")

        def command(_package: str) -> str:
            events.append("command")
            return "uv tool install safe-command"

        def run_subprocess(*_args: object, **_kwargs: object) -> tuple[bool, str]:
            events.append("run")
            return True, "installed"

        run = AsyncMock(side_effect=run_subprocess)
        with (
            patch(
                "deepagents_code.update_check.detect_install_method",
                return_value="uv",
            ),
            patch(
                "deepagents_code.update_check.shutil.which",
                return_value="/usr/bin/uv",
            ),
            patch("deepagents_code.update_check.update_install_lock", lock),
            patch(
                "deepagents_code.update_check.install_package_command",
                side_effect=command,
            ),
            patch("deepagents_code.update_check._run_install_subprocess", run),
        ):
            success, output, _deferred = await perform_install_package(
                "langchain-custom"
            )

        assert (success, output) == (True, "installed")
        assert events == ["acquire", "command", "run", "release"]


class TestWindowsInstallDeferral:
    """On Windows, uv cannot replace the running `dcode.exe` and deletes the env."""

    @pytest.fixture
    def windows_uv(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
        _write_uv_receipt(
            tmp_path,
            '{ name = "deepagents-code", extras = ["ollama"] }, '
            '{ name = "langchain-custom" }',
            python="3.13",
        )
        monkeypatch.setattr(update_check.sys, "prefix", str(tmp_path))
        monkeypatch.setattr(update_check, "_is_windows", lambda: True)
        monkeypatch.setattr(update_check, "detect_install_method", lambda: "uv")
        monkeypatch.setattr(update_check.shutil, "which", lambda _name: "uv.exe")
        monkeypatch.setattr(
            update_check, "update_install_lock", lambda: nullcontext(True)
        )
        monkeypatch.setattr(
            update_check, "read_installed_distribution_version", lambda: "1.0.0"
        )
        monkeypatch.setattr(
            "deepagents_code.config._is_editable_install", lambda: False
        )
        run = AsyncMock(return_value=(True, "installed"))
        monkeypatch.setattr(update_check, "_run_install_subprocess", run)
        return run

    @pytest.mark.parametrize(
        ("perform", "requirement"),
        [
            (
                partial(perform_install_extra, "quickjs"),
                f"deepagents-code[ollama,quickjs]=={__version__}",
            ),
            (
                partial(perform_install_package, "six"),
                f"deepagents-code[ollama]=={__version__}",
            ),
            (partial(perform_uninstall_extra, "ollama"), "deepagents-code==1.0.0"),
            (perform_dependency_refresh, f"deepagents-code[ollama]=={__version__}"),
        ],
        ids=["install-extra", "install-package", "uninstall-extra", "refresh"],
    )
    async def test_install_prints_command_instead_of_running_it(
        self,
        windows_uv: AsyncMock,
        perform: Callable[
            ..., Awaitable[InstallOutcome | ExtraInstallOutcome | ExtraRemovalOutcome]
        ],
        requirement: str,
    ) -> None:
        """Nothing runs; the guidance names the receipt-preserving uv command."""
        outcome = await perform()

        assert outcome.success is False
        assert outcome.deferred is True
        windows_uv.assert_not_awaited()
        guidance, command = outcome.output.split("your shell: ")
        assert "Nothing was installed. Quit every dcode session" in guidance
        args = shlex.split(command)
        assert args[:3] == ["uv", "tool", "install"]
        assert requirement in args
        assert args[args.index("--python") + 1] == "3.13"
        assert "langchain-custom" in args
        # cmd.exe would pass single quotes on to uv as part of the requirement.
        assert "'" not in command

    @pytest.mark.usefixtures("windows_uv")
    def test_dry_run_command_is_quoted_for_cmd_and_powershell(self) -> None:
        """The dry run still executes on Windows, through cmd.exe."""
        python = r"C:\Program Files\Python314\python.exe"

        command = dependency_refresh_dry_run_command(version="1.0.0", python=python)

        assert f'--python "{python}"' in command
        assert '"deepagents-code[ollama]==1.0.0"' in command
        assert "'" not in command
        assert shlex.split(command)[5:9] == [
            python,
            "-U",
            "deepagents-code[ollama]==1.0.0",
            "langchain-custom",
        ]


class TestRunInstallSubprocessFailureModes:
    """Failure-mode coverage routed through `perform_install_extra`.

    Exercises the shared `_run_install_subprocess` helper since it has no
    public entry point of its own.
    """

    async def test_terminate_falls_back_to_direct_kill_on_permission_error(
        self,
    ) -> None:
        """When `killpg` is denied, the direct child is still reaped."""
        if os.name != "posix":
            pytest.skip("process groups are POSIX-specific")
        proc = await asyncio.create_subprocess_shell(
            "sleep 30",
            stdin=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        with patch(
            "deepagents_code.update_check.os.killpg",
            side_effect=PermissionError,
        ):
            await _terminate_install_process(proc)

        # The EPERM fallback (`proc.kill()`) must have reaped the child.
        assert proc.returncode is not None

    async def test_terminate_closes_real_subprocess_transport(self) -> None:
        """Cleanup leaves the real subprocess transport closed, not pending.

        A subprocess transport that is merely reaped (`proc.wait()`) but never
        closed lingers until GC. If the event loop has closed by then,
        `BaseSubprocessTransport.__del__` retries the close on a dead loop and
        raises "Event loop is closed" — the `PytestUnraisableExceptionWarning`
        seen in CI. `_terminate_install_process` must close the transport while
        the loop is still alive, so it is never `is_closing() == False` on
        return.
        """
        if os.name != "posix":
            pytest.skip("process groups are POSIX-specific")
        proc = await asyncio.create_subprocess_shell(
            "sleep 30",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        await _terminate_install_process(proc)

        assert proc.returncode is not None
        transport = getattr(proc, "_transport", None)
        assert transport is not None
        assert transport.is_closing()


def _mock_sdk_pypi_response(
    releases: Mapping[str, Sequence[Mapping[str, object]]] | None = None,
) -> MagicMock:
    """Build a minimal PyPI response for the `deepagents` SDK.

    The SDK lookup reads from the `releases` map (keyed by version) rather
    than `info.version`, so only that field is required.
    """
    releases_data = (
        {ver: [dict(file) for file in files] for ver, files in releases.items()}
        if releases is not None
        else {}
    )
    resp = MagicMock()
    resp.json.return_value = {"releases": releases_data}
    resp.raise_for_status = MagicMock()
    return resp


class TestGetSdkReleaseTime:
    def test_overwrites_corrupt_cache(self, cache_file) -> None:
        """A corrupt cache JSON must be overwritten, not preserved.

        Regression guard: an earlier implementation skipped the write when
        decoding the existing cache raised, so every call paid the PyPI
        round-trip until the file was deleted by hand.
        """
        cache_file.write_text("{not valid json")
        iso = "2026-04-10T09:30:00Z"
        with patch(
            "requests.get",
            return_value=_mock_sdk_pypi_response(
                releases={"0.5.0": [{"upload_time_iso_8601": iso}]}
            ),
        ):
            assert get_sdk_release_time("0.5.0") == iso

        data = json.loads(cache_file.read_text())
        assert data["sdk_release_times"] == {"0.5.0": iso}


class TestSetAutoUpdate:
    @pytest.fixture
    def config_path(self, tmp_path):
        """Override DEFAULT_CONFIG_PATH to use a temporary file."""
        path = tmp_path / "config.toml"
        with patch("deepagents_code.update_check.DEFAULT_CONFIG_PATH", path):
            yield path


class TestIsAutoUpdateEnabled:
    @pytest.fixture
    def config_path(self, tmp_path):
        """Override DEFAULT_CONFIG_PATH to use a temporary file."""
        path = tmp_path / "config.toml"
        with patch("deepagents_code.update_check.DEFAULT_CONFIG_PATH", path):
            yield path

    def test_false_for_version_control_install(self, config_path, monkeypatch) -> None:
        """A git install never auto-updates, even when the setting is on.

        An index upgrade would replace the chosen branch with the published
        release, so the opt-in must not apply.
        """
        config_path.write_text("[update]\nauto_update = true\n", encoding="utf-8")
        monkeypatch.setenv("DEEPAGENTS_CODE_AUTO_UPDATE", "1")
        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            patch(
                "deepagents_code.config._get_vcs_install_source",
                return_value=_VCS_SOURCE,
            ),
        ):
            assert is_auto_update_enabled() is False

    def test_corrupt_config_fails_closed(
        self, config_path, monkeypatch, caplog
    ) -> None:
        """A present-but-corrupt config disables auto-update despite the default.

        The opt-out default is `True`, but a corrupt `config.toml` may hold an
        explicit `auto_update = false`. Silently re-enabling auto-update (which
        upgrades and re-execs) over an unreadable opt-out would be worse than
        skipping, so a parse error must fail closed rather than fall through to
        the default.
        """
        config_path.write_text("this = is not [valid toml", encoding="utf-8")
        monkeypatch.delenv("DEEPAGENTS_CODE_AUTO_UPDATE", raising=False)
        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
        ):
            assert is_auto_update_enabled() is False
        assert "disabling auto-update" in caplog.text

    def test_malformed_update_section_fails_closed(
        self, config_path, monkeypatch, caplog
    ) -> None:
        """A non-table `update` value disables auto-update without raising."""
        config_path.write_text("update = false\n", encoding="utf-8")
        monkeypatch.delenv("DEEPAGENTS_CODE_AUTO_UPDATE", raising=False)
        with (
            patch("deepagents_code.config._is_editable_install", return_value=False),
            caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"),
        ):
            assert is_auto_update_enabled() is False
        assert "disabling auto-update" in caplog.text

    @pytest.mark.parametrize(
        "user_toml",
        ["not [ valid toml", "update = false\n"],
        ids=["corrupt-file", "non-table-update"],
    )
    @pytest.mark.parametrize("higher_source", ["managed", "environment"])
    def test_higher_priority_enablement_survives_unreadable_user_config(
        self,
        config_path,
        tmp_path,
        monkeypatch,
        user_toml,
        higher_source,
    ) -> None:
        """A broken user layer cannot override a higher-priority opt-in."""
        from deepagents_code.configuration import service

        config_path.write_text(user_toml, encoding="utf-8")
        monkeypatch.delenv("DEEPAGENTS_CODE_AUTO_UPDATE", raising=False)
        if higher_source == "managed":
            managed = tmp_path / "managed.toml"
            managed.write_text(
                "[update]\nauto_update = true\n",
                encoding="utf-8",
            )
            redirect_managed_config(monkeypatch, managed)
            service.invalidate_config_sources()
        else:
            monkeypatch.setenv("DEEPAGENTS_CODE_AUTO_UPDATE", "1")

        with patch("deepagents_code.config._is_editable_install", return_value=False):
            assert is_auto_update_enabled() is True


class TestUpdateCheckEnvPresence:
    @pytest.fixture
    def config_path(self, tmp_path):
        """Override DEFAULT_CONFIG_PATH to use a temporary file."""
        path = tmp_path / "config.toml"
        with patch("deepagents_code.update_check.DEFAULT_CONFIG_PATH", path):
            yield path

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            pytest.param("1", False, id="set"),
            pytest.param("", True, id="empty"),
        ],
    )
    def test_presence_env_opts_out_when_declared(
        self,
        config_path,
        monkeypatch: pytest.MonkeyPatch,
        raw: str,
        expected: bool,
    ) -> None:
        """A declared presence variable disables checks; a blank one does not."""
        config_path.write_text("", encoding="utf-8")
        monkeypatch.setenv("DEEPAGENTS_CODE_NO_UPDATE_CHECK", raw)

        assert is_update_check_enabled() is expected

    def test_whitespace_only_opt_out_is_rejected_loudly(
        self,
        config_path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An unusable opt-out must not be discarded without saying so.

        The runtime reader once took the raw string's truthiness, so a variable
        that degraded to whitespace disabled checks silently. Resolution now
        treats it as unset, which only stays safe if the rejection is surfaced.
        """
        config_path.write_text("", encoding="utf-8")
        monkeypatch.setenv("DEEPAGENTS_CODE_NO_UPDATE_CHECK", "   ")

        with caplog.at_level(logging.WARNING, logger="deepagents_code.update_check"):
            assert is_update_check_enabled() is True

        assert any("whitespace-only" in record.message for record in caplog.records), (
            "an ignored opt-out must be reported"
        )


class TestAutoUpdateDefaultMigration:
    @pytest.fixture
    def config_path(self, tmp_path):
        """Override DEFAULT_CONFIG_PATH to use a temporary file."""
        path = tmp_path / "config.toml"
        with patch("deepagents_code.update_check.DEFAULT_CONFIG_PATH", path):
            yield path

    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary file."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_implicit_default_announces_once(self, config_path, state_file) -> None:  # noqa: ARG002
        """With no explicit choice, the migration notice fires exactly once."""
        import os

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        assert is_auto_update_explicitly_set() is False
        assert should_announce_auto_update_default() is True
        mark_auto_update_default_acknowledged()
        assert should_announce_auto_update_default() is False

    def test_corrupt_state_refires_notice(self, config_path, state_file) -> None:  # noqa: ARG002
        """A corrupt state file fails open: the one-time notice fires again.

        `_read_update_state` returns `{}` on unreadable JSON, so the
        acknowledgement reads as absent. Re-showing the notice is the safe
        direction (versus silently auto-updating as if it had been seen).
        """
        import os

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        state_file.write_text("{ not valid json", encoding="utf-8")
        assert should_announce_auto_update_default() is True

    def test_corrupt_config_is_not_explicit(self, config_path, state_file) -> None:  # noqa: ARG002
        """A corrupt config reads as 'no explicit choice' for the notice gate.

        `is_auto_update_enabled` fails closed on a corrupt config, so the notice
        gate never re-enables an unreadable opt-out; this documents that
        `is_auto_update_explicitly_set` itself treats an unparseable file as
        absent rather than raising.
        """
        import os

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        config_path.write_text("not [ valid toml", encoding="utf-8")
        assert is_auto_update_explicitly_set() is False

    def test_baseline_acknowledges_implicit_default(
        self,
        config_path,  # noqa: ARG002
        state_file,  # noqa: ARG002
    ) -> None:
        """`_note_install_baseline` pre-acknowledges the implicit-default notice.

        On a fresh install the migration notice has no meaning, so stamping the
        baseline suppresses it.
        """
        import os

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        assert should_announce_auto_update_default() is True
        _note_install_baseline()
        assert should_announce_auto_update_default() is False

    def test_baseline_skips_when_explicitly_set(self, config_path, state_file) -> None:  # noqa: ARG002
        """An explicit preference means no migration scenario, so no stamp.

        With an explicit choice the notice is already suppressed; the baseline
        must not record an acknowledgement. Asserting on state *content* (rather
        than file existence) keeps the test robust to unrelated state another
        code path might write to the same file.
        """
        with patch.dict("os.environ", {"DEEPAGENTS_CODE_AUTO_UPDATE": "1"}):
            _note_install_baseline()
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            assert "auto_update_default_acknowledged" not in state

    def test_baseline_tolerates_write_failure(self, config_path, tmp_path) -> None:  # noqa: ARG002
        """The fresh-install baseline stays fail-soft when the state write fails.

        An unwritable state dir must not crash startup; the stamp is simply
        retried on the next launch (see `should_show_whats_new`).
        """
        import os

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        # Point the state file beneath an existing *file* so the parent
        # `mkdir`/write raises `OSError`, simulating an unwritable state dir.
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        with patch(
            "deepagents_code.update_check.UPDATE_STATE_FILE", blocker / "state.json"
        ):
            _note_install_baseline()  # must not raise

    def test_mark_tolerates_write_failure(self, config_path, tmp_path) -> None:  # noqa: ARG002
        """A failed acknowledgement write returns `False` without raising.

        The notice will re-fire next launch (surfaced to the user), but startup
        must not crash because the state directory is unwritable.
        """
        # Point the state file beneath an existing *file* so the parent
        # `mkdir`/write raises `OSError`, simulating an unwritable state dir.
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        with patch(
            "deepagents_code.update_check.UPDATE_STATE_FILE", blocker / "state.json"
        ):
            assert mark_auto_update_default_acknowledged() is False


class TestStartupAutoUpdateFailureCooldown:
    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary file."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_recent_same_version_skips(self, state_file) -> None:  # noqa: ARG002
        """A recent startup auto-update failure suppresses the same version."""
        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            assert mark_startup_auto_update_failed("2.0.0") is True
        with patch("deepagents_code.update_check.time.time", return_value=101.0):
            assert should_skip_startup_auto_update_after_failure("2.0.0") is True

    def test_different_version_does_not_skip(self, state_file) -> None:  # noqa: ARG002
        """A failure marker is scoped to the failed target version."""
        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            mark_startup_auto_update_failed("2.0.0")
        with patch("deepagents_code.update_check.time.time", return_value=101.0):
            assert should_skip_startup_auto_update_after_failure("2.0.1") is False

    def test_expired_failure_does_not_skip(self, state_file) -> None:  # noqa: ARG002
        """The startup failure cooldown expires after the configured window."""
        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            mark_startup_auto_update_failed("2.0.0")
        with patch(
            "deepagents_code.update_check.time.time",
            return_value=100.0 + CACHE_TTL + 1,
        ):
            assert should_skip_startup_auto_update_after_failure("2.0.0") is False

    def test_clear_removes_matching_failure_marker(self, state_file) -> None:
        """Clearing a matching marker preserves unrelated update state."""
        mark_version_seen("1.0.0")
        mark_startup_auto_update_failed("2.0.0")

        clear_startup_auto_update_failure("2.0.0")

        data = json.loads(state_file.read_text(encoding="utf-8"))
        assert data["seen_version"] == "1.0.0"
        assert "startup_auto_update_failed_version" not in data
        assert "startup_auto_update_failed_at" not in data
        assert "startup_auto_update_deferred" not in data

    def test_deferral_is_recorded_per_version(self, state_file) -> None:  # noqa: ARG002
        """A deferral marker names its version and is replaced by a failure."""
        mark_startup_auto_update_failed("2.0.0", deferred=True)
        assert startup_auto_update_was_deferred("2.0.0") is True
        assert startup_auto_update_was_deferred("2.0.1") is False
        # A deferral is retried once sole, so it starts no cooldown.
        assert should_skip_startup_auto_update_after_failure("2.0.0") is False

        mark_startup_auto_update_failed("2.0.0")
        assert startup_auto_update_was_deferred("2.0.0") is False

    def test_clear_ignores_different_version(self, state_file) -> None:
        """Clearing a different version leaves the failure marker intact."""
        mark_startup_auto_update_failed("2.0.0")

        clear_startup_auto_update_failure("2.0.1")

        data = json.loads(state_file.read_text(encoding="utf-8"))
        assert data["startup_auto_update_failed_version"] == "2.0.0"

    def test_corrupted_timestamp_does_not_skip(self, state_file) -> None:
        """A hand-edited non-numeric timestamp must not crash or skip."""
        state_file.write_text(
            json.dumps(
                {
                    "startup_auto_update_failed_version": "2.0.0",
                    "startup_auto_update_failed_at": "not-a-number",
                }
            ),
            encoding="utf-8",
        )
        assert should_skip_startup_auto_update_after_failure("2.0.0") is False


class TestResumeAutoUpdateGracePeriod:
    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary file."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_first_resume_starts_grace_period(self, state_file) -> None:
        """The first resumed launch records and uses the grace period."""
        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            assert should_defer_startup_auto_update_for_resume() is True

        data = json.loads(state_file.read_text(encoding="utf-8"))
        assert data["resume_auto_update_deferred_at"] == pytest.approx(100.0)

    def test_repeated_resume_does_not_extend_grace_period(self, state_file) -> None:
        """Repeated resumes preserve the first deferral timestamp."""
        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            should_defer_startup_auto_update_for_resume()
        with patch("deepagents_code.update_check.time.time", return_value=200.0):
            assert should_defer_startup_auto_update_for_resume() is True

        data = json.loads(state_file.read_text(encoding="utf-8"))
        assert data["resume_auto_update_deferred_at"] == pytest.approx(100.0)

    def test_expired_grace_period_runs_update_path(self, state_file) -> None:  # noqa: ARG002
        """Resume-only use stops bypassing startup updates after seven days."""
        from deepagents_code.update_check import RESUME_AUTO_UPDATE_GRACE_PERIOD

        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            should_defer_startup_auto_update_for_resume()
        with patch(
            "deepagents_code.update_check.time.time",
            return_value=100.0 + RESUME_AUTO_UPDATE_GRACE_PERIOD,
        ):
            assert should_defer_startup_auto_update_for_resume() is False

    def test_normal_launch_resets_grace_period(self, state_file) -> None:
        """A normal launch lets a later resume begin a fresh grace period."""
        with patch("deepagents_code.update_check.time.time", return_value=100.0):
            should_defer_startup_auto_update_for_resume()

        clear_resume_auto_update_deferral()

        data = json.loads(state_file.read_text(encoding="utf-8"))
        assert "resume_auto_update_deferred_at" not in data
        with patch("deepagents_code.update_check.time.time", return_value=200.0):
            assert should_defer_startup_auto_update_for_resume() is True

    def test_unwritable_marker_does_not_bypass_update(self, tmp_path) -> None:
        """A persistence failure cannot create an unbounded resume bypass."""
        state_file = tmp_path / "missing" / "update_state.json"
        with (
            patch("deepagents_code.update_check.UPDATE_STATE_FILE", state_file),
            patch("pathlib.Path.mkdir", side_effect=OSError("read-only")),
        ):
            assert should_defer_startup_auto_update_for_resume() is False


class TestShouldNotifyUpdate:
    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary directory."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_corrupt_json(self, state_file) -> None:
        """Malformed JSON — fail-open (show banner)."""
        state_file.write_text("not valid json")
        assert should_notify_update("2.0.0") is True


class TestMarkUpdateNotified:
    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary directory."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_write_failure_does_not_raise(self, state_file) -> None:
        """Write failure is absorbed gracefully."""
        with patch(
            "deepagents_code.update_check.UPDATE_STATE_FILE",
            type(state_file)("/nonexistent/readonly/path/state.json"),
        ):
            mark_update_notified("2.0.0")  # should not raise


class TestGetSeenVersion:
    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary directory."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_corrupt_json_returns_none(self, state_file) -> None:
        """Corrupt state file -> None."""
        state_file.write_text("not json")
        assert get_seen_version() is None


class TestShouldShowWhatsNew:
    @pytest.fixture
    def state_file(self, tmp_path):
        """Override UPDATE_STATE_FILE to use a temporary directory."""
        path = tmp_path / "update_state.json"
        with patch("deepagents_code.update_check.UPDATE_STATE_FILE", path):
            yield path

    def test_first_run_returns_false_and_marks(
        self,
        state_file,
        config_path,  # noqa: ARG002
    ) -> None:
        """First run: returns False and writes current version as seen.

        Injects `config_path` so the first-run baseline's explicit-preference
        check reads a clean temp config instead of the developer's real one.
        """
        from deepagents_code.update_check import should_show_whats_new

        with patch("deepagents_code.update_check.__version__", "1.0.0"):
            assert should_show_whats_new() is False
        assert state_file.exists()
        data = json.loads(state_file.read_text())
        assert data["seen_version"] == "1.0.0"

    def test_first_run_suppresses_auto_update_notice(
        self,
        state_file,
        config_path,  # noqa: ARG002
    ) -> None:
        """A fresh install's first run pre-acknowledges the migration notice.

        The auto-update default notice only applies to users who predate the
        opt-out default, so a brand-new install must never see it.
        """
        import os

        from deepagents_code.update_check import should_show_whats_new

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        assert should_announce_auto_update_default() is True
        with patch("deepagents_code.update_check.__version__", "1.0.0"):
            assert should_show_whats_new() is False
        assert should_announce_auto_update_default() is False
        # The baseline write must not clobber the adjacent `seen_version` write;
        # both land in the same state file on first run.
        data = json.loads(state_file.read_text(encoding="utf-8"))
        assert data["seen_version"] == "1.0.0"

    def test_existing_install_still_sees_notice(
        self,
        state_file,  # noqa: ARG002
        config_path,  # noqa: ARG002
    ) -> None:
        """An upgrade for an existing install does not pre-acknowledge.

        When a prior `seen_version` already exists, the first-run baseline does
        not fire, so a returning user still gets the one-time migration notice.
        """
        import os

        from deepagents_code.update_check import should_show_whats_new

        os.environ.pop("DEEPAGENTS_CODE_AUTO_UPDATE", None)
        mark_version_seen("1.0.0")
        with patch("deepagents_code.update_check.__version__", "2.0.0"):
            assert should_show_whats_new() is True
        assert should_announce_auto_update_default() is True

    @pytest.fixture
    def config_path(self, tmp_path):
        """Override DEFAULT_CONFIG_PATH so explicit-preference checks are clean."""
        path = tmp_path / "config.toml"
        with patch("deepagents_code.update_check.DEFAULT_CONFIG_PATH", path):
            yield path


def _build_wheel(
    wheelhouse: Path,
    name: str,
    version: str,
    *,
    requires: tuple[str, ...] = (),
    extras: tuple[str, ...] = (),
) -> None:
    """Write a minimal pure-Python wheel into `wheelhouse` for resolver tests.

    Builds just enough of the wheel format (METADATA, WHEEL, RECORD, and an
    empty top-level module) for uv to resolve against a `--find-links`
    directory without a build backend or network access.
    """
    import base64
    import hashlib
    import zipfile

    module = name.replace("-", "_")
    dist_info = f"{module}-{version}.dist-info"
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
    ]
    metadata_lines.extend(f"Provides-Extra: {extra}" for extra in extras)
    metadata_lines.extend(f"Requires-Dist: {req}" for req in requires)
    metadata = "\n".join(metadata_lines) + "\n"
    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: test-suite\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    files = {
        f"{module}/__init__.py": "",
        f"{dist_info}/METADATA": metadata,
        f"{dist_info}/WHEEL": wheel_meta,
    }

    def _record_line(path: str, data: str) -> str:
        digest = hashlib.sha256(data.encode("utf-8")).digest()
        b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
        return f"{path},sha256={b64},{len(data.encode('utf-8'))}"

    record = "\n".join(starmap(_record_line, files.items()))
    record += f"\n{dist_info}/RECORD,,\n"
    files[f"{dist_info}/RECORD"] = record

    wheel_path = wheelhouse / f"{module}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel_path, "w") as zf:
        for path, data in files.items():
            zf.writestr(path, data)


class TestTargetedPrereleaseResolution:
    """End-to-end resolver check: targeted constraints beat global allow.

    Uses a hand-built local wheelhouse so the resolution is deterministic and
    needs no network. A stable app pins `core==1.0a1` and offers an optional
    provider with a stable `1.0` and a pre-release `1.1rc1`. A global
    `--prerelease allow` selects the RC provider (the #4524 failure mode);
    targeted constraints plus `if-necessary-or-explicit` select the required
    core pre-release while keeping the provider on its stable release.
    """

    def _resolve(self, wheelhouse: Path, *extra_args: str) -> str:
        import subprocess

        cmd = [
            "uv",
            "pip",
            "install",
            "--dry-run",
            "--python",
            sys.executable,
            "--no-index",
            "--offline",
            "--find-links",
            str(wheelhouse),
            "app[provider]==1.0",
            *extra_args,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        return f"{proc.stdout}\n{proc.stderr}"

    @pytest.mark.skipif(
        shutil.which("uv") is None, reason="uv is required for resolver test"
    )
    def test_targeted_constraints_keep_provider_stable(self, tmp_path) -> None:
        wheelhouse = tmp_path / "wheelhouse"
        wheelhouse.mkdir()
        _build_wheel(
            wheelhouse,
            "app",
            "1.0",
            requires=("core==1.0a1", 'provider ; extra == "provider"'),
            extras=("provider",),
        )
        _build_wheel(wheelhouse, "core", "1.0a1")
        _build_wheel(wheelhouse, "provider", "1.0")
        _build_wheel(wheelhouse, "provider", "1.1rc1")

        # Global allow: the RC provider slips in (the regression #4524 exposed).
        allow_output = self._resolve(wheelhouse, "--prerelease", "allow")
        assert "provider==1.1rc1" in allow_output

        # Targeted: pin core's prerelease via constraints + scoped strategy.
        constraints = tmp_path / "constraints.txt"
        constraints.write_text("core==1.0a1\n", encoding="utf-8")
        targeted_output = self._resolve(
            wheelhouse,
            "--constraints",
            str(constraints),
            "--prerelease",
            "if-necessary-or-explicit",
        )
        assert "core==1.0a1" in targeted_output
        assert "provider==1.0" in targeted_output
        assert "provider==1.1rc1" not in targeted_output


class TestUpdateLockLocationFallback:
    """The update lock must not fail open on every launch.

    `UPDATE_LOCK_FILE` is derived from `sys.prefix`, which is unwritable for a
    normal user on a system or root-owned install. Without a fallback the lock
    would be skipped on every single launch, reinstating the concurrent
    double-upgrade race it exists to prevent.
    """

    @pytest.mark.skipif(shutil.which("uv") is None, reason="uv is required")
    @pytest.mark.parametrize("existing_tool_dir", [False, True])
    def test_fresh_update_keeps_uv_tool_list_clean(
        self, monkeypatch: pytest.MonkeyPatch, existing_tool_dir: bool
    ) -> None:
        """Repeated updates must not introduce legacy state into a fresh install."""
        installation = update_check.PATHS.installation
        tool_dir = installation.root.parent
        if existing_tool_dir:
            tool_dir.mkdir(parents=True)
        monkeypatch.setattr(
            update_check, "UPDATE_LOCK_FILE", installation.locks_dir / "update.lock"
        )
        legacy = tool_dir / ".deepagents-code.deepagents-code-locks"
        for _ in range(2):
            with update_install_lock() as acquired:
                assert acquired
                assert not legacy.exists()
            assert not legacy.exists()
            listing = subprocess.run(
                ["uv", "--no-cache", "--no-config", "tool", "list"],
                env={**os.environ, "UV_TOOL_DIR": str(tool_dir)},
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
            assert listing.returncode == 0, listing.stderr
            assert not listing.stdout.strip()
            assert "warning:" not in listing.stderr

    def test_prefers_the_installation_lock(self, tmp_path: Path) -> None:
        shared = tmp_path / "shared" / "update.lock"
        profile = tmp_path / "profile" / "update.lock"
        with (
            patch.object(update_check, "UPDATE_LOCK_FILE", shared),
            patch.object(update_check, "FALLBACK_UPDATE_LOCK_FILE", profile),
        ):
            assert update_check._resolve_update_lock_file() == shared
        assert shared.parent.is_dir()
        assert not profile.parent.exists()

    @pytest.mark.parametrize(
        "legacy_entry",
        [None, "install.lock.d", "install.lock.reclaim.d", "update.lock", "symlink"],
    )
    def test_update_lock_preserves_legacy_entries(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_entry: str | None
    ) -> None:
        """Migration retains the shared inode and leaves other legacy entries alone."""
        tool_dir = tmp_path / "tools"
        monkeypatch.setattr(sys, "prefix", str(tool_dir / "deepagents-code"))
        snapshot = _paths._capture_paths(
            str(tmp_path / "profile"), launch_home=tmp_path
        )
        monkeypatch.setattr(update_check, "PATHS", snapshot)
        lock = snapshot.installation.locks_dir / "update.lock"
        monkeypatch.setattr(update_check, "UPDATE_LOCK_FILE", lock)
        legacy = tool_dir / ".deepagents-code.deepagents-code-locks"
        tool_dir.mkdir()
        target = tmp_path / "symlink-target"
        if legacy_entry == "symlink":
            target.mkdir()
            legacy.symlink_to(target, target_is_directory=True)
        else:
            legacy.mkdir()
            if legacy_entry == "update.lock":
                (legacy / legacy_entry).touch()
            elif legacy_entry:
                (legacy / legacy_entry).mkdir()

        with update_check.update_install_lock() as acquired:
            assert acquired
            assert lock.exists()
            assert not lock.is_relative_to(tool_dir)
            assert legacy.exists()
            if legacy_entry == "symlink":
                assert legacy.is_symlink()
                assert target.is_dir()

    def test_falls_back_to_the_profile_lock(self, tmp_path: Path) -> None:
        # An existing file where the lock directory should go reproduces the
        # `mkdir` failure an unwritable prefix produces.
        blocker = tmp_path / "shared"
        blocker.write_text("")
        shared = blocker / "update.lock"
        profile = tmp_path / "profile" / "update.lock"
        with (
            patch.object(update_check, "UPDATE_LOCK_FILE", shared),
            patch.object(update_check, "FALLBACK_UPDATE_LOCK_FILE", profile),
        ):
            assert update_check._resolve_update_lock_file() == profile
        assert profile.parent.is_dir()

    def test_falls_back_when_existing_lock_dir_is_unwritable(
        self, tmp_path: Path
    ) -> None:
        """A pre-existing unwritable lock dir passes `mkdir(exist_ok=True)` but
        must not be selected — the fallback must be tried instead.
        """  # noqa: D205
        shared = tmp_path / "shared"
        shared.mkdir()
        profile = tmp_path / "profile" / "update.lock"
        original_probe = _paths.probe_writable

        def fake_probe(directory: Path, *, mode: int = 0o777) -> None:
            if directory == shared:
                msg = "Permission denied"
                raise OSError(msg)
            original_probe(directory, mode=mode)

        with (
            patch.object(update_check, "UPDATE_LOCK_FILE", shared / "update.lock"),
            patch.object(update_check, "FALLBACK_UPDATE_LOCK_FILE", profile),
            # `first_writable` lives in `_paths`, so that is the seam.
            patch.object(_paths, "probe_writable", side_effect=fake_probe),
        ):
            assert update_check._resolve_update_lock_file() == profile
        assert profile.parent.is_dir()

    def test_returns_none_only_when_neither_is_usable(self, tmp_path: Path) -> None:
        first = tmp_path / "a"
        second = tmp_path / "b"
        first.write_text("")
        second.write_text("")
        with (
            patch.object(update_check, "UPDATE_LOCK_FILE", first / "update.lock"),
            patch.object(
                update_check, "FALLBACK_UPDATE_LOCK_FILE", second / "update.lock"
            ),
        ):
            assert update_check._resolve_update_lock_file() is None

    def test_lock_is_acquired_from_the_fallback_location(self, tmp_path: Path) -> None:
        """A usable fallback yields a real lock, not a fail-open `True`."""
        blocker = tmp_path / "shared"
        blocker.write_text("")
        profile = tmp_path / "profile" / "update.lock"
        with (
            patch.object(update_check, "UPDATE_LOCK_FILE", blocker / "update.lock"),
            patch.object(update_check, "FALLBACK_UPDATE_LOCK_FILE", profile),
            update_check.update_install_lock() as acquired,
        ):
            assert acquired is True
            assert profile.exists()

    def test_the_fallback_lock_actually_excludes(self, tmp_path: Path) -> None:
        """A fallback lock must serialize, not merely exist.

        Asserting `acquired is True` and that the file appeared says nothing
        about exclusion, which is the entire reason the fallback is preferred
        over failing open.
        """
        blocker = tmp_path / "shared"
        blocker.write_text("")
        profile = tmp_path / "profile" / "update.lock"
        profile.parent.mkdir(parents=True)

        with (
            patch.object(update_check, "UPDATE_LOCK_FILE", blocker / "update.lock"),
            patch.object(update_check, "FALLBACK_UPDATE_LOCK_FILE", profile),
            TestUpdateInstallLock._lock_held_by_subprocess(profile),
            update_check.update_install_lock() as acquired,
        ):
            assert acquired is False
