"""Tests for server manager bootstrap behavior."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import threading
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType

    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

import pytest

from deepagents_code._env_vars import SERVER_ENV_PREFIX
from deepagents_code._server_config import ServerConfig
from deepagents_code.client.launch.server import _ABANDONED_START_GRACE
from deepagents_code.client.launch.server_manager import (
    _apply_server_config,
    _runtime_package_dependency,
    _write_checkpointer,
    _write_pyproject,
    server_session,
    start_server_and_get_agent,
)
from deepagents_code.project_utils import ProjectContext


class TestServerConfigRoundTrip:
    """The env-var serialization contract between CLI and server graph."""

    def test_allow_fs_tools_list_round_trips(self) -> None:
        """An explicit allowlist survives the env round trip as a JSON list."""
        original = ServerConfig(allow_fs_tools=["ls", "read_file"])
        env_dict = original.to_env()
        with patch.dict(os.environ, {}, clear=True):
            for suffix, value in env_dict.items():
                if value is not None:
                    os.environ[f"{SERVER_ENV_PREFIX}{suffix}"] = value
            restored = ServerConfig.from_env()

        assert restored.allow_fs_tools == ["ls", "read_file"]

    def test_rejects_allow_fs_tools_without_read_file(self) -> None:
        """An explicit allowlist missing `read_file` fails at construction.

        `ServerConfig.__post_init__` owns this invariant so a tampered env value
        (which `_read_env_allow_fs_tools` intentionally does not check for
        `read_file`) fails closed here rather than a process boundary away in
        `FilesystemMiddleware`.
        """
        with pytest.raises(ValueError, match="allow_fs_tools must include"):
            ServerConfig(allow_fs_tools=["ls"])

    def test_from_env_rejects_invalid_allow_fs_tools_shape(self) -> None:
        """A tampered/skewed ALLOW_FS_TOOLS value fails closed rather than open.

        Well-formed JSON of an unexpected type must raise instead of falling
        through to an unrestricted filesystem — see `_read_env_allow_fs_tools`.
        Covers non-list scalars/objects, a list containing non-strings (the
        `all(isinstance(...))` guard), and the empty list (rejected directly so
        the fail-closed guarantee is self-contained, not SDK-dependent).
        """
        bad_values = (
            "null",  # explicit null is not the same as an absent variable
            '"all"',  # the "all" sentinel is collapsed to None before serialize
            '"read_file"',  # bare string, not a list
            "42",  # number
            "true",  # boolean
            "{}",  # object
            "[1, 2]",  # list of non-strings
            '["ls", null]',  # list with a null element
            "[]",  # empty list
        )
        for bad in bad_values:
            with (
                patch.dict(
                    os.environ,
                    {f"{SERVER_ENV_PREFIX}ALLOW_FS_TOOLS": bad},
                    clear=True,
                ),
                pytest.raises(ValueError, match="ALLOW_FS_TOOLS"),
            ):
                ServerConfig.from_env()


class TestApplyServerConfig:
    """Tests for env-var serialization via ServerConfig."""

    def test_normalizes_relative_mcp_path_from_project_context(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Relative MCP config paths should be made absolute before crossing."""
        project_root = tmp_path / "project"
        project_root.mkdir()
        (project_root / ".git").mkdir()
        user_cwd = project_root / "src"
        user_cwd.mkdir()

        project_context = ProjectContext.from_user_cwd(user_cwd)

        config = ServerConfig.from_cli_args(
            project_context=project_context,
            model_name=None,
            model_params=None,
            assistant_id="agent",
            auto_approve=False,
            sandbox_type="none",
            sandbox_id=None,
            sandbox_snapshot_name=None,
            sandbox_setup=None,
            enable_shell=True,
            enable_ask_user=False,
            mcp_config_path="configs/mcp.json",
            no_mcp=False,
            trust_project_mcp=None,
            interactive=True,
        )

        with patch.dict(os.environ, {}, clear=False):
            for suffix in ("MCP_CONFIG_PATH", "CWD", "PROJECT_ROOT"):
                monkeypatch.delenv(f"{SERVER_ENV_PREFIX}{suffix}", raising=False)

            _apply_server_config(config)

            assert os.environ[f"{SERVER_ENV_PREFIX}MCP_CONFIG_PATH"] == str(
                (user_cwd / "configs" / "mcp.json").resolve()
            )
            assert os.environ[f"{SERVER_ENV_PREFIX}CWD"] == str(user_cwd.resolve())
            assert os.environ[f"{SERVER_ENV_PREFIX}PROJECT_ROOT"] == str(
                project_root.resolve()
            )


class TestStartServerAndGetAgent:
    """Tests for server bootstrap wiring."""

    async def test_passes_scaffold_hook_to_server_process(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """ServerProcess should receive the scaffold hook for restart recovery."""
        project_root = tmp_path / "project"
        project_root.mkdir()
        monkeypatch.chdir(project_root)

        work_dir = tmp_path / "runtime"
        work_dir.mkdir()

        mock_server = MagicMock()
        mock_server.start = AsyncMock()
        mock_server.wait_for_graph_ready = AsyncMock()
        mock_server.wait_for_model_ready = AsyncMock()
        mock_server.url = "http://127.0.0.1:2024"

        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "deepagents_code.client.launch.server_manager.tempfile.mkdtemp",
                return_value=str(work_dir),
            ),
            patch(
                "deepagents_code.client.launch.server_manager._scaffold_workspace"
            ) as mock_scaffold,
            patch(
                "deepagents_code.client.launch.server.ServerProcess",
                return_value=mock_server,
            ) as mock_server_process,
            patch(
                "deepagents_code.client.remote_client.RemoteAgent",
                return_value=MagicMock(),
            ),
        ):
            await start_server_and_get_agent(
                assistant_id="agent",
                mcp_config_path=None,
            )

        assert mock_server_process.call_args.kwargs["scaffold"] is mock_scaffold

    async def test_managed_client_claims_only_session_policy(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        project_root = tmp_path / "project"
        project_root.mkdir()
        monkeypatch.chdir(project_root)
        work_dir = tmp_path / "runtime"
        work_dir.mkdir()
        mcp_config = project_root / "mcp.json"
        mcp_config.write_text('{"mcpServers": {"test": {"command": "echo"}}}')
        server = MagicMock(
            start=AsyncMock(),
            wait_for_graph_ready=AsyncMock(),
            wait_for_model_ready=AsyncMock(),
            url="http://127.0.0.1:2024",
        )
        agent = MagicMock()
        captured: list[ServerConfig] = []

        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "deepagents_code.client.launch.server_manager.tempfile.mkdtemp",
                return_value=str(work_dir),
            ),
            patch("deepagents_code.client.launch.server_manager._scaffold_workspace"),
            patch(
                "deepagents_code.client.launch.server_manager._apply_server_config",
                side_effect=captured.append,
            ),
            patch(
                "deepagents_code.client.launch.server.ServerProcess",
                return_value=server,
            ),
            patch(
                "deepagents_code.client.remote_client.RemoteAgent", return_value=agent
            ),
        ):
            await start_server_and_get_agent(
                assistant_id="agent",
                mcp_config_path=str(mcp_config),
                trust_project_mcp=True,
                allow_fs_tools=["read_file"],
            )

        claim = agent.set_workspace.call_args.args[1]
        assert "mcp_config_path" not in claim
        assert "trust_project_mcp" not in claim
        assert claim["allow_fs_tools"] == ["read_file"]
        assert agent.set_workspace.call_args.kwargs["config_fingerprint"] == (
            captured[0].session_workspace_fingerprint()
        )

    def test_builtin_server_registers_only_the_agent_graph(
        self, tmp_path: Path
    ) -> None:
        """Operations use an authenticated route, not addressable siblings."""
        import json

        from deepagents_code.client.launch.server import generate_langgraph_json

        # The production default (see `server_manager`) resolves to the real
        # installed module.
        generate_langgraph_json(tmp_path)
        config = json.loads((tmp_path / "langgraph.json").read_text())
        assert config["graphs"] == {"agent": "deepagents_code.server_graph:make_graph"}
        assert config["http"] == {
            "app": "deepagents_code.offload_api:app",
            "enable_custom_route_auth": True,
            "disable_mcp": True,
        }

    async def test_forwards_agent_options_into_server_config(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Agent construction options reach the subprocess `ServerConfig`.

        The higher-level TUI/non-interactive forwarding tests mock this function
        out, so a dropped kwarg here would silently disable the option for every
        server-backed session.
        """
        project_root = tmp_path / "project"
        project_root.mkdir()
        monkeypatch.chdir(project_root)

        work_dir = tmp_path / "runtime"
        work_dir.mkdir()

        mock_server = MagicMock()
        mock_server.start = AsyncMock()
        mock_server.wait_for_graph_ready = AsyncMock()
        mock_server.wait_for_model_ready = AsyncMock()
        mock_server.url = "http://127.0.0.1:2024"

        captured: list[ServerConfig] = []

        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "deepagents_code.client.launch.server_manager.tempfile.mkdtemp",
                return_value=str(work_dir),
            ),
            patch("deepagents_code.client.launch.server_manager._write_checkpointer"),
            patch("deepagents_code.client.launch.server_manager._write_pyproject"),
            patch(
                "deepagents_code.client.launch.server_manager._apply_server_config",
                side_effect=captured.append,
            ),
            patch("deepagents_code.client.launch.server.generate_langgraph_json"),
            patch(
                "deepagents_code.client.launch.server.ServerProcess",
                return_value=mock_server,
            ),
            patch(
                "deepagents_code.client.remote_client.RemoteAgent",
                return_value=MagicMock(),
            ),
        ):
            await start_server_and_get_agent(
                assistant_id="agent",
                mcp_config_path=None,
                allow_fs_tools=["ls", "read_file"],
                summarization_model="openai:summary-model",
            )

        assert len(captured) == 1
        assert captured[0].allow_fs_tools == ["ls", "read_file"]
        assert captured[0].summarization_model == "openai:summary-model"

    async def test_cancelled_startup_stops_server_off_event_loop(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Cancelling during the graph-ready wait must not block the event loop.

        Quitting the TUI during startup cancels this coroutine on Textual's
        event loop. The server can take seconds to exit while its graph build
        finishes, so a `stop()` that runs on the loop freezes the screen.
        """
        project_root = tmp_path / "project"
        project_root.mkdir()
        monkeypatch.chdir(project_root)
        work_dir = tmp_path / "runtime"
        work_dir.mkdir()

        graph_wait_entered = asyncio.Event()
        loop_ran = threading.Event()
        loop_ran_during_stop: list[bool] = []

        async def wait_forever(*_args: object) -> None:
            graph_wait_entered.set()
            await asyncio.Event().wait()

        def stop(*, grace: float | None = None) -> None:  # noqa: ARG001
            # Only an event-loop callback sets `loop_ran`, so a `stop()` that
            # blocks the loop times out here instead of deadlocking the test.
            loop_ran_during_stop.append(loop_ran.wait(timeout=2))

        server = MagicMock(
            start=AsyncMock(),
            wait_for_graph_ready=wait_forever,
            wait_for_model_ready=wait_forever,
            stop=stop,
            url="http://127.0.0.1:2024",
        )

        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "deepagents_code.client.launch.server_manager.tempfile.mkdtemp",
                return_value=str(work_dir),
            ),
            patch("deepagents_code.client.launch.server_manager._scaffold_workspace"),
            patch(
                "deepagents_code.client.launch.server.ServerProcess",
                return_value=server,
            ),
        ):
            task = asyncio.create_task(
                start_server_and_get_agent(assistant_id="agent", mcp_config_path=None)
            )
            await graph_wait_entered.wait()
            task.cancel()
            asyncio.get_running_loop().call_soon(loop_ran.set)
            with pytest.raises(asyncio.CancelledError):
                await task

        assert loop_ran_during_stop == [True]

    @pytest.mark.parametrize(
        ("sandbox_type", "expected_grace"),
        [("none", _ABANDONED_START_GRACE), ("modal", None)],
    )
    async def test_abandoned_startup_grace_keeps_sandbox_cleanup(
        self,
        tmp_path: Path,
        monkeypatch,
        sandbox_type: str,
        expected_grace: float | None,
    ) -> None:
        """An abandoned startup skips the full graceful window unless sandboxed.

        The server never reached the caller, so it holds no session state. A
        graph build may be creating a sandbox, though, and the server deletes
        it only on a graceful exit, so a sandboxed server keeps the full window.
        """
        project_root = tmp_path / "project"
        project_root.mkdir()
        monkeypatch.chdir(project_root)
        work_dir = tmp_path / "runtime"
        work_dir.mkdir()

        server = MagicMock(
            start=AsyncMock(),
            wait_for_graph_ready=AsyncMock(side_effect=RuntimeError("graph failed")),
            wait_for_model_ready=AsyncMock(side_effect=RuntimeError("graph failed")),
            url="http://127.0.0.1:2024",
        )

        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "deepagents_code.client.launch.server_manager.tempfile.mkdtemp",
                return_value=str(work_dir),
            ),
            patch("deepagents_code.client.launch.server_manager._scaffold_workspace"),
            patch(
                "deepagents_code.client.launch.server.ServerProcess",
                return_value=server,
            ),
            pytest.raises(RuntimeError, match="graph failed"),
        ):
            await start_server_and_get_agent(
                assistant_id="agent",
                mcp_config_path=None,
                sandbox_type=sandbox_type,
            )

        server.stop.assert_called_once_with(grace=expected_grace)


class TestGraphReadinessRequired:
    """Interactive local launches wait only for the model, not MCP discovery."""

    @pytest.mark.parametrize(
        ("interactive", "sandbox_type", "experimental", "candidates", "expected"),
        [
            (True, None, False, True, False),
            (True, "none", False, True, False),
            (False, None, False, False, True),
            (True, "modal", False, False, True),
            (True, None, True, True, True),
            (True, None, True, False, False),
        ],
    )
    def test_waits_for_the_graph_only_when_needed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        interactive: bool,
        sandbox_type: str | None,
        experimental: bool,
        candidates: bool,
        expected: bool,
    ) -> None:
        """Headless, sandboxed and extension-candidate launches wait for the graph."""
        from deepagents_code._env_vars import EXPERIMENTAL
        from deepagents_code.client.launch.server_manager import (
            graph_readiness_required,
        )

        monkeypatch.setenv(EXPERIMENTAL, "1" if experimental else "0")
        with patch(
            "deepagents_code.extensions.runtime.has_extension_candidates",
            return_value=candidates,
        ):
            assert (
                graph_readiness_required(
                    interactive=interactive,
                    sandbox_type=sandbox_type,
                    project_context=None,
                    trust_project_extensions=False,
                    extension_paths=(),
                )
                is expected
            )

    @pytest.mark.parametrize("interactive", [True, False])
    async def test_startup_uses_the_matching_probe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interactive: bool
    ) -> None:
        from deepagents_code._env_vars import EXPERIMENTAL

        monkeypatch.delenv(EXPERIMENTAL, raising=False)
        project_root = tmp_path / "project"
        project_root.mkdir()
        monkeypatch.chdir(project_root)
        work_dir = tmp_path / "runtime"
        work_dir.mkdir()
        server = MagicMock(
            start=AsyncMock(),
            wait_for_graph_ready=AsyncMock(),
            wait_for_model_ready=AsyncMock(),
            url="http://127.0.0.1:2024",
        )
        with (
            patch.dict(os.environ, {}, clear=False),
            patch(
                "deepagents_code.client.launch.server_manager.tempfile.mkdtemp",
                return_value=str(work_dir),
            ),
            patch("deepagents_code.client.launch.server_manager._scaffold_workspace"),
            patch(
                "deepagents_code.client.launch.server.ServerProcess",
                return_value=server,
            ),
            patch(
                "deepagents_code.client.remote_client.RemoteAgent",
                return_value=MagicMock(),
            ),
        ):
            await start_server_and_get_agent(
                assistant_id="agent", mcp_config_path=None, interactive=interactive
            )

        if interactive:
            server.wait_for_model_ready.assert_awaited_once_with()
            server.wait_for_graph_ready.assert_not_called()
        else:
            server.wait_for_graph_ready.assert_awaited_once_with("agent")
            server.wait_for_model_ready.assert_not_called()


class TestWritePyproject:
    """Tests for the generated runtime pyproject."""

    def test_runtime_dependency_uses_source_checkout_dependency(
        self, tmp_path: Path
    ) -> None:
        """Source checkouts should keep using the local package path."""
        package_root = tmp_path / "package"
        package_root.mkdir()
        (package_root / "pyproject.toml").write_text("[project]\n")

        dependency = _runtime_package_dependency(package_root)

        assert dependency == f"deepagents-code @ {package_root.as_uri()}"

    def test_runtime_dependency_default_uses_package_project_root(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The default root should not depend on `server_manager.py` depth."""
        from pathlib import Path

        import deepagents_code

        # Derive the expected project root independently, from this test file's
        # own location (libs/code/tests/unit_tests/ -> libs/code), rather than
        # reusing the implementation's package-anchored expression. Mirroring the
        # implementation would let a bug in that expression pass unnoticed.
        project_root = Path(__file__).resolve().parents[2]
        monkeypatch.setattr(
            deepagents_code,
            "__file__",
            str(project_root / "deepagents_code" / "__init__.py"),
        )

        dependency = _runtime_package_dependency()

        assert dependency == f"deepagents-code @ {project_root.as_uri()}"

    def test_runtime_pyproject_excludes_langgraph_cli_dependency(
        self, tmp_path: Path
    ) -> None:
        """The runtime project should rely on the app package dependency only."""
        with patch(
            "deepagents_code.client.launch.server_manager._runtime_package_dependency",
            return_value="deepagents-code==1.2.3",
        ):
            _write_pyproject(tmp_path)

        content = (tmp_path / "pyproject.toml").read_text()

        assert '"deepagents-code==1.2.3"' in content
        assert "langgraph-cli[inmem]" not in content


def _generated_checkpointer(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> ModuleType:
    """Generate the server checkpointer module in `work_dir` and import it."""
    from deepagents_code import sessions

    monkeypatch.setattr(sessions, "get_db_path", lambda: work_dir / "sessions.db")
    # `_write_checkpointer` sets this key directly, so register it for cleanup.
    monkeypatch.setenv(f"{SERVER_ENV_PREFIX}DB_PATH", "")
    # `langgraph_api.config` can require this server env var on import.
    monkeypatch.setenv("REDIS_URI", "fake")
    _write_checkpointer(work_dir)
    spec = importlib.util.spec_from_file_location(
        "generated_checkpointer", work_dir / "checkpointer.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


async def _temp_store(saver: AsyncSqliteSaver) -> int:
    """Return SQLite's `temp_store` setting on the saver's connection."""
    async with saver.conn.execute("PRAGMA temp_store") as cursor:
        row = await cursor.fetchone()
    assert row is not None
    return row[0]


class TestWriteCheckpointer:
    """Tests for the generated server checkpointer module."""

    async def test_connection_keeps_temp_data_in_memory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The checkpoint connection must keep SQLite temp data out of temp files.

        The run-start history read moves whole checkpoint rows through SQLite
        temp storage. The setting must be active before the saver runs its first
        statement, and the saver's own setup must not reset it.
        """
        module = _generated_checkpointer(tmp_path, monkeypatch)

        async with module.create_checkpointer() as saver:
            on_open = await _temp_store(saver)
            await saver.setup()
            after_setup = await _temp_store(saver)

        memory = 2  # `PRAGMA temp_store` reports 0 (default), 1 (file), 2 (memory).
        assert (on_open, after_setup) == (memory, memory)


class TestServerSession:
    """Tests for the server_session async context manager."""

    async def test_forwards_cwd(self) -> None:
        """The context manager forwards the explicit workspace."""
        mock_server = MagicMock()
        mock_server.stop = MagicMock()

        with patch(
            "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
            new_callable=AsyncMock,
            return_value=(MagicMock(), mock_server, None),
        ) as start:
            async with server_session(assistant_id="agent", cwd="/workspace/project"):
                pass

        start.assert_awaited_once()
        await_args = start.await_args
        assert await_args is not None
        assert await_args.kwargs["cwd"] == "/workspace/project"

    async def test_forwards_summarization_model(self) -> None:
        """The context manager forwards the dedicated summary model.

        `start_server_and_get_agent` accepts `summarization_model`; a wrapper
        that drops it makes the option unreachable for `server_session`
        callers, and server startup is the only channel that configures
        server-owned `/offload` summaries.
        """
        mock_server = MagicMock()
        mock_server.stop = MagicMock()

        with patch(
            "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
            new_callable=AsyncMock,
            return_value=(MagicMock(), mock_server, None),
        ) as start:
            async with server_session(
                assistant_id="agent",
                summarization_model="openai:summary-model",
            ):
                pass

        start.assert_awaited_once()
        await_args = start.await_args
        assert await_args is not None
        assert await_args.kwargs["summarization_model"] == "openai:summary-model"

    async def test_forwards_after_spawn(self) -> None:
        """The context manager forwards the post-spawn hook.

        Headless mode loads the agent stack in this hook while the server
        boots. A wrapper that drops it moves that load into the first reply.
        """
        mock_server = MagicMock()
        mock_server.stop = MagicMock()
        after_spawn = AsyncMock()

        with patch(
            "deepagents_code.client.launch.server_manager.start_server_and_get_agent",
            new_callable=AsyncMock,
            return_value=(MagicMock(), mock_server, None),
        ) as start:
            async with server_session(assistant_id="agent", after_spawn=after_spawn):
                pass

        start.assert_awaited_once()
        await_args = start.await_args
        assert await_args is not None
        assert await_args.kwargs["after_spawn"] is after_spawn


class TestPreflightValidateMCPConfig:
    """Pre-flight validation of `--mcp-config` raises an actionable error."""
