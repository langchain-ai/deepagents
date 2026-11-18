"""ACP client code adapted from the python-sdk examples.

See: https://github.com/agentclientprotocol/python-sdk/blob/main/examples/client.py
"""

from __future__ import annotations

import asyncio
import asyncio.subprocess as aio_subprocess
import contextlib
import os
from typing import TYPE_CHECKING, Any

import pytest
from acp import PROTOCOL_VERSION, Client, RequestError, connect_to_agent
from acp.schema import AuthCapabilities, ClientCapabilities, Implementation

if TYPE_CHECKING:
    from pathlib import Path

    from acp.core import ClientSideConnection

_CONFIG = """
[models]
default = "itest:fake"

[models.providers.itest]
class_path = "deepagents_code._testing_models:DeterministicIntegrationChatModel"
models = ["fake"]
api_key_env = "ITEST_API_KEY"
"""


def _signed_in_env(root: Path) -> dict[str, str]:
    """Build an environment whose profile has a model and a placeholder key.

    Nothing is inherited but `PATH`: the developer's profile and keys would make
    the result depend on the machine, and the unit suite's empty profile on the
    order tests are collected in.
    """
    profile = root / "profile"
    for directory in (root / "home", profile):
        directory.mkdir()
    (profile / "config.toml").write_text(_CONFIG.lstrip())
    return {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(root / "home"),
        "DEEPAGENTS_HOME": str(profile),
        "DEEPAGENTS_CODE_NO_UPDATE_CHECK": "1",
        "ITEST_API_KEY": "not-a-real-key",
        "PYTHONUNBUFFERED": "1",
    }


class _AcpSmokeClient(Client):
    async def request_permission(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "session/request_permission"
        raise RequestError.method_not_found(msg)

    async def write_text_file(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "fs/write_text_file"
        raise RequestError.method_not_found(msg)

    async def read_text_file(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "fs/read_text_file"
        raise RequestError.method_not_found(msg)

    async def create_terminal(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "terminal/create"
        raise RequestError.method_not_found(msg)

    async def terminal_output(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "terminal/output"
        raise RequestError.method_not_found(msg)

    async def release_terminal(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "terminal/release"
        raise RequestError.method_not_found(msg)

    async def wait_for_terminal_exit(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "terminal/wait_for_exit"
        raise RequestError.method_not_found(msg)

    async def kill_terminal(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401, ARG002  # required by ACP Client protocol
        msg = "terminal/kill"
        raise RequestError.method_not_found(msg)

    async def ext_method(self, method: str, params: dict) -> dict:  # noqa: ARG002
        raise RequestError.method_not_found(method)

    async def ext_notification(self, method: str, params: dict) -> None:  # noqa: ARG002
        raise RequestError.method_not_found(method)


async def test_cli_acp_mode_without_credentials_offers_sign_in(tmp_path: Path) -> None:
    """An empty home answers `initialize`, then `session/new` needs sign-in."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.endswith("_API_KEY") and not key.startswith("DEEPAGENTS")
    }
    env["HOME"] = str(tmp_path)
    proc = await asyncio.create_subprocess_exec(
        "dcode",
        "--acp",
        "--no-mcp",
        stdin=aio_subprocess.PIPE,
        stdout=aio_subprocess.PIPE,
        stderr=aio_subprocess.DEVNULL,
        env=env,
    )
    assert proc.stdin is not None
    assert proc.stdout is not None
    conn = connect_to_agent(_AcpSmokeClient(), proc.stdin, proc.stdout)
    try:
        init = await asyncio.wait_for(
            conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(
                    auth=AuthCapabilities(terminal=True)
                ),
            ),
            timeout=60,
        )
        assert [method.id for method in init.auth_methods or []] == [
            "anthropic",
            "openai",
            "google_genai",
        ]
        with pytest.raises(RequestError) as excinfo:
            await asyncio.wait_for(
                conn.new_session(mcp_servers=[], cwd=str(tmp_path)), timeout=60
            )
        assert excinfo.value.code == -32000
    finally:
        proc.terminate()
        with contextlib.suppress(ProcessLookupError):
            await asyncio.wait_for(proc.wait(), timeout=10)


async def test_cli_acp_mode_starts_session_and_exits(tmp_path: Path) -> None:
    """Test that the CLI can start in ACP mode, initialize a session, and exit."""
    project = tmp_path / "project"
    project.mkdir()
    proc = await asyncio.create_subprocess_exec(
        "dcode",
        "--acp",
        "--no-mcp",
        stdin=aio_subprocess.PIPE,
        stdout=aio_subprocess.PIPE,
        stderr=aio_subprocess.PIPE,
        env=_signed_in_env(tmp_path),
        cwd=project,
    )

    assert proc.stdin is not None
    assert proc.stdout is not None

    conn: ClientSideConnection = connect_to_agent(
        _AcpSmokeClient(), proc.stdin, proc.stdout
    )

    try:
        await asyncio.wait_for(
            conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(
                    name="test-client",
                    title="Test Client",
                    version="0.0.0",
                ),
            ),
            timeout=15,
        )

        session = await asyncio.wait_for(
            conn.new_session(mcp_servers=[], cwd=str(project)),
            timeout=15,
        )
        assert session.session_id is not None
    finally:
        if proc.returncode is None:
            proc.terminate()
            with contextlib.suppress(ProcessLookupError):
                await asyncio.wait_for(proc.wait(), timeout=10)

        if proc.stderr is not None:
            stderr_output = await proc.stderr.read()
            if stderr_output:
                import warnings

                warnings.warn(
                    f"ACP subprocess stderr:\n{stderr_output.decode()}",
                    stacklevel=1,
                )
