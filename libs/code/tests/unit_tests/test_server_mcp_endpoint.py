"""The local server skips the import of the LangGraph `/mcp` endpoint.

Each check runs in a fresh interpreter that goes through the server bootstrap,
because the bootstrap changes the import system of its process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING

import pytest

from deepagents_code.client.launch.server import generate_langgraph_json

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX server bootstrap")

_DISPATCH = """
import json
import os
import sys

from deepagents_code.client.launch import _server_bootstrap as bootstrap


def cli(*_args, **_kwargs):
    print("REPORT=" + json.dumps(probe(*sys.argv[1:])))


bootstrap.runpy.run_module = cli
reader, writer = os.pipe()
sys.argv = ["bootstrap", str(reader), "5", *sys.argv[1:]]
bootstrap._main()
"""
"""Child program tail: run `probe` as the CLI that the server bootstrap starts."""

_FAKE_API = """
    import sys


    def probe(root):
        # The fake tree goes ahead of the installed package. Its bytecode must
        # stay out of the install.
        sys.path.insert(0, root)
        sys.dont_write_bytecode = True
        import langgraph_api.api.mcp as endpoint

        return {
            "routes": endpoint.mcp_routes,
            "handler": getattr(endpoint, "handler", None),
            "sdk": "mcp_sdk_stand_in" in sys.modules,
        }
"""

_REAL_API = """
    import asyncio
    import sys


    def sdk_modules():
        return sorted(
            name
            for name in sys.modules
            if name.partition(".")[0] in {"mcp", "mcp_types"}
        )


    async def call_tool(script):
        from deepagents_code import mcp_tools

        servers = {"echo": {"command": sys.executable, "args": [script]}}
        tools, _, infos = await mcp_tools._load_tools_from_config(
            {"mcpServers": servers}, stateless=True
        )
        if infos[0].status != "ok":
            return infos[0].error
        return (await tools[0].ainvoke({}))[0]["text"]


    def probe(script):
        from deepagents_code.client.launch import _server_bootstrap as bootstrap

        # The import that `langgraph dev` makes to build the server routes.
        import langgraph_api.api
        import langgraph_api.api.mcp as endpoint

        report = {"startup": sdk_modules(), "routes": len(endpoint.mcp_routes)}
        report["reply"] = asyncio.run(call_tool(script))
        report["stubbed"] = sorted(
            name
            for name, module in sys.modules.items()
            if isinstance(
                getattr(getattr(module, "__spec__", None), "loader", None),
                bootstrap._McpRoutesStub,
            )
        )
        return report
"""

_ROUTES_IMPORT = "from langgraph_api.api.mcp._routes import mcp_routes\n"


def _boot(
    probe: str,
    *args: str,
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: float = 20,
) -> dict[str, object]:
    """Run `probe` in a fresh interpreter that starts the way the server does.

    Returns:
        The report that `probe` returns.
    """
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(probe) + _DISPATCH, *args],
        cwd=cwd,
        env={**os.environ, **(env or {})},
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.rpartition("REPORT=")[2].splitlines()[0])


def _boot_fake_api(root: Path, *, config: str, package: str) -> dict[str, object]:
    """Boot against a `langgraph_api` tree with the given upstream shape.

    The routes module of the tree imports `mcp_sdk_stand_in`, as the real one
    imports the MCP server SDK.

    Returns:
        The names that the `/mcp` package holds after the import.
    """
    endpoint = root / "langgraph_api" / "api" / "mcp"
    endpoint.mkdir(parents=True)
    (root / "mcp_sdk_stand_in.py").write_text("", encoding="utf-8")
    (root / "langgraph_api" / "__init__.py").write_text("", encoding="utf-8")
    (root / "langgraph_api" / "config.py").write_text(config, encoding="utf-8")
    (root / "langgraph_api" / "api" / "__init__.py").write_text("", encoding="utf-8")
    (endpoint / "__init__.py").write_text(package, encoding="utf-8")
    (endpoint / "_routes.py").write_text(
        "import mcp_sdk_stand_in\nmcp_routes = ['/mcp']\nhandler = 'real handler'\n",
        encoding="utf-8",
    )
    return _boot(_FAKE_API, str(root), cwd=root)


def test_disabled_endpoint_skips_the_routes_module(tmp_path: Path) -> None:
    report = _boot_fake_api(
        tmp_path,
        config="MCP_ENABLED = False\n",
        package="from langgraph_api.config import MCP_ENABLED\n" + _ROUTES_IMPORT,
    )

    assert report == {"routes": [], "handler": None, "sdk": False}


@pytest.mark.parametrize(
    ("config", "package"),
    [
        pytest.param(
            "MCP_ENABLED = True\n",
            "from langgraph_api.config import MCP_ENABLED\n" + _ROUTES_IMPORT,
            id="endpoint-enabled",
        ),
        pytest.param(
            "MCP_DISABLED = True\n",
            "from langgraph_api.config import MCP_DISABLED\n" + _ROUTES_IMPORT,
            id="flag-renamed",
        ),
        pytest.param("", _ROUTES_IMPORT, id="config-not-loaded"),
    ],
)
def test_real_routes_load_without_a_disabled_flag(
    tmp_path: Path, config: str, package: str
) -> None:
    """Only the flag that `langgraph-api` sets for `disable_mcp` skips the import."""
    report = _boot_fake_api(tmp_path, config=config, package=package)

    assert report == {"routes": ["/mcp"], "handler": None, "sdk": True}


def test_other_names_come_from_the_real_routes_module(tmp_path: Path) -> None:
    """A `langgraph-api` that imports more than the routes must still start."""
    report = _boot_fake_api(
        tmp_path,
        config="MCP_ENABLED = False\n",
        package=(
            "from langgraph_api.config import MCP_ENABLED\n"
            "from langgraph_api.api.mcp._routes import handler, mcp_routes\n"
        ),
    )

    assert report["handler"] == "real handler"


# Three interpreters start here, and each can compile its imports from source.
@pytest.mark.timeout(120)
def test_mcp_servers_load_after_startup_skips_the_sdk(tmp_path: Path) -> None:
    """The installed `langgraph-api` starts without the MCP SDK.

    The SDK must then load unchanged when dcode connects to an MCP server.
    """
    config = json.loads(generate_langgraph_json(tmp_path).read_text(encoding="utf-8"))
    script = tmp_path / "echo.py"
    script.write_text(
        "from fastmcp import FastMCP\n"
        "server = FastMCP('echo')\n"
        "@server.tool\nasync def ping() -> str:\n"
        "    return 'pong'\n"
        "server.run()\n",
        encoding="utf-8",
    )
    # The environment that `langgraph dev` builds from `langgraph.json`.
    environment = {
        "LANGGRAPH_HTTP": json.dumps(config["http"]),
        "LANGGRAPH_RUNTIME_EDITION": "inmem",
        "MIGRATIONS_PATH": "__inmem",
        "DATABASE_URI": ":memory:",
        "REDIS_URI": "fake",
    }

    report = _boot(_REAL_API, str(script), cwd=tmp_path, env=environment, timeout=90)

    assert report["startup"] == []
    assert report["routes"] == 0
    assert report["reply"] == "pong"
    # A `langgraph-api` that skips the import by itself leaves the stub unused.
    assert report["stubbed"] in ([], ["langgraph_api.api.mcp._routes"])
