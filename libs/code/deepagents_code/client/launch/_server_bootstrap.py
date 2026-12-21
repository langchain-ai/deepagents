"""Run the POSIX server while watching the launching client's lifetime.

The inherited pipe is never written to: EOF means every client-side writer has
closed. Keep this module stdlib-only so the guard starts before server imports.

The bootstrap also keeps the import of the disabled `/mcp` endpoint out of
server startup; see `_McpRoutesStub`.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import os
import runpy
import selectors
import signal
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType

_MCP_ROUTES = "langgraph_api.api.mcp._routes"
"""`langgraph-api` module that builds the `/mcp` routes on the MCP server SDK."""


class _McpRoutesStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Answer the import of the `/mcp` routes when the endpoint is disabled.

    `langgraph-api` imports `_MCP_ROUTES`, and with it the MCP server SDK, even
    when `http.disable_mcp` in `langgraph.json` keeps the routes unmounted.
    dcode disables the endpoint, so that import only slows server startup. This
    finder answers it with a module that holds an empty `mcp_routes`, the value
    that `langgraph-api` sets when it cannot serve the endpoint.

    The finder matches this one module name. The MCP SDK itself loads as usual
    for the MCP servers that the user configures.

    The real module loads instead when the endpoint is enabled, when
    `langgraph-api` no longer sets `MCP_ENABLED`, and as soon as a caller reads
    a name other than `mcp_routes`.

    Remove this class when `langgraph-api` makes the import lazy, that is, when
    it imports the routes only for an enabled endpoint. The finder has no
    effect from then on.
    """

    def __init__(self) -> None:
        self._consulted = False

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,  # noqa: ARG002  # MetaPathFinder API
        target: ModuleType | None = None,  # noqa: ARG002  # MetaPathFinder API
    ) -> importlib.machinery.ModuleSpec | None:
        """Claim the first import of the routes of a disabled endpoint.

        Returns:
            The stub spec, or `None` to let the regular finders load the module.
        """
        if fullname != _MCP_ROUTES or self._consulted:
            return None
        # Answer once: the fallback in `exec_module` must reach the real module.
        self._consulted = True
        config = sys.modules.get("langgraph_api.config")
        if getattr(config, "MCP_ENABLED", None) is not False:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def exec_module(self, module: ModuleType) -> None:  # noqa: PLR6301  # Loader API
        """Fill the stub and send every other name to the real module."""

        def real_attribute(name: str) -> object:
            # The import system probes dunder names on every module. They must
            # not load the real one.
            if name.startswith("__"):
                msg = f"module {_MCP_ROUTES!r} has no attribute {name!r}"
                raise AttributeError(msg)
            if sys.modules.get(_MCP_ROUTES) is module:
                sys.modules.pop(_MCP_ROUTES, None)
            return getattr(importlib.import_module(_MCP_ROUTES), name)

        vars(module).update(mcp_routes=[], __getattr__=real_attribute)


class _ParentGuard:
    """Own the pipe reader and stop the server when its client disappears."""

    def __init__(self, reader: int, timeout: float) -> None:
        # Popen passes this descriptor through one exec, never through the next.
        os.set_inheritable(reader, False)
        self._reader = reader
        self._timeout = timeout
        self._lock = threading.Lock()
        self._parent_exited = False
        self._dispatched = False

    def start(self) -> None:
        """Start watching before importing or dispatching the CLI."""
        threading.Thread(
            target=self._watch, name="server-parent-guard", daemon=True
        ).start()

    def begin_dispatch(self) -> bool:
        """Claim dispatch unless EOF has already arrived.

        Returns:
            Whether the client is still alive at the dispatch boundary.
        """
        with self._lock:
            if self._parent_exited:
                return False
            # Check synchronously too: the watcher may not have run yet. Only
            # the watcher closes the reader, under this same lock, so its number
            # cannot be reused while this check is in progress.
            with selectors.DefaultSelector() as selector:
                selector.register(self._reader, selectors.EVENT_READ)
                if selector.select(timeout=0):
                    return False
            self._dispatched = True
            return True

    def _watch(self) -> None:
        try:
            while os.read(self._reader, 1):
                pass
        finally:
            with self._lock:
                self._parent_exited = True
                os.close(self._reader)
                dispatched = self._dispatched
            if dispatched:
                self._terminate()

    def _terminate(self) -> None:
        """Allow ordinary signal shutdown, then enforce the same grace period."""
        pid = os.getpid()
        os.kill(pid, signal.SIGTERM)
        # This runs independently of the main thread's server loop and remains
        # active if the CLI returns but interpreter teardown blocks on a thread
        # or an atexit callback. Do not cancel it when run_module returns.
        time.sleep(self._timeout)
        os.kill(pid, signal.SIGKILL)


def _main() -> None:
    reader, *held = (int(fd) for fd in sys.argv[1].split(","))
    for fd in held:
        # Keep the session lock in this process only, so a long-lived
        # grandchild cannot hold the install in use after the server exits.
        os.set_inheritable(fd, False)
    guard = _ParentGuard(reader, float(sys.argv[2]))
    guard.start()
    if not guard.begin_dispatch():
        return
    cache_dir = Path(sys.prefix) / "__pycache__"
    if os.access(cache_dir if cache_dir.exists() else sys.prefix, os.W_OK):
        sys.pycache_prefix = str(cache_dir)
        sys.dont_write_bytecode = False
    sys.meta_path.insert(0, _McpRoutesStub())
    sys.argv = ["langgraph_cli", *sys.argv[3:]]
    runpy.run_module("langgraph_cli", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    _main()
