"""Set up the LangSmith sandboxes the experiment runs on.

    uv run python infra.py snapshot   # trial snapshot: threadfs, sqlite3, ripgrep (needs THREADFS_BIN)
    uv run python infra.py server     # Agent Server in a sandbox; prints THREADS_URL and THREADS_TOKEN

Both are idempotent: an existing snapshot or server sandbox is reused.
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from langsmith.sandbox import SandboxClient

HERE = Path(__file__).parent
SNAPSHOT = "threadfs-memory"
SERVER = "threadfs-memory-server"
PORT = 2024
GIB = 1024**3


def build_snapshot(client: SandboxClient, name: str, dockerfile: Path, context: Path) -> None:
    """Build a snapshot from a Dockerfile unless one with that name exists."""
    if any(s.name == name for s in client.list_snapshots()):
        print(f"snapshot {name} exists")
        return
    client.create_snapshot_from_dockerfile(name, dockerfile, 4 * GIB, context=context, on_build_log=print, timeout=1200)


def snapshot(client: SandboxClient) -> None:
    """Build the trial snapshot with the threadfs binary from THREADFS_BIN."""
    with tempfile.TemporaryDirectory() as context:
        shutil.copy(os.environ["THREADFS_BIN"], Path(context) / "threadfs")
        build_snapshot(client, SNAPSHOT, HERE / "sandbox" / "Dockerfile", Path(context))


def server(client: SandboxClient) -> None:
    """Start `langgraph dev` in a long-lived sandbox and print how to reach it for 24 hours."""
    build_snapshot(client, SERVER, HERE / "server" / "Dockerfile", HERE / "server")
    if all(s.name != SERVER for s in client.list_sandboxes()):
        # No idle stop, and the server command runs until the sandbox is deleted.
        sandbox = client.create_sandbox(snapshot=SERVER, name=SERVER, vcpus=2, mem_bytes=8 * GIB, idle_ttl_seconds=0)
        command = f"langgraph dev --host 0.0.0.0 --port {PORT} --no-browser --no-reload"
        sandbox.run(command, timeout=0, idle_timeout=-1, wait=False)
    service = client.service(SERVER, PORT, expires_in_seconds=86400)
    print(f"export THREADS_URL={service.service_url}\nexport THREADS_TOKEN={service.token}")


def main() -> None:
    """Run the chosen setup step."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["snapshot", "server"])
    args = parser.parse_args()
    client = SandboxClient()
    (snapshot if args.step == "snapshot" else server)(client)


if __name__ == "__main__":
    main()
