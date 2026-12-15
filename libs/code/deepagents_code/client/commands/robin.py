"""Entry point for the Robin terminal frontend."""

from __future__ import annotations

import asyncio
import sys
from uuid import UUID

import httpx

from deepagents_code.client.robin import RobinClient, RobinError, dashboard_api, sign_in


async def _chat(
    api: str, backend: str, session: str, thread: str | None, repo: str | None
) -> None:
    from deepagents_code.tui.screens.robin_chat import RobinChat

    async with httpx.AsyncClient(
        base_url=api,
        cookies={"osw_session": session},
        timeout=httpx.Timeout(15, read=300),
        follow_redirects=False,
    ) as http:
        await RobinChat(RobinClient(http), backend, thread, repo).run_async()


def run_robin_command(backend: str, *, thread: str | None, repo: str | None) -> int:
    """Sign in using LangSmith and launch a Robin chat.

    Args:
        backend: Trusted Robin deployment origin.
        thread: Existing thread ID, if resuming.
        repo: GitHub repository, if starting a new thread with a checkout.

    Returns:
        The command exit status.
    """
    try:
        api = dashboard_api(backend)
        thread = str(UUID(thread)) if thread is not None else None
        with httpx.Client(base_url=api, follow_redirects=False, timeout=15) as http:
            session = sign_in(http)
        asyncio.run(_chat(api, backend, session, thread, repo))
    except RobinError as exc:
        message = f"Robin: {exc}"
    except httpx.HTTPStatusError as exc:
        message = (
            f"Robin sign-in failed (HTTP {exc.response.status_code}). "
            "Check that the deployment supports LangSmith sign-in."
        )
    except httpx.RequestError, OSError:
        message = "Could not connect to Robin or open the local sign-in listener."
    except ValueError, httpx.InvalidURL:
        message = "Invalid Robin deployment URL, thread ID, or sign-in response."
    else:
        return 0
    sys.stderr.write(message + "\n")
    return 1
