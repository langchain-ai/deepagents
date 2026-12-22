"""Moving dcode's app between a session on this machine and a Robin thread.

The app does not change agents in place. `/robin` and `/local` end the session,
and dcode starts again in the same terminal on the other side. What could stop
that is settled here first, in the session the person is still in.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from deepagents_code.app import DeepAgentsApp

logger = logging.getLogger(__name__)


async def handle_robin_command(app: DeepAgentsApp, command: str) -> None:
    """Leave this session for a Robin thread.

    Args:
        app: The app the command was typed in.
        command: The raw command text (displayed as user message).
    """
    from deepagents_code.client.commands.robin import HOW_TO_TURN_ON, robin_enabled

    if app._hosted_agent() is not None:
        output = "This is already a Robin thread. /local goes back to this machine."
        await app._show_command_output(command, output)
        return
    if not robin_enabled():
        await app._show_command_output(command, HOW_TO_TURN_ON)
        return
    # The sign-in is a modal, which cannot be awaited on the message pump.
    app._schedule_off_message_pump(_move_to_robin(app, command), context="robin")


async def _move_to_robin(app: DeepAgentsApp, command: str) -> None:
    """Check that a Robin thread can open, then end this session for it.

    The app does not change agents in place. It ends, and dcode starts
    again on the Robin thread in the same terminal. Everything that could
    stop that (no deployment known, no sign-in, an account Robin does not
    allow) is settled here first, so a failure is reported in this session
    instead of ending it.

    Args:
        app: The app the command was typed in.
        command: The raw command text (displayed as user message).
    """
    from deepagents_code.client import robin_switch
    from deepagents_code.client.robin import RobinError

    argument = command.strip().partition(" ")[2]
    app._update_status("Reaching Robin")
    try:
        try:
            target = await asyncio.to_thread(robin_switch.target, argument, app._cwd)
        except robin_switch.UnknownDeploymentError:
            # The one thing in the way that the person can settle here.
            app._update_status("")
            origin = await _ask_where_robin_is(app)
            if origin is None:
                return
            app._update_status("Reaching Robin")
            target = await asyncio.to_thread(
                robin_switch.target, argument, app._cwd, origin=origin
            )
        ready = await _ready_for_robin(app, target.origin, target.thread)
    except RobinError as exc:
        await app._show_command_output(command, f"Robin: {exc}")
        return
    except Exception:
        logger.warning("Could not move to a Robin thread", exc_info=True)
        output = "Could not open Robin. See the debug console (ctrl+\\)."
        await app._show_command_output(command, output)
        return
    finally:
        app._update_status("")
    if not ready:
        return
    if _typed_and_waiting(app):
        # Being told is the least: reaching Robin takes long enough to type.
        output = (
            "Robin: still here, because what you typed meanwhile is sent in this "
            "session first. Run /robin again after that."
        )
        await app._show_command_output(command, output)
        return
    back = await _thread_to_return_to(app)
    app._relaunch = robin_switch.arguments(target, return_to=back)
    app.exit()


def _typed_and_waiting(app: DeepAgentsApp) -> bool:
    """Say whether something the person typed is still waiting to be sent.

    The session that takes this one's place starts with nothing queued, so
    leaving now would drop it without a word. What a hosting service queued
    here is not counted: the service has it already.

    Args:
        app: The app about to be left.

    Returns:
        Whether leaving would lose a message.
    """
    return any(waiting.origin == "interactive" for waiting in app._pending_messages)


async def _ask_where_robin_is(app: DeepAgentsApp) -> str | None:
    """Ask for the address of the person's Robin deployment.

    It is remembered once a chat with it has started, by the session that
    starts in this one's place.

    Args:
        app: The app to ask in.

    Returns:
        The deployment's origin, or `None` when they cancelled.
    """
    from deepagents_code.tui.modals.robin_where import RobinWhereScreen

    return await app._push_screen_wait(RobinWhereScreen())


async def _ready_for_robin(app: DeepAgentsApp, origin: str, thread: str | None) -> bool:
    """Settle what a Robin deployment needs before a chat with it can start.

    A deployment that signs people in with LangSmith gets that sign-in only
    once the person has agreed, here or in an earlier session. A
    `RobinError` says the deployment cannot be reached, the person did not
    agree, the deployment does not accept their sign-in, or it has no such
    thread.

    Args:
        app: The app to ask in.
        origin: Origin of the Robin deployment.
        thread: Existing thread the person asked to open, if any.

    Returns:
        Whether a chat can start. `False` when the person cancelled the
            sign-in.
    """
    from deepagents_code.client import robin_switch
    from deepagents_code.tui.modals.langsmith_sign_in import LangSmithSignInScreen

    needs = await asyncio.to_thread(robin_switch.needs, origin)
    if needs.issuer is None:
        return True
    if needs.agreement:
        await _agree_to_share_with_robin(app, origin, needs.issuer)
    if needs.sign_in and not await app._push_screen_wait(
        LangSmithSignInScreen(api_url=needs.issuer)
    ):
        return False
    await asyncio.to_thread(robin_switch.check_access, origin, thread)
    return True


async def _agree_to_share_with_robin(
    app: DeepAgentsApp, origin: str, issuer: str
) -> None:
    """Ask whether a Robin deployment may have the LangSmith sign-in.

    Args:
        app: The app to ask in.
        origin: Origin of the Robin deployment.
        issuer: API URL of the LangSmith the deployment names.

    Raises:
        RobinError: The person did not agree, or the answer was not saved.
    """
    from deepagents_code.client import robin_switch
    from deepagents_code.client.robin import RobinError
    from deepagents_code.tui.modals.robin_share import RobinShareScreen

    host = robin_switch.shown_host(origin)
    question = RobinShareScreen(
        robin_host=host, langsmith_host=robin_switch.shown_host(issuer)
    )
    if not await app._push_screen_wait(question):
        msg = f"your LangSmith sign-in was not shared with {host}."
        raise RobinError(msg)
    await asyncio.to_thread(robin_switch.agree, origin, issuer)


async def _thread_to_return_to(app: DeepAgentsApp) -> str | None:
    """Return this session's thread when there is something in it to reopen.

    Args:
        app: The app whose session is ending.

    Returns:
        The thread's ID, or `None` for a thread nothing was saved in.
    """
    from deepagents_code.sessions import thread_exists

    thread_id = app._lc_thread_id
    try:
        return thread_id if thread_id and await thread_exists(thread_id) else None
    except Exception:
        logger.warning("Could not look up the current thread", exc_info=True)
        return None


async def handle_local_command(app: DeepAgentsApp, command: str) -> None:
    """Leave a hosted thread for a session on this machine.

    Args:
        app: The app the command was typed in.
        command: The raw command text (displayed as user message).
    """
    hosted = app._hosted_agent()
    if hosted is None:
        output = "This session is already on this machine."
        await app._show_command_output(command, output)
        return
    if _typed_and_waiting(app):
        output = (
            "Still here, because what you typed meanwhile is sent in this thread "
            "first. Run /local again after that."
        )
        await app._show_command_output(command, output)
        return
    app._relaunch = hosted.leave_arguments
    app.exit()
