"""Exercise how dcode's app drives a Robin thread, without a live deployment."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import pytest
from langgraph.types import Command, Interrupt

from deepagents_code.auto_mode import USER_PROMPT_METADATA_KEY
from deepagents_code.client import robin_agent, robin_terminal
from deepagents_code.client.hosted_agent import HostedThread, HostedThreadEntry
from deepagents_code.client.robin import RobinClient, RobinError
from deepagents_code.client.robin_agent import RobinAgent, RobinWebAction
from deepagents_code.client.robin_terminal import Terminal
from deepagents_code.event_bus import ExternalEvent

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine

_API = "https://robin.example.com/dashboard/api"
_THREAD = str(UUID(int=1))
_OTHER = str(UUID(int=2))
_RUNS = f"threads/{_THREAD}/runs"
_PAGES = "https://smith.example.com/o/workspace/robin"

_REPLY: tuple[tuple[str, object], ...] = (
    ("updates", {"before_model": {"messages": [{"type": "human", "content": "x"}]}}),
    ("messages", [{"type": "human", "content": "A note Robin wrote itself."}, {}]),
    ("messages", [{"type": "AIMessageChunk", "content": "On it."}, {"node": "m"}]),
    ("updates|task:1", {"model": {"messages": []}}),
    ("end", {"status": "success"}),
)


def _envelope(text: str) -> str:
    """Wrap text the way Robin saves a message a person sent."""
    opening = '<input-message sender="user:1" surface="web" kind="human">'
    return f"{opening}\n{text}\n</input-message>"


def _sse(events: tuple[tuple[str, object], ...]) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(
            f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events
        ),
    )


def _typed(text: str) -> dict[str, Any]:
    """Build a turn's input the way dcode's app does."""
    prompt = {"literal_user_text": text, "referenced_paths": [], "turn_id": "turn"}
    return {
        "messages": [
            {"role": "system", "content": "A note from dcode to its own model."},
            {
                "role": "user",
                "content": text,
                "additional_kwargs": {USER_PROMPT_METADATA_KEY: prompt},
            },
        ],
        "goal_criteria_request": None,
    }


def _config(thread: str = _THREAD) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


class _Robin:
    """A Robin deployment with one thread, recording what a client does to it."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.saved: list[dict[str, Any]] = []
        self.reply = _REPLY
        self.replies: list[tuple[tuple[str, object], ...]] = []
        """What Robin answers the next runs with, in order, before `reply`."""
        self.names_its_run = True
        self.starting: list[dict[str, Any]] = []
        self.created: list[dict[str, Any]] = []
        self.started: list[dict[str, Any]] = []
        self.joined: list[tuple[str, str | None]] = []
        self.cancelled: list[str] = []
        self.stops: list[str] = []
        """Threads Robin was asked to stop, the way its own stop button asks."""
        self.wont_stop_thread: int | None = None
        """The status Robin answers a request to stop the thread with."""
        self.unreachable = False
        """Whether no request reaches Robin at all."""
        self.pages: str | None = _PAGES
        self.summary: dict[str, Any] | None = {
            "repoFullName": "org/repo",
            "branch": "fix-flaky-test",
            "model": "openai:gpt-5",
            "effort": "medium",
            "title": "Fix the flaky test",
            "costUsd": 0.42,
            "traceUrl": "https://smith.example.com/o/workspace/trace/1",
        }
        self.listed: tuple[int, object] = (200, [])
        self.asked_to_list: list[list[tuple[str, str]]] = []
        self.asked_for_pages = 0
        self.asked_for_options = 0
        self.asked_about_thread = 0
        """The status and body Robin answers a request for the person's threads."""
        self.options: dict[str, Any] = {
            "model_selection_enabled": True,
            "default_agent_model": "a:careful",
            "default_agent_reasoning_effort": "high",
            "models": [
                {
                    "id": "a:careful",
                    "label": "Careful",
                    "efforts": ["low", "high"],
                    "default_effort": "high",
                },
                {
                    "id": "b:fast",
                    "label": "Fast",
                    "efforts": ["low", "medium"],
                    "default_effort": "low",
                },
                {
                    "id": "c:unlisted",
                    "label": "Unlisted",
                    "efforts": ["low"],
                    "default_effort": "low",
                    "hidden": True,
                },
                {"id": "d:garbled", "label": "No efforts"},
            ],
        }
        """What Robin lets a person choose for a thread."""
        self.renamed: list[str] = []
        """Titles the thread was given, in order."""
        self.sandbox: dict[str, Any] | None = {
            "url": f"wss://robin.example.com/dashboard/api/threads/{_THREAD}/terminal",
            "protocol": "open-swe-terminal",
            "ticket": "ticket-1",
        }
        """The terminal Robin names for the thread, when its sandbox is ready."""
        self.terminals = 0
        """How many times a ticket to the thread's terminal was asked for."""
        self.takes_titles = True
        self.garbled = 0
        """How many requests for the thread's runs are still answered wrongly."""
        self.watched = 0
        """How many times the thread's stream of runs was opened."""

    def elsewhere(self, run_id: str, asked: str, *, status: str) -> dict[str, Any]:
        """Describe a run another client started with `asked`."""
        said = {"role": "user", "content": _envelope(asked)}
        return {
            "run_id": run_id,
            "status": status,
            "metadata": {"origin": "dashboard"},
            "kwargs": {"input": {"messages": [said]}},
        }

    def _start(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.started.append(body)
        run_id = f"typed-{len(self.started)}"
        self.runs[run_id] = {
            "run_id": run_id,
            "status": "running",
            "metadata": body.get("metadata"),
            "kwargs": {"input": body.get("input")},
        }
        named = (("metadata", {"run_id": run_id}),) if self.names_its_run else ()
        reply = self.replies.pop(0) if self.replies else self.reply
        return _sse(named + reply)

    def _watch(self) -> httpx.Response:
        """Stream the thread's runs: the ones known, then any that start now."""
        self.watched += 1
        for run in self.starting:
            self.runs[run["run_id"]] = run
        self.starting = []
        return _sse(tuple(("run_status", {"run_id": run_id}) for run_id in self.runs))

    def _listed(self, request: httpx.Request) -> httpx.Response:
        if self.garbled:
            self.garbled -= 1
            return httpx.Response(200, json={"detail": "not a list of runs"})
        status = request.url.params.get("status")
        latest = reversed(self.runs.values())
        return httpx.Response(
            200,
            json=[run for run in latest if status in {None, run["status"]}],
        )

    def _stop_thread(self) -> httpx.Response:
        """Stop the thread as Robin does: every run under way, found by Robin."""
        self.stops.append(_THREAD)
        if self.wont_stop_thread is not None:
            return httpx.Response(self.wont_stop_thread)
        for run_id, run in self.runs.items():
            if run["status"] in {"pending", "running"}:
                self.cancelled.append(run_id)
        return httpx.Response(200, json={"id": _THREAD, "status": "interrupted"})

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if self.unreachable:
            msg = "No route to host"
            raise httpx.ConnectError(msg, request=request)
        path = request.url.path.removeprefix("/dashboard/api/")
        run_id = path.removeprefix(f"{_RUNS}/").split("/")[0]
        match request.method, path:
            case "GET", route if route == f"threads/{_THREAD}":
                self.asked_about_thread += 1
                if self.summary is None:
                    return httpx.Response(503)
                return httpx.Response(200, json=self.summary)
            case "PATCH", route if route == f"threads/{_THREAD}":
                if not self.takes_titles:
                    return httpx.Response(422)
                self.renamed.append(json.loads(request.content)["title"])
                return httpx.Response(200, json={"ok": True})
            case "POST", route if route == f"threads/{_THREAD}/terminal/connect":
                self.terminals += 1
                if self.sandbox is None:
                    return httpx.Response(404, json={"detail": "not ready"})
                return httpx.Response(200, json=self.sandbox)
            case "GET", "options":
                self.asked_for_options += 1
                return httpx.Response(200, json=self.options)
            case "GET", "desktop/environments":
                self.asked_for_pages += 1
                named = {"dashboard_link_base_url": self.pages}
                return httpx.Response(200, json=named)
            case "GET", "threads/page":
                self.asked_to_list.append(request.url.params.multi_items())
                status, listed = self.listed
                page = {"items": listed, "hasMore": False}
                return httpx.Response(status, json=page)
            case "POST", "threads":
                self.created.append(json.loads(request.content))
                return httpx.Response(201, json={"thread_id": _THREAD})
            case "POST", route if route == f"{_RUNS}/stream":
                return self._start(request)
            case "GET", route if route == _RUNS:
                return self._listed(request)
            case "GET", route if route == f"threads/{_THREAD}/stream":
                return self._watch()
            case "GET", route if route == f"threads/{_THREAD}/state":
                state = {"values": {"messages": self.saved}, "next": []}
                return httpx.Response(200, json=state)
            case "GET", route if route == f"{_RUNS}/{run_id}/stream":
                self.joined.append((run_id, request.headers.get("last-event-id")))
                return _sse(self.reply)
            case "POST", route if route == f"threads/{_THREAD}/cancel":
                return self._stop_thread()
            case "POST", route if route == f"{_RUNS}/{run_id}/cancel":
                self.cancelled.append(run_id)
                return httpx.Response(204)
            case "GET", route if route == f"{_RUNS}/{run_id}":
                return httpx.Response(200, json=self.runs[run_id])
            case _:
                pytest.fail(f"Unexpected request: {request.method} {path}")


class _TwoThreads:
    """A Robin deployment with two threads, each recording what is done to it."""

    def __init__(self) -> None:
        self.first = _Robin()
        self.other = _Robin()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if _OTHER not in path:
            return self.first(request)
        # A `_Robin` knows its one thread by the first one's ID.
        there = request.url.copy_with(path=path.replace(_OTHER, _THREAD))
        return self.other(
            httpx.Request(
                request.method,
                there,
                headers=request.headers,
                content=request.content,
            )
        )


@contextlib.asynccontextmanager
async def _agent(
    robin: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
    *,
    thread: str | None = _THREAD,
    repo: str | None = None,
) -> AsyncIterator[RobinAgent]:
    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(robin)
    ) as http:
        yield RobinAgent(RobinClient(http), thread=thread, repo=repo)


async def _turn(
    agent: RobinAgent, text: str, thread: str = _THREAD
) -> list[tuple[tuple[str, ...], str, object]]:
    """Run a turn and say what the app would render, with messages as their text."""
    shown: list[tuple[tuple[str, ...], str, object]] = []
    turn = agent.astream(
        _typed(text),
        stream_mode=["messages", "updates", "custom"],
        subgraphs=True,
        config=_config(thread),
        context={"cwd": "/home/me/project"},
    )
    async for namespace, mode, data in turn:
        shown.append((namespace, mode, data[0].content if mode == "messages" else data))
    return shown


async def _replayed(
    agent: RobinAgent, prompt: ExternalEvent, thread: str = _THREAD
) -> list[tuple[tuple[str, ...], str, object]]:
    """Run the turn the app starts for a prompt the agent handed it."""
    agent.next_turn_shows(prompt.correlation_id)
    return await _turn(agent, prompt.payload, thread)


async def _started(agent: RobinAgent) -> AsyncGenerator[object]:
    """Start a turn the way the app does, and stop once Robin has answered."""
    turn = cast(
        "AsyncGenerator[object]",
        agent.astream(
            _typed("Hello"),
            stream_mode=["messages", "updates", "custom"],
            subgraphs=True,
            config=_config(),
            context={"cwd": "/home/me/project"},
        ),
    )
    await anext(turn)
    return turn


async def _cut_short(agent: RobinAgent, *, asked: bool) -> None:
    """Cancel a turn part-way, the way the app does, with or without Esc first."""
    turn = await _started(agent)
    if asked:
        agent.stop_asked()
    await turn.aclose()
    await agent.acancel_active_runs(_config())


@contextlib.asynccontextmanager
async def _prompts(agent: RobinAgent) -> AsyncIterator[asyncio.Queue[ExternalEvent]]:
    """Follow the thread the way the app does, collecting the prompts it is handed."""
    prompts: asyncio.Queue[ExternalEvent] = asyncio.Queue()
    source = agent.external_events()
    await source.start(prompts.put)
    following = asyncio.create_task(source.serve_forever())
    try:
        yield prompts
    finally:
        following.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await following
        await source.stop()


async def test_a_turn_sends_robin_only_what_the_person_typed() -> None:
    robin = _Robin()
    async with _agent(robin, thread=None, repo="org/repo") as agent:
        # Robin has no thread until a first message asks it for one.
        assert agent.service_thread("dcode-thread") is None

        shown = await _turn(agent, "Fix the flaky test", thread="dcode-thread")

        assert agent.service_thread("dcode-thread") == _THREAD
        assert agent.service_thread("dcode-thread") == _THREAD

    assert robin.created == [
        {
            "prompt": "Fix the flaky test",
            "repo": "org/repo",
            "start": False,
            "visibility": "private",
        }
    ]
    (run,) = robin.started
    assert run["input"] == {
        "messages": [{"type": "human", "content": "Fix the flaky test"}]
    }
    assert "context" not in run
    # Quitting dcode or losing the connection must not stop a run that people
    # may be following in the web app or Slack.
    assert run["on_disconnect"] == "continue"
    assert set(run["stream_mode"]) == {"messages-tuple", "updates"}
    # Robin's own notes to its model are not part of the conversation.
    assert shown == [
        ((), "updates", _REPLY[0][1]),
        ((), "messages", "On it."),
        (("task:1",), "updates", {"model": {"messages": []}}),
    ]


async def test_a_turn_with_nothing_from_the_person_is_never_sent() -> None:
    """A run with no message makes Robin carry on with whatever it last did."""
    robin = _Robin()
    async with _agent(robin) as agent:
        only_a_note = {"messages": [{"role": "system", "content": "note"}]}
        turn = agent.astream(only_a_note, config=_config())
        with pytest.raises(RobinError, match="no message to send"):
            await anext(turn)

    assert robin.started == []


_APPROVAL = {
    "action_requests": [
        {"name": "deploy", "args": {"to": "staging"}, "description": "Deploy it?"}
    ],
    "review_configs": [
        {"action_name": "deploy", "allowed_decisions": ["approve", "reject"]}
    ],
}
"""A tool call Robin's runtime stops for, in the shape dcode's own agent asks in."""

_CONNECT = {
    "type": "credential_authorization_required",
    "message": "Connect the following integrations to continue.",
    "credentials": [
        {
            "slug": "linear",
            "provider": "Linear\x1b[2J",
            "connect_url": "https://connect.example.com/1",
        },
        # A link a terminal or a browser would not take as written is left out.
        {"slug": "notes", "connect_url": "http://connect.example.com/2"},
    ],
}
"""Accounts Robin's runtime stops to have connected, which no prompt here does."""


async def test_a_tool_call_robin_stops_for_is_asked_about_here() -> None:
    """The app asks it as it asks for a tool call of a thread on this machine."""
    robin = _Robin()
    robin.reply = (
        ("updates", {"__interrupt__": [{"id": "ask-1", "value": _APPROVAL}]}),
    )
    async with _agent(robin) as agent:
        events = await _turn(agent, "Deploy it")

    ((namespace, mode, update),) = [event for event in events if event[1] == "updates"]
    (asked,) = cast("dict[str, list[Interrupt]]", update)["__interrupt__"]
    assert (namespace, mode) == ((), "updates")
    assert isinstance(asked, Interrupt)
    assert (asked.id, asked.value) == ("ask-1", _APPROVAL)


async def test_a_tool_call_a_subagent_stops_for_is_asked_about_here() -> None:
    """Robin streams a subagent's stop under its name, then the main agent's."""
    robin = _Robin()
    stopped = {"__interrupt__": [{"id": "ask-1", "value": _APPROVAL}]}
    robin.reply = (("updates|tools:call-1", stopped), ("updates", stopped))
    async with _agent(robin) as agent:
        events = await _turn(agent, "Deploy it")

    updates = [event for event in events if event[1] == "updates"]
    assert [namespace for namespace, _, _ in updates] == [("tools:call-1",), ()]
    for _, _, update in updates:
        (asked,) = cast("dict[str, list[Interrupt]]", update)["__interrupt__"]
        assert isinstance(asked, Interrupt)
        assert (asked.id, asked.value) == ("ask-1", _APPROVAL)


async def test_the_answer_carries_on_the_run_robin_stopped() -> None:
    robin = _Robin()
    robin.replies = [
        (("updates", {"__interrupt__": [{"id": "ask-1", "value": _APPROVAL}]}),)
    ]
    answer = {"ask-1": {"decisions": [{"type": "approve"}]}}
    async with _agent(robin) as agent:
        await _turn(agent, "Deploy it")
        events = [
            event
            async for event in agent.astream(
                Command(resume=answer),
                stream_mode=["messages", "updates"],
                config=_config(),
            )
        ]

    _, answered = robin.started
    assert answered["command"] == {"resume": answer}
    # Robin starts a run from input, and one that only answers has none.
    assert answered.get("input") is None
    assert answered["on_disconnect"] == "continue"
    assert robin.created == []
    # What Robin did next is shown as any other turn's reply is.
    assert "messages" in {mode for _, mode, _ in events}


async def test_a_model_chosen_while_robin_waits_goes_with_the_next_message() -> None:
    """An answer carries on a run Robin has, which takes no model with it."""
    robin = _Robin()
    robin.replies = [
        (("updates", {"__interrupt__": [{"id": "ask-1", "value": _APPROVAL}]}),)
    ]
    async with _agent(robin) as agent:
        await _turn(agent, "Deploy it")
        agent.choose_model("b:fast", "medium")
        answering = agent.astream(
            Command(resume={"ask-1": {"decisions": [{"type": "approve"}]}}),
            stream_mode=["messages", "updates"],
            config=_config(),
        )
        async for _ in answering:
            pass
        waiting = await agent.model_choice(_THREAD)
        await _turn(agent, "And the docs")

    assert waiting is not None
    assert (waiting.model, waiting.effort) == ("b:fast", "medium")
    asked, answered, said = robin.started
    assert (asked.get("config"), answered.get("config")) == (None, None)
    assert said["config"]["configurable"]["agent_model_id"] == "b:fast"


async def test_an_answer_with_nothing_in_robin_to_answer_is_not_sent() -> None:
    robin = _Robin()
    async with _agent(robin, thread=None) as agent:
        with pytest.raises(RobinError, match="Nothing in Robin is waiting"):
            _ = [
                event
                async for event in agent.astream(
                    Command(resume={"ask-1": {"decisions": []}}), config=_config()
                )
            ]

    assert robin.started == []
    assert robin.created == []


@pytest.mark.parametrize(
    ("event", "message"),
    [
        (("error", {"error": "Boom", "message": "sandbox died"}), "sandbox died"),
        # What a terminal would take as an instruction is not passed on to it.
        (
            ("error", {"message": "sandbox\x1b[2J died\r\nagain"}),
            r"^Robin's run failed: sandbox \[2J died again$",
        ),
    ],
)
async def test_a_turn_robin_cannot_finish_here_says_why(
    event: tuple[str, object], message: str
) -> None:
    robin = _Robin()
    robin.reply = (event,)
    async with _agent(robin) as agent:
        with pytest.raises(RobinError, match=message):
            await _turn(agent, "Hello")


@pytest.mark.parametrize(
    ("interruption", "text", "links"),
    [
        (
            {"id": "1", "value": _CONNECT},
            "Robin is waiting for you to connect: Linear [2J, notes.",
            (("Connect Linear [2J", "https://connect.example.com/1"),),
        ),
        (
            {"id": "1", "value": "Which branch?"},
            "Robin is waiting for input on the web.",
            (),
        ),
        ({"value": _APPROVAL}, "Robin is waiting for input on the web.", ()),
    ],
)
async def test_web_only_interrupt_hands_off_without_resending(
    interruption: dict[str, Any], text: str, links: tuple[tuple[str, str], ...]
) -> None:
    robin = _Robin()
    robin.reply = (("updates", {"__interrupt__": [interruption]}),)
    async with _agent(robin) as agent:
        events = await _turn(agent, "Hello")

    assert events == [
        (
            (),
            "custom",
            RobinWebAction(text, f"{_PAGES}/agents/{_THREAD}", links, paused=True),
        )
    ]
    assert len(robin.started) == 1


async def test_workflow_approval_links_to_review_without_pausing_run() -> None:
    robin = _Robin()
    review_url = "https://reviews.example.com/workflow/123"

    def tool_result(
        artifact: object, content: str = "Push blocked"
    ) -> tuple[str, object]:
        return (
            "messages",
            [
                {
                    "type": "tool",
                    "tool_call_id": "push",
                    "status": "error",
                    "content": content,
                    "artifact": artifact,
                },
                {},
            ],
        )

    pending = tool_result({"workflow_push_approval": {"url": review_url}})
    robin.reply = (
        tool_result(
            None,
            json.dumps(
                {
                    "error_type": "WorkflowPushApprovalRequired",
                    "workflow_approval_status": "approval_required",
                    "fingerprint": "a" * 64,
                }
            ),
        ),
        tool_result({"workflow_push_approval": {"url": "http://reviews.example.com"}}),
        pending,
        pending,
        ("messages", [{"type": "AIMessageChunk", "content": "Waiting to push."}, {}]),
    )
    async with _agent(robin) as agent:
        events = await _turn(agent, "Push it")

    assert [event for event in events if event[1] == "custom"] == [
        (
            (),
            "custom",
            RobinWebAction(
                "Push paused for workflow approval.",
                review_url,
            ),
        )
    ]
    assert events[-1] == ((), "messages", "Waiting to push.")


_UNPRINTABLE = "Fix\x1b[2J\x1b]52;c;QUJD the\ttest\nsecond line\x00"
"""A title carrying a screen clear, a clipboard write, and a line break."""

_PRINTED = "Fix [2J ]52;c;QUJD the test second line"
"""The same title with nothing left a terminal would act on."""


async def test_a_name_from_robin_reaches_the_terminal_as_plain_text() -> None:
    """Titles are typed by people, in any of Robin's clients."""
    other = str(UUID(int=2))
    robin = _Robin()
    robin.summary = {"title": _UNPRINTABLE, "branch": "fix\x1b[31m-it"}
    robin.listed = (200, [{"id": other, "title": _UNPRINTABLE}])
    robin.options["models"][0]["label"] = "Careful\x1b[5m"
    async with _agent(robin) as agent:
        described = await agent.describe(_THREAD)
        listed = await agent.recent_threads(_THREAD)
        choice = await agent.model_choice(_THREAD)

    assert described == HostedThread(title=_PRINTED, branch="fix [31m-it")
    assert [entry.title for entry in listed] == [_PRINTED]
    assert choice is not None
    assert choice.models[0].label == "Careful [5m"


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (
            httpx.Response(429),
            (
                "Robin could not take the request (HTTP 429). Your message was "
                "not sent. Try again in a moment."
            ),
        ),
        (
            httpx.Response(401, json={"detail": "Not authenticated"}),
            (
                "Robin did not accept your sign-in (HTTP 401). Your message was "
                "not sent. Quit and open Robin again to sign in."
            ),
        ),
        (
            httpx.Response(403, json={"detail": "Not your thread"}),
            (
                "Robin refused the request (HTTP 403). Your message was not "
                "sent. You may not have access to this thread or repository."
            ),
        ),
        (
            httpx.Response(404),
            "Robin no longer has this thread. Your message was not sent.",
        ),
        (
            httpx.ConnectError("no route to host"),
            "Robin could not be reached, so your message was not sent.",
        ),
    ],
)
async def test_a_message_robin_never_took_says_it_was_not_sent(
    monkeypatch: pytest.MonkeyPatch, answer: httpx.Response | Exception, said: str
) -> None:
    robin = _Robin()

    def refuse(request: httpx.Request) -> httpx.Response:
        del request
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(robin, "_start", refuse)
    async with _agent(robin) as agent:
        with pytest.raises(RobinError) as trouble:
            await _turn(agent, "Hello")

    assert str(trouble.value) == said


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (
            httpx.Response(503),
            (
                "Robin could not take the request (HTTP 503). Your message may "
                "not have arrived: check the thread with /open web before "
                "sending it again."
            ),
        ),
        (
            httpx.ReadTimeout("no answer"),
            (
                "The connection to Robin was lost. Your message may not have "
                "arrived: check the thread with /open web before sending it again."
            ),
        ),
    ],
)
async def test_a_message_robin_may_have_taken_is_not_called_unsent(
    monkeypatch: pytest.MonkeyPatch, answer: httpx.Response | Exception, said: str
) -> None:
    # The request was made and its answer is what failed, so Robin may be
    # working on the message already: sending it again would run it twice.
    robin = _Robin()

    def fail(request: httpx.Request) -> httpx.Response:
        del request
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(robin, "_start", fail)
    async with _agent(robin) as agent:
        with pytest.raises(RobinError) as trouble:
            await _turn(agent, "Hello")

    assert str(trouble.value) == said


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (503, r"could not take the request \(HTTP 503\)\. Your message was not sent"),
        # No thread yet, so not one Robin "no longer has".
        (404, r"could not start a thread \(HTTP 404\)\. Your message was not sent"),
    ],
)
async def test_a_thread_robin_cannot_create_says_the_message_was_not_sent(
    answer: int, said: str
) -> None:
    class _TakesNoThreads(_Robin):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/threads"):
                return httpx.Response(answer)
            return super().__call__(request)

    robin = _TakesNoThreads()
    async with _agent(robin, thread=None) as agent:
        with pytest.raises(RobinError, match=said):
            await _turn(agent, "Hello", thread="new")

    assert robin.started == []


async def test_a_page_in_place_of_a_new_thread_says_the_message_was_not_sent() -> None:
    class _AnswersWithAPage(_Robin):
        def __call__(self, request: httpx.Request) -> httpx.Response:
            if request.method == "POST" and request.url.path.endswith("/threads"):
                return httpx.Response(200, text="<html>Sign in to continue</html>")
            return super().__call__(request)

    robin = _AnswersWithAPage()
    async with _agent(robin, thread=None) as agent:
        with pytest.raises(RobinError) as trouble:
            await _turn(agent, "Hello", thread="new")

    assert str(trouble.value) == (
        "Robin did not return a thread ID. Your message was not sent."
    )
    assert robin.started == []


async def test_a_connection_lost_mid_run_says_robin_keeps_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robin = _Robin()

    class _Dropped(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'event: metadata\ndata: {"run_id": "typed-1"}\n\n'
            msg = "peer closed connection"
            raise httpx.RemoteProtocolError(msg)

    def start(request: httpx.Request) -> httpx.Response:
        del request
        headers = {"content-type": "text/event-stream"}
        return httpx.Response(200, headers=headers, stream=_Dropped())

    monkeypatch.setattr(robin, "_start", start)
    async with _agent(robin) as agent:
        with pytest.raises(RobinError) as trouble:
            await _turn(agent, "Hello")

    assert str(trouble.value) == (
        "The connection to Robin was lost. Robin keeps working: open the "
        "thread again to see where it got to."
    )


async def test_history_is_what_people_typed_and_what_robin_did() -> None:
    robin = _Robin()
    robin.saved = [
        {"type": "human", "content": '<dynamic-context kind="run">x</dynamic-context>'},
        {"type": "human", "content": _envelope("Is 1 &lt; 2?")},
        {"type": "ai", "content": "Yes."},
    ]
    async with _agent(robin) as agent:
        state = await agent.aget_state(_config())

        assert await agent.aget_state(_config("not-in-robin-yet")) is None

    assert [message["content"] for message in state.values["messages"]] == [
        "Is 1 < 2?",
        "Yes.",
    ]


async def test_interrupting_stops_the_thread_the_way_robins_stop_button_does() -> None:
    robin = _Robin()
    robin.runs = {
        "done": robin.elsewhere("done", "Earlier", status="success"),
        "queued": robin.elsewhere("queued", "Next", status="pending"),
        "going": robin.elsewhere("going", "Now", status="running"),
    }
    async with _agent(robin) as agent:
        await _cut_short(agent, asked=True)

    # One request naming the thread. Robin finds the runs under way itself:
    # the one this turn started, and the ones other clients had going.
    assert robin.stops == [_THREAD]
    assert sorted(robin.cancelled) == ["going", "queued", "typed-1"]


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        (502, "Robin could not be told to stop (HTTP 502)."),
        (401, "Robin did not accept your sign-in (HTTP 401), so it was not told"),
        (403, "Robin could not be told to stop (HTTP 403)."),
        (404, "Robin could not be told to stop (HTTP 404)."),
    ],
)
async def test_a_stop_robin_did_not_take_is_said(answer: int, said: str) -> None:
    """The app shows the turn as interrupted whatever became of the request."""
    robin = _Robin()
    robin.runs = {"going": robin.elsewhere("going", "Now", status="running")}
    robin.wont_stop_thread = answer
    async with _agent(robin) as agent:
        with pytest.raises(RobinError, match=re.escape(said)) as refused:
            await _cut_short(agent, asked=True)

    assert "Robin may still be working in this thread" in str(refused.value)
    assert robin.cancelled == []


async def test_a_thread_with_nothing_left_to_stop_is_not_a_failed_stop() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        turn = await _started(agent)
        agent.stop_asked()
        await turn.aclose()
        # The run ended on its own before Robin heard the request.
        robin.runs["typed-1"]["status"] = "success"
        await agent.acancel_active_runs(_config())

    assert robin.stops == [_THREAD]
    assert robin.cancelled == []


async def test_a_stop_that_cannot_reach_robin_is_said() -> None:
    robin = _Robin()
    robin.runs = {"going": robin.elsewhere("going", "Now", status="running")}
    async with _agent(robin) as agent:
        turn = await _started(agent)
        agent.stop_asked()
        await turn.aclose()
        robin.unreachable = True
        with pytest.raises(RobinError, match="Robin could not be reached, so it was"):
            await agent.acancel_active_runs(_config())

    assert robin.cancelled == []


@contextlib.asynccontextmanager
async def _slow_to_answer(
    robin: _Robin,
) -> AsyncIterator[tuple[RobinAgent, asyncio.Event, asyncio.Event]]:
    """Open a thread on a Robin that takes a message but holds its answer back.

    Yields the agent, an event set once Robin has the message, and one that
    lets Robin answer.
    """
    taken = asyncio.Event()
    answer = asyncio.Event()

    async def held(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/runs/stream"):
            taken.set()
            await answer.wait()
        return robin(request)

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(held)
    ) as http:
        yield RobinAgent(RobinClient(http), thread=_THREAD, repo=None), taken, answer


async def _taken_back(agent: RobinAgent, taken: asyncio.Event, *, asked: bool) -> None:
    """Send a message and end its turn before Robin answers, as Esc does."""
    turn = asyncio.create_task(_turn(agent, "Hello"))
    await asyncio.wait_for(taken.wait(), timeout=5)
    if asked:
        agent.stop_asked()
    turn.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await turn
    await agent.acancel_active_runs(_config())


@pytest.mark.parametrize("names_its_run", [True, False])
async def test_esc_before_robin_answers_still_stops_what_the_message_started(
    *, names_its_run: bool
) -> None:
    """Robin registers the run after the turn here has already ended."""
    robin = _Robin()
    robin.names_its_run = names_its_run
    async with _slow_to_answer(robin) as (agent, taken, answer):
        await _taken_back(agent, taken, asked=True)
        # Robin has no run to list yet, so there was nothing to stop.
        assert robin.cancelled == []

        answer.set()
        await asyncio.wait_for(asyncio.gather(*agent._late_stops), timeout=5)

    assert robin.cancelled == ["typed-1"]


async def test_esc_pressed_again_while_the_first_is_seen_to_still_stops_robin() -> None:
    """The turn has ended by the second press, and the app is still clearing up."""
    robin = _Robin()
    async with _agent(robin) as agent:
        turn = await _started(agent)
        agent.stop_asked()
        await turn.aclose()
        agent.stop_asked()
        await agent.acancel_active_runs(_config())

        # A press with nothing under way still asks for nothing.
        agent.stop_asked()
        await agent.acancel_active_runs(_config())

    assert robin.cancelled == ["typed-1"]


async def test_esc_pressed_again_stops_robin_even_if_the_app_never_gets_to_ask() -> (
    None
):
    """The second press cancels the app's clearing up, and its request with it."""
    robin = _Robin()
    async with _agent(robin) as agent:
        turn = await _started(agent)
        agent.stop_asked()
        await turn.aclose()
        agent.stop_asked()
        await asyncio.wait_for(asyncio.gather(*agent._stops), timeout=5)

    assert robin.cancelled == ["typed-1"]


async def test_a_stop_the_app_gives_up_waiting_for_still_reaches_robin() -> None:
    """And the next message waits for it, so the stop cannot catch that one."""
    robin = _Robin()
    stopping = asyncio.Event()
    answer = asyncio.Event()

    async def held(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/cancel"):
            stopping.set()
            await answer.wait()
        return robin(request)

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(held)
    ) as http:
        agent = RobinAgent(RobinClient(http), thread=_THREAD)
        turn = await _started(agent)
        agent.stop_asked()
        await turn.aclose()
        asking = asyncio.create_task(agent.acancel_active_runs(_config()))
        await asyncio.wait_for(stopping.wait(), timeout=5)
        asking.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asking

        following = asyncio.create_task(_turn(agent, "Next"))
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(robin.started) == 1

        answer.set()
        await asyncio.wait_for(following, timeout=5)

    assert robin.cancelled == ["typed-1"]
    assert len(robin.started) == 2


async def test_esc_pressed_again_before_robin_answers_still_stops_robin() -> None:
    robin = _Robin()
    async with _slow_to_answer(robin) as (agent, taken, answer):
        turn = asyncio.create_task(_turn(agent, "Hello"))
        await asyncio.wait_for(taken.wait(), timeout=5)
        agent.stop_asked()
        turn.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await turn
        agent.stop_asked()
        await agent.acancel_active_runs(_config())

        answer.set()
        await asyncio.wait_for(asyncio.gather(*agent._late_stops), timeout=5)

    assert robin.cancelled == ["typed-1"]


async def test_a_message_robin_has_not_answered_stands_when_nobody_asked_to_stop() -> (
    None
):
    """The app closing, or its turn failing, ends the turn the same way."""
    robin = _Robin()
    async with _slow_to_answer(robin) as (agent, taken, answer):
        await _taken_back(agent, taken, asked=False)
        answer.set()
        for _ in range(5):
            await asyncio.sleep(0.01)

        assert agent._late_stops == set()

    assert robin.cancelled == []


async def test_a_turn_cancelled_without_anyone_asking_leaves_robin_working() -> None:
    """The app cancels its turn when it fails too, which reaches here like Esc."""
    robin = _Robin()
    robin.runs = {"going": robin.elsewhere("going", "Now", status="running")}
    async with _agent(robin) as agent:
        await _cut_short(agent, asked=False)
        assert robin.cancelled == []

        # Asking counts once, for the turn it was asked of.
        await _cut_short(agent, asked=True)
        stopped = list(robin.cancelled)
        assert stopped
        await _cut_short(agent, asked=False)

    assert robin.cancelled == stopped


async def test_asking_with_no_turn_under_way_does_not_stop_a_later_one() -> None:
    """Esc can land on a turn that never reached Robin, which leaves no cleanup."""
    robin = _Robin()
    robin.runs = {"going": robin.elsewhere("going", "Now", status="running")}
    async with _agent(robin) as agent:
        agent.stop_asked()
        # A later turn ends cancelled before it starts, with nobody asking.
        await agent.acancel_active_runs(_config())

    assert robin.cancelled == []


async def test_closing_the_app_leaves_robin_working() -> None:
    robin = _Robin()
    robin.runs = {"going": robin.elsewhere("going", "Now", status="running")}
    async with _agent(robin) as agent:
        # Esc, then quitting before the turn has finished being cancelled.
        turn = await _started(agent)
        agent.stop_asked()
        agent.detach()
        await turn.aclose()
        await agent.acancel_active_runs(_config())

    assert robin.cancelled == []


@pytest.mark.parametrize(
    ("value", "mode", "refused"),
    [
        ("Fix the test", "normal", False),
        ("/help", "command", False),
        ("/THEME dark", "command", False),
        ("/agents", "command", True),
        ("/model", "command", False),
        ("/effort high", "command", False),
        ("/rename A name", "command", False),
        ("/threads", "command", False),
        ("/clear", "command", False),
        ("/force-clear", "command", True),
        # A shell command runs in Robin's sandbox, when its terminal takes it.
        ("ls", "shell", False),
        ("!!ls", "shell_incognito", False),
        ("echo one\necho two", "shell", True),
        ("", "shell", True),
        ("/open desktop", "command", False),
        ("/trace", "command", False),
        # Text that only looks like a command is a message for Robin.
        ("/model", "normal", False),
    ],
)
async def test_only_inputs_a_robin_thread_can_honor_are_let_through(
    value: str, mode: str, *, refused: bool
) -> None:
    async with _agent(_Robin()) as agent:
        assert (agent.unavailable_reason(value, mode) is not None) is refused


async def test_a_shell_command_runs_in_the_threads_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ran: list[tuple[Terminal, str, str | None]] = []

    async def run(  # noqa: RUF029 - replaces an async function
        terminal: Terminal, command: str, *, origin: str | None = None
    ) -> tuple[str, int | None]:
        ran.append((terminal, command, origin))
        return "On branch fix-flaky-test", 0

    monkeypatch.setattr(robin_terminal, "run", run)
    robin = _Robin()
    async with _agent(robin) as agent:
        printed = await agent.run_shell(_THREAD, "git status")

    assert printed == ("On branch fix-flaky-test", 0)
    assert robin.sandbox is not None
    named = Terminal(robin.sandbox["url"], "open-swe-terminal", "ticket-1")
    # The origin is the one Robin's own app would connect from.
    assert ran == [(named, "git status", "https://robin.example.com")]
    # A message is what starts a run: a command alone asks Robin's model nothing.
    assert robin.started == []


@pytest.mark.parametrize(
    ("thread", "sandbox", "message", "asked"),
    [
        (None, True, "no sandbox for this thread yet. Send a message first", 0),
        (_THREAD, False, "no sandbox ready for this thread yet", 1),
    ],
    ids=["no thread", "no sandbox"],
)
async def test_a_command_with_no_sandbox_to_run_in_says_so(
    thread: str | None,
    *,
    sandbox: bool,
    message: str,
    asked: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(robin_terminal, "run", AsyncMock(side_effect=AssertionError))
    robin = _Robin()
    if not sandbox:
        robin.sandbox = None
    async with _agent(robin, thread=thread) as agent:
        with pytest.raises(RobinError, match=message):
            await agent.run_shell(_THREAD, "ls")

    assert robin.terminals == asked


async def test_a_shell_command_without_the_extra_says_how_to_get_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(robin_agent, "find_spec", lambda _name: None)
    async with _agent(_Robin()) as agent:
        reason = agent.unavailable_reason("ls", "shell")

    assert reason is not None
    assert reason.startswith("Robin needs the `robin` extra")
    assert "install robin`" in reason


async def test_every_command_a_robin_thread_is_offered_is_one_it_runs() -> None:
    from deepagents_code.command_registry import get_slash_commands

    async with _agent(_Robin()) as agent:
        offered = {
            entry.name
            for entry in get_slash_commands(hosted="Robin")
            if agent.unavailable_reason(entry.name, "command") is None
        }

    assert {"/open", "/local", "/trace", "/help", "/quit", "/theme", "/vim"} <= offered
    assert {"/resume", "/clear", "/rename", "/model", "/effort", "/cost"} <= offered
    # Keeping dcode itself up to date has nothing to do with where the agent runs.
    assert {"/update", "/auto-update", "/version"} <= offered
    assert not {"/agents", "/goal", "/offload", "/yolo", "/mcp", "/robin"} & offered


async def test_a_command_goes_by_any_of_its_names_in_a_robin_thread() -> None:
    from deepagents_code.command_registry import COMMANDS

    async with _agent(_Robin()) as agent:
        uneven = [
            (command.name, alias)
            for command in COMMANDS
            for alias in command.aliases
            if (agent.unavailable_reason(command.name, "command") is None)
            != (agent.unavailable_reason(alias, "command") is None)
        ]

    # `/about` is `/version` under another name, so it is let through as well.
    assert uneven == []


async def test_every_command_a_hosted_tip_names_is_one_a_robin_thread_runs() -> None:
    from deepagents_code.tui.widgets.startup_tip import _HOSTED_TIPS

    named = {
        word for tip in _HOSTED_TIPS for word in tip.split() if word.startswith("/")
    }

    async with _agent(_Robin()) as agent:
        for command in named:
            assert agent.unavailable_reason(command, "command") is None


async def test_the_deployment_is_told_apart_by_its_host() -> None:
    async with _agent(_Robin()) as agent:
        assert (agent.label, agent.place) == ("Robin", "robin.example.com")


async def test_a_look_alike_host_is_shown_as_the_name_it_really_is() -> None:
    """Cyrillic letters that read as `apple.com` are another host entirely."""
    api = "https://xn--80ak6aa92e.com/dashboard/api"
    async with httpx.AsyncClient(
        base_url=api, transport=httpx.MockTransport(_Robin())
    ) as http:
        agent = RobinAgent(RobinClient(http), thread=_THREAD, repo=None)

        assert agent.place == "xn--80ak6aa92e.com"


async def test_a_new_thread_already_says_which_repository_it_was_opened_for() -> None:
    robin = _Robin()
    async with _agent(robin, thread=None, repo="org/repo") as agent:
        assert await agent.describe("dcode-thread") == HostedThread(
            repository="org/repo", model="Auto", started=False
        )


async def test_the_persons_threads_are_listed_as_robin_lists_them() -> None:
    other = str(UUID(int=2))
    robin = _Robin()
    robin.listed = (
        200,
        [
            {
                "id": _THREAD,
                "title": "Fix the flaky test",
                "repoFullName": "org/repo",
                "branch": "fix-flaky-test",
                "status": "running",
                "createdAt": 1_699_000_000_000,
                "updatedAt": 1_700_000_000_000,
            },
            # What Robin leaves out, or fills with something unreadable, is
            # simply not shown.
            {
                "id": other,
                "title": "",
                "status": "idle",
                "createdAt": True,
                "updatedAt": "today",
            },
            {"title": "A thread with no ID cannot be opened"},
            # Nor can one whose ID is not a thread ID: a chosen thread goes to
            # a new dcode on its command line.
            {"id": "--model", "title": "Not a thread ID"},
            # A thread listed twice is one thread.
            {"id": other.upper(), "title": "Listed again"},
            "not a thread",
        ],
    )
    async with _agent(robin) as agent:
        listed = await agent.recent_threads(_THREAD)

    assert listed == [
        HostedThreadEntry(
            thread=_THREAD,
            title="Fix the flaky test",
            repository="org/repo",
            branch="fix-flaky-test",
            created=datetime.fromtimestamp(1_699_000_000, tz=UTC),
            updated=datetime.fromtimestamp(1_700_000_000, tz=UTC),
            working=True,
        ),
        HostedThreadEntry(thread=other, title="(untitled)"),
    ]


@pytest.mark.parametrize(
    "set_aside",
    [
        {"resolved": True},
        {"source": "slack"},
        {"source": "schedule"},
        {"threadCategory": "automation"},
    ],
)
async def test_threads_robins_own_list_sets_aside_are_left_out(
    set_aside: dict[str, object],
) -> None:
    other = str(UUID(int=2))
    robin = _Robin()
    robin.listed = (
        200,
        [
            # The open thread is listed whatever started it.
            {"id": _THREAD, "title": "Open here", **set_aside},
            {"id": other, "title": "Set aside", **set_aside},
            {"id": str(UUID(int=3)), "title": "Kept", "source": "dashboard"},
        ],
    )
    async with _agent(robin) as agent:
        listed = await agent.recent_threads(_THREAD)

    assert [entry.title for entry in listed] == ["Open here", "Kept"]


async def test_no_listed_thread_is_the_open_one_before_the_first_message() -> None:
    robin = _Robin()
    robin.listed = (
        200,
        [
            {"id": _THREAD, "title": "Set aside", "resolved": True},
            {"id": str(UUID(int=2)), "title": "Kept"},
        ],
    )
    async with _agent(robin, thread=None) as agent:
        listed = await agent.recent_threads("dcode-thread")

    # Nothing is open in Robin yet, so nothing set aside is listed as if it were.
    assert [entry.title for entry in listed] == ["Kept"]


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ((500, {"detail": "down"}), "could not list your threads (HTTP 500)."),
        ((200, {"detail": "no list"}), "did not answer with a list of threads."),
    ],
)
async def test_a_list_robin_cannot_give_says_why(
    answer: tuple[int, object], said: str
) -> None:
    robin = _Robin()
    robin.listed = answer
    async with _agent(robin) as agent:
        with pytest.raises(RobinError) as refused:
            await agent.recent_threads(_THREAD)

    assert str(refused.value) == said


async def test_robin_is_asked_for_the_threads_its_own_app_would_list() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        await agent.recent_threads(_THREAD)

    assert robin.asked_to_list == [
        [
            ("owned", "true"),
            ("resolved", "false"),
            ("scope", "interactive"),
            ("exclude_source", "slack"),
            ("exclude_source", "schedule"),
            ("sort_by", "updated_at"),
            ("limit", "50"),
        ]
    ]


async def test_where_robin_serves_its_pages_is_asked_once() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        local = agent.open_thread(_THREAD)
        first = await agent.thread_url(local)
        again = await agent.thread_url(local)

    assert first == again == f"{_PAGES}/agents/{_THREAD}"
    assert robin.asked_for_pages == 1


async def test_pages_named_with_no_address_at_all_are_not_linked_to() -> None:
    robin = _Robin()
    robin.pages = "https://[half"
    async with _agent(robin) as agent:
        page = await agent.thread_url(agent.open_thread(_THREAD))

    assert page == f"https://robin.example.com/agents/{_THREAD}"


async def test_history_shares_the_watchers_first_run_list() -> None:
    robin = _Robin()
    robin.runs = {"web": robin.elsewhere("web", "Continue", status="running")}
    robin.saved = [
        {"type": "ai", "content": "Earlier"},
        {"type": "human", "content": _envelope("Continue")},
    ]
    listing = asyncio.Event()
    release = asyncio.Event()
    requests = 0

    async def served(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        if request.url.path.endswith(_RUNS):
            requests += 1
            listing.set()
            await release.wait()
        return robin(request)

    async with _agent(served) as agent, _prompts(agent) as prompts:
        await asyncio.wait_for(listing.wait(), timeout=5)
        # Start loading history before the watcher gets its response.
        asyncio.get_running_loop().call_soon(release.set)
        state = await agent.aget_state(_config())
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    assert requests == 1
    assert [m["content"] for m in state.values["messages"]] == ["Earlier"]
    assert prompt.payload == "Continue"


async def test_a_threads_state_is_read_after_its_runs_are_listed() -> None:
    """A run listed as finished is left to the state to show, so the state is later."""
    robin = _Robin()
    robin.runs = {"web": robin.elsewhere("web", "Do it", status="success")}
    robin.saved = [{"type": "human", "content": _envelope("Do it"), "id": "h1"}]

    def served(request: httpx.Request) -> httpx.Response:
        answer = robin(request)
        if request.method == "GET" and request.url.path.endswith(_RUNS):
            # The run ended just before it was listed, so a state read
            # before the list was asked for would not have its answer yet.
            robin.saved.append({"type": "ai", "content": "Done.", "id": "a1"})
        return answer

    async with _agent(served) as agent, _prompts(agent):
        state = await agent.aget_state(_config(agent.open_thread(_THREAD)))

    assert [said["content"] for said in state.values["messages"]][-1] == "Done."


async def test_the_open_thread_is_listed_when_robin_leaves_it_out() -> None:
    """Robin lists what its own app would: not a thread from Slack, say."""
    other = "66666666-6666-4666-8666-666666666666"
    robin = _Robin()
    robin.listed = (
        200,
        [
            {"id": other, "title": "Newer", "updatedAt": 2_000_000},
            {"id": "77777777-7777-4777-8777-777777777777", "title": "Older"},
        ],
    )
    robin.summary = {
        "id": _THREAD,
        "title": "From Slack",
        "source": "slack",
        "updatedAt": 3_000_000,
    }
    async with _agent(robin) as agent:
        listed = await agent.recent_threads(agent.open_thread(_THREAD))

    assert [entry.title for entry in listed] == ["From Slack", "Newer", "Older"]


async def test_a_question_robin_never_answers_is_given_up_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client waits minutes for a run's next event, but not for a thread's state."""
    monkeypatch.setattr(robin_agent, "_QUESTION_WAIT", 0.05)
    robin = _Robin()

    async def served(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/state"):
            await asyncio.sleep(30)
        return robin(request)

    async with _agent(served) as agent:
        with pytest.raises(httpx.ReadTimeout):
            await agent.aget_state(_config(agent.open_thread(_THREAD)))


async def _moved(agent: RobinAgent, thread: str) -> Any:  # noqa: ANN401 - a `StateSnapshot`
    """Show another thread the way the app does, and say what it loaded."""
    local = agent.open_thread(thread)
    state = await agent.aget_state(_config(local))
    agent.thread_shown(local)
    return state


async def test_another_thread_is_shown_and_followed_in_place() -> None:
    robin = _TwoThreads()
    robin.other.saved = [{"type": "ai", "content": "Earlier, there.", "id": "b1"}]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        state = await _moved(agent, _OTHER)
        # What starts in the thread left is no longer this terminal's to show.
        robin.first.starting = [
            robin.first.elsewhere("left", "Asked where we were", status="running")
        ]
        robin.other.starting = [
            robin.other.elsewhere("web", "Asked on the web", status="running")
        ]
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        shown = await _replayed(agent, prompt, _OTHER)
        typed = await _turn(agent, "And this", _OTHER)

    assert [said["content"] for said in state.values["messages"]] == ["Earlier, there."]
    assert prompt.payload == "Asked on the web"
    assert prompts.empty()
    assert robin.other.joined == [("web", "-1")]
    assert ((), "messages", "On it.") in shown
    assert ((), "messages", "On it.") in typed
    assert len(robin.other.started) == 1
    assert robin.first.started == []


class _MovesWhileAsked(_TwoThreads):
    """Shows the other thread at the moment the first is asked for its runs."""

    def __init__(self) -> None:
        super().__init__()
        self.agent: RobinAgent | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        agent, self.agent = self.agent, None
        listing = request.method == "GET" and request.url.path.endswith(_RUNS)
        if agent is not None and listing:
            agent.thread_shown(agent.open_thread(_OTHER))
            self.first.runs["left"] = self.first.elsewhere(
                "left", "Asked where we were", status="running"
            )
        else:
            self.agent = agent
        return super().__call__(request)


async def test_a_run_found_in_the_thread_just_left_is_not_shown_in_the_next() -> None:
    """The follower of the thread left can take a step before it is stopped."""
    robin = _MovesWhileAsked()
    robin.other.starting = [
        robin.other.elsewhere("web", "Asked on the web", status="running")
    ]
    async with _agent(robin) as agent:
        robin.agent = agent
        async with _prompts(agent) as prompts:
            prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    assert prompt.payload == "Asked on the web"
    assert prompts.empty()
    assert "left" in robin.first.runs


async def test_a_thread_that_could_not_be_opened_leaves_the_open_one_followed() -> None:
    robin = _TwoThreads()
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        local = agent.open_thread(_OTHER)
        await agent.aget_state(_config(local))
        # The app could not show it, and says it still shows the first.
        agent.thread_shown(_THREAD)
        robin.first.starting = [
            robin.first.elsewhere("web", "Asked on the web", status="running")
        ]
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    assert prompt.payload == "Asked on the web"
    assert robin.other.watched == 0


async def test_what_robin_is_doing_in_the_thread_left_is_found_on_coming_back() -> None:
    """Leaving stops nothing, and a run typed here is then one to watch again."""
    robin = _TwoThreads()
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        await _turn(agent, "Fix the test")
        await _moved(agent, _OTHER)
        await _moved(agent, _THREAD)
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        sent_from = agent.next_turn_shows(prompt.correlation_id)

    assert prompt.payload == "Fix the test"
    assert prompt.correlation_id == "typed-1"
    # It was typed in this terminal, which needs no saying.
    assert sent_from is None
    assert robin.first.cancelled == []


async def test_a_turn_for_a_run_of_the_thread_left_sends_nothing() -> None:
    """The app can start a turn for a prompt it was handed just before it moved."""
    robin = _TwoThreads()
    robin.first.starting = [
        robin.first.elsewhere("web", "Asked on the web", status="running")
    ]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        await _moved(agent, _OTHER)
        shown = await _replayed(agent, prompt, _OTHER)

    assert shown == []
    assert robin.first.started == []
    assert robin.other.started == []


async def test_a_new_thread_starts_where_the_one_left_works() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        # Robin has said where the open thread works: a session opened on a
        # thread was told no repository of its own.
        await agent.describe(_THREAD)
        agent.thread_shown("new")
        described = await agent.describe("new")
        await _turn(agent, "Fix the test", "new")

    assert described is not None
    assert (described.repository, described.started) == ("org/repo", False)
    assert [made["repo"] for made in robin.created] == ["org/repo"]
    assert agent.service_thread("new") == _THREAD


async def test_a_thread_is_described_as_robin_lists_it() -> None:
    robin = _Robin()
    async with _agent(robin, thread=None) as agent:
        # Before the first message there is no thread to ask Robin about, and
        # that is an answer: the app tells a first turn that opens a pull
        # request apart by the thread having had none.
        assert await agent.describe("dcode-thread") == HostedThread(
            model="Auto", started=False
        )
        assert robin.started == []

        await _turn(agent, "Fix the flaky test", thread="dcode-thread")

        assert await agent.describe("dcode-thread") == HostedThread(
            title="Fix the flaky test",
            title_pending=True,
            repository="org/repo",
            branch="fix-flaky-test",
            model="openai:gpt-5",
            effort="medium",
            cost_usd=0.42,
            trace_url="https://smith.example.com/o/workspace/trace/1",
        )

        # A thread with no repository names none, and only a link a browser
        # can safely be handed counts as a trace.
        robin.summary = {
            "repoFullName": "",
            "branch": None,
            "model": "gpt-5",
            "costUsd": "free",
            "traceUrl": "file:///etc/hosts",
        }
        assert await agent.describe("dcode-thread") == HostedThread(
            model="gpt-5", title_pending=True
        )
        robin.summary = None
        assert await agent.describe("dcode-thread") is None


async def test_new_thread_title_pending_clears_once_robin_titles_or_renames_it() -> (
    None
):
    prompt = "Investigate why auto thread title generation is not updating\n" + (
        "x" * 60
    )
    seed = prompt[:80]
    robin = _Robin()
    robin.summary = {"title": seed, "model": "openai:gpt-5"}
    async with _agent(robin, thread=None) as agent:
        await _turn(agent, prompt, thread="dcode-thread")

        first = await agent.describe("dcode-thread")
        assert first is not None
        assert first.title_pending is True

        # Once Robin stores the generated title, polling stops.
        robin.summary = {"title": "Fix auto thread title in dcode robin"}
        generated = await agent.describe("dcode-thread")
        assert generated is not None
        assert generated.title == "Fix auto thread title in dcode robin"
        assert generated.title_pending is False

        # An explicit backend flag overrides the client-side seed heuristic.
        robin.summary = {
            "title": "Fix auto thread title in dcode robin",
            "titlePending": True,
        }
        flagged = await agent.describe("dcode-thread")
        assert flagged is not None
        assert flagged.title_pending is True

    # Renaming a newly created thread also clears its pending seed state.
    robin_renamed = _Robin()
    robin_renamed.summary = {"title": "Quick question"}
    async with _agent(robin_renamed, thread=None) as agent:
        await _turn(agent, "Quick question", thread="dcode-thread")
        await agent.rename("dcode-thread", "Quick question")
        described = await agent.describe("dcode-thread")
        assert described is not None
        assert described.title_pending is False


@pytest.mark.parametrize(
    ("priced", "expected_cost", "estimated"),
    [
        ({}, 2.42, True),
        ({"first": 1.0}, 2.0, True),
        ({"first": 0, "second": 0.5}, 0.5, False),
    ],
)
async def test_robin_thread_cost_uses_estimates_only_for_unpriced_runs(
    priced: dict[str, float], expected_cost: float, *, estimated: bool
) -> None:
    robin = _Robin()
    robin.summary = {
        "costUsd": sum(priced.values()) if priced else None,
        "runCosts": priced,
        "runCostEstimates": {"first": 1.42, "second": 1.0},
    }
    async with _agent(robin) as agent:
        thread = await agent.describe(_THREAD)

    assert thread is not None
    assert thread.cost_usd == pytest.approx(expected_cost)
    assert thread.cost_estimated is estimated


@pytest.mark.parametrize(
    ("pages", "page"),
    [
        (_PAGES, f"{_PAGES}/agents/{_THREAD}"),
        # A deployment that names no pages serves them at its own origin.
        (None, f"https://robin.example.com/agents/{_THREAD}"),
    ],
)
async def test_a_thread_has_a_page_once_robin_has_the_thread(
    pages: str | None, page: str
) -> None:
    robin = _Robin()
    robin.pages = pages
    async with _agent(robin, thread=None) as agent:
        assert await agent.thread_url("dcode-thread") is None

        await _turn(agent, "Fix the flaky test", thread="dcode-thread")

        assert await agent.thread_url("dcode-thread") == page


async def test_closing_a_replay_closes_its_response_before_returning() -> None:
    robin = _Robin()
    robin.starting = [robin.elsewhere("web", "Hello", status="running")]
    response = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=httpx.ByteStream(_sse(_REPLY).content),
    )

    def served(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(f"/{_RUNS}/web/stream"):
            return response
        return robin(request)

    async with _agent(served) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        agent.next_turn_shows(prompt.correlation_id)
        turn = await _started(agent)
        assert not response.is_closed
        await turn.aclose()
        assert response.is_closed


async def test_cancelling_a_run_lookup_closes_the_watch_in_the_watcher() -> None:
    robin = _Robin()
    looking_up = asyncio.Event()
    closed_by = None
    watcher = None

    class Watch(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse((("run_status", {"run_id": "web"}),)).content

        async def aclose(self) -> None:
            nonlocal closed_by
            closed_by = asyncio.current_task()

    async def served(request: httpx.Request) -> httpx.Response:
        nonlocal watcher
        if request.url.path.endswith(f"/threads/{_THREAD}/stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, stream=Watch()
            )
        if request.url.path.endswith(f"/{_RUNS}/web"):
            watcher = asyncio.current_task()
            looking_up.set()
            await asyncio.Event().wait()
        return robin(request)

    async with _agent(served) as agent, _prompts(agent):
        await asyncio.wait_for(looking_up.wait(), timeout=5)
    assert closed_by is watcher


async def test_a_run_started_elsewhere_arrives_as_a_prompt_and_is_replayed() -> None:
    robin = _Robin()
    robin.runs = {"old": robin.elsewhere("old", "Long ago", status="success")}
    robin.starting = [robin.elsewhere("web", "Asked on the web", status="running")]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        shown = await _replayed(agent, prompt)

    # What had finished is history; only the new run is a turn.
    assert prompt == ExternalEvent(
        kind="prompt", payload="Asked on the web", source="robin", correlation_id="web"
    )
    assert prompts.empty()
    # The turn replays that run from its first event. Robin already has the
    # message, so sending it again would ask twice.
    assert robin.joined == [("web", "-1")]
    assert robin.started == []
    assert ((), "messages", "On it.") in shown


@pytest.mark.parametrize("names_its_run", [True, False])
async def test_a_run_typed_here_does_not_come_back_as_a_prompt(
    *, names_its_run: bool
) -> None:
    robin = _Robin()
    robin.names_its_run = names_its_run
    async with _agent(robin) as agent:
        await _turn(agent, "Typed here")
        robin.starting = [robin.elsewhere("web", "Then the web", status="running")]
        async with _prompts(agent) as prompts:
            prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    assert prompt.payload == "Then the web"
    assert prompts.empty()


async def test_typing_what_was_asked_elsewhere_still_sends_it_once() -> None:
    """Only one turn is the replay; the same words typed again are a new message."""
    robin = _Robin()
    robin.starting = [robin.elsewhere("web", "Again", status="running")]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        await _replayed(agent, prompt)
        await _turn(agent, "Again")

    assert robin.joined == [("web", "-1")]
    assert [run["input"]["messages"][0]["content"] for run in robin.started] == [
        "Again"
    ]


async def test_words_asked_elsewhere_are_sent_when_typed_here() -> None:
    """The app can drop an announced prompt, and a person can then type its words."""
    robin = _Robin()
    robin.starting = [robin.elsewhere("web", "Continue", status="running")]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        # Esc took the queued prompt back, so its turn never started.
        await _turn(agent, "Continue")
        # A prompt whose turn was set up and then given up is not owed to
        # the next message either.
        agent.next_turn_shows(prompt.correlation_id)
        await _turn(agent, "Something else")
        await _turn(agent, "Continue")

    assert robin.joined == []
    assert [run["input"]["messages"][0]["content"] for run in robin.started] == [
        "Continue",
        "Something else",
        "Continue",
    ]


async def test_opening_a_thread_mid_run_shows_that_run_once_as_a_live_turn() -> None:
    robin = _Robin()
    robin.runs = {"going": robin.elsewhere("going", "Do the thing", status="running")}
    robin.saved = [
        {"type": "human", "content": _envelope("Earlier")},
        {"type": "ai", "content": "Done."},
        {"type": "human", "content": _envelope("Do the thing")},
        {"type": "ai", "content": "Working on it."},
    ]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        state = await agent.aget_state(_config())
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    # History stops where the run in progress began; the prompt replays it.
    assert [message["content"] for message in state.values["messages"]] == [
        "Earlier",
        "Done.",
    ]
    assert prompt.payload == "Do the thing"


@pytest.mark.parametrize(
    ("metadata", "said"),
    [
        (
            {"origin": "github"},
            "(Robin was started by something that happened on GitHub)",
        ),
        ({"origin": "slack"}, "(Robin was started from Slack)"),
        ({"origin": "dashboard"}, "(Robin was started from its web app)"),
        (
            {"origin": "dashboard", "dashboard_client": "web"},
            "(Robin was started from its web app)",
        ),
        (
            {"origin": "dashboard", "dashboard_client": "desktop"},
            "(Robin was started from its desktop app)",
        ),
        (
            {"origin": "dashboard", "dashboard_client": "other"},
            "(Robin was started from outside this terminal)",
        ),
        # What Robin falls back to when it cannot tell says nothing more.
        ({"origin": "automation"}, "(Robin was started from outside this terminal)"),
        ({"origin": ["slack"]}, "(Robin was started from outside this terminal)"),
        (None, "(Robin was started from outside this terminal)"),
    ],
)
async def test_a_run_nobody_typed_is_still_shown(
    metadata: dict[str, Any] | None, said: str
) -> None:
    """Robin starts runs itself, for a CI result or to resume after a question."""
    robin = _Robin()
    resumed = robin.elsewhere("resumed", "", status="running")
    resumed["kwargs"] = {"input": None, "command": {"resume": "yes"}}
    resumed["metadata"] = metadata
    robin.starting = [resumed]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        await _replayed(agent, prompt)

    assert prompt.payload == said
    assert robin.joined == [("resumed", "-1")]
    assert robin.started == []


@pytest.mark.parametrize(
    ("metadata", "asked", "sent_from"),
    [
        ({"origin": "slack"}, "Do the thing", "Sent from Slack"),
        ({"origin": "dashboard"}, "Do the thing", "Sent from Robin's web app"),
        (
            {"origin": "dashboard", "dashboard_client": "web"},
            "Do the thing",
            "Sent from Robin's web app",
        ),
        (
            {"origin": "dashboard", "dashboard_client": "desktop"},
            "Do the thing",
            "Sent from Robin's desktop app",
        ),
        # Non-browser dashboard clients without a dcode mark are not the web app.
        ({"origin": "dashboard", "dashboard_client": "other"}, "Do the thing", None),
        ({"origin": "dashboard", "dashboard_client": "acp"}, "Do the thing", None),
        # Another dcode session reaches Robin the way its web app does.
        (
            {
                "origin": "dashboard",
                "dashboard_client": "other",
                "dcode_client": "another-session",
            },
            "Do the thing",
            "Sent from another terminal",
        ),
        # Nothing to add when Robin does not say, or says something unknown.
        ({"origin": "automation"}, "Do the thing", None),
        ({"origin": "slack\x1b[2J"}, "Do the thing", None),
        (None, "Do the thing", None),
        # A run nobody typed already says what started it, in place of words.
        ({"origin": "slack"}, "", None),
    ],
)
async def test_a_message_sent_from_elsewhere_says_where_from(
    metadata: dict[str, Any] | None, asked: str, sent_from: str | None
) -> None:
    robin = _Robin()
    run = robin.elsewhere("web", asked, status="running")
    run["metadata"] = metadata
    robin.starting = [run]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        said = agent.next_turn_shows(prompt.correlation_id)
        typed_here = agent.next_turn_shows(None)

    assert said == sent_from
    assert typed_here is None


async def test_a_run_nobody_typed_found_going_is_not_shown_twice() -> None:
    """Such a run has no request to cut history at, so history holds its start."""
    robin = _Robin()
    going = robin.elsewhere("going", "", status="running")
    going["kwargs"] = {"input": None}
    robin.runs = {"going": going}
    robin.saved = [
        {"type": "human", "content": _envelope("Earlier"), "id": "h1"},
        {"type": "ai", "content": "Done.", "id": "a1"},
        {"type": "ai", "content": "CI failed, looking.", "id": "a2"},
    ]
    robin.reply = (
        (
            "messages",
            [{"type": "AIMessageChunk", "content": "CI failed, ", "id": "a2"}, {}],
        ),
        (
            "messages",
            [{"type": "AIMessageChunk", "content": "looking.", "id": "a2"}, {}],
        ),
        (
            "messages",
            [{"type": "AIMessageChunk", "content": "Fixed it.", "id": "a3"}, {}],
        ),
        ("end", {"status": "success"}),
    )
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        state = await agent.aget_state(_config())
        # Reading the state again, as the app does for other reasons, does not
        # change what the app is taken to have shown.
        robin.saved = [*robin.saved, {"type": "ai", "content": "Fixed it.", "id": "a3"}]
        await agent.aget_state(_config())
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)
        shown = await _replayed(agent, prompt)

    assert [message["content"] for message in state.values["messages"]] == [
        "Earlier",
        "Done.",
        "CI failed, looking.",
    ]
    assert robin.joined == [("going", "-1")]
    assert [said for _namespace, mode, said in shown if mode == "messages"] == [
        "Fixed it."
    ]


async def test_a_run_started_after_the_thread_was_opened_is_replayed_whole() -> None:
    """Only what was loaded as history is left out, not what was saved since."""
    robin = _Robin()
    robin.saved = [{"type": "ai", "content": "Done.", "id": "a1"}]
    robin.reply = (
        ("messages", [{"type": "AIMessageChunk", "content": "On it.", "id": "a2"}, {}]),
        ("end", {"status": "success"}),
    )
    async with _agent(robin) as agent:
        await agent.aget_state(_config())
        robin.starting = [robin.elsewhere("web", "Asked on the web", status="running")]
        async with _prompts(agent) as prompts:
            prompt = await asyncio.wait_for(prompts.get(), timeout=5)
            robin.saved = [
                *robin.saved,
                {"type": "ai", "content": "On it.", "id": "a2"},
            ]
            await agent.aget_state(_config())
            shown = await _replayed(agent, prompt)

    assert ((), "messages", "On it.") in shown


async def test_an_answer_nobody_expected_does_not_end_the_following(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(robin_agent, "_RETRY_FIRST", 0.01)
    robin = _Robin()
    robin.garbled = 2
    robin.starting = [robin.elsewhere("web", "Asked on the web", status="running")]
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    assert prompt.payload == "Asked on the web"
    assert robin.garbled == 0


async def test_a_run_that_came_and_went_while_the_stream_was_down_is_still_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the first look at a thread takes what has finished for history."""
    watched = asyncio.Event()

    class _SaysWhenWatched(_Robin):
        def _watch(self) -> httpx.Response:
            watched.set()
            return super()._watch()

    monkeypatch.setattr(robin_agent, "_RETRY_FIRST", 0.01)
    robin = _SaysWhenWatched()
    async with _agent(robin) as agent, _prompts(agent) as prompts:
        await asyncio.wait_for(watched.wait(), timeout=5)
        robin.runs["web"] = robin.elsewhere("web", "Asked on the web", status="success")
        prompt = await asyncio.wait_for(prompts.get(), timeout=5)

    assert prompt.payload == "Asked on the web"


async def test_a_stream_that_keeps_closing_is_opened_again_more_and_more_slowly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    enough = asyncio.Event()
    sleep = asyncio.sleep

    async def note(wait: float) -> None:
        waits.append(wait)
        if len(waits) == 7:
            enough.set()
        await sleep(0)

    monkeypatch.setattr(robin_agent.asyncio, "sleep", note)
    async with _agent(_Robin()) as agent, _prompts(agent):
        await asyncio.wait_for(enough.wait(), timeout=5)

    assert waits[:7] == [2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 30.0]


async def test_a_stream_lost_after_working_a_while_is_opened_again_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A long session's dropped connections must not add up to a slow one."""
    waits: list[float] = []
    enough = asyncio.Event()
    sleep = asyncio.sleep
    clock = itertools.count(step=60)

    async def note(wait: float) -> None:
        waits.append(wait)
        if len(waits) == 4:
            enough.set()
        await sleep(0)

    class _DropsTheStream(_Robin):
        def _watch(self) -> httpx.Response:
            msg = "peer closed connection"
            raise httpx.RemoteProtocolError(msg)

    monkeypatch.setattr(robin_agent.asyncio, "sleep", note)
    monkeypatch.setattr(robin_agent, "monotonic", lambda: float(next(clock)))
    async with _agent(_DropsTheStream()) as agent, _prompts(agent):
        await asyncio.wait_for(enough.wait(), timeout=5)

    assert waits[:4] == [1.0, 1.0, 1.0, 1.0]


async def test_a_request_that_hangs_before_failing_is_still_retried_slowly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Time spent waiting on a Robin that never answers is not time it worked."""
    waits: list[float] = []
    enough = asyncio.Event()
    sleep = asyncio.sleep
    clock = itertools.count(step=60)

    async def note(wait: float) -> None:
        waits.append(wait)
        if len(waits) == 4:
            enough.set()
        await sleep(0)

    monkeypatch.setattr(robin_agent.asyncio, "sleep", note)
    monkeypatch.setattr(robin_agent, "monotonic", lambda: float(next(clock)))
    robin = _Robin()
    robin.unreachable = True
    async with _agent(robin) as agent, _prompts(agent):
        await asyncio.wait_for(enough.wait(), timeout=5)

    assert waits[:4] == [2.0, 4.0, 8.0, 16.0]


async def test_a_thread_is_given_another_title_in_robin() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        assert agent.renames_threads
        await agent.rename(_THREAD, "Flaky test, fixed")

    assert robin.renamed == ["Flaky test, fixed"]


async def test_a_title_robin_does_not_take_says_why() -> None:
    robin = _Robin()
    robin.takes_titles = False
    async with _agent(robin) as agent:
        with pytest.raises(
            RobinError, match=r"could not rename the thread \(HTTP 422\)"
        ):
            await agent.rename(_THREAD, "Flaky test, fixed")


async def test_a_thread_robin_does_not_have_yet_cannot_be_renamed() -> None:
    robin = _Robin()
    async with _agent(robin, thread=None) as agent:
        with pytest.raises(RobinError, match="Send a message first"):
            await agent.rename("local-thread", "A name")

    assert robin.renamed == []


async def test_the_models_robin_offers_are_the_ones_its_own_picker_shows() -> None:
    robin = _Robin()
    robin.summary = {"model": "b:fast", "effort": "medium"}
    async with _agent(robin) as agent:
        choice = await agent.model_choice(_THREAD)

    assert choice is not None
    assert [(model.model, model.label) for model in choice.models] == [
        ("a:careful", "Careful"),
        ("b:fast", "Fast"),
    ]
    assert choice.models[1].efforts == ("low", "medium")
    assert (choice.model, choice.effort) == ("b:fast", "medium")


@pytest.mark.parametrize(
    ("said", "held"),
    [(400_000, 400_000), (None, None), (0, None), (True, None), ("400000", None)],
)
async def test_a_model_holds_as_much_context_as_robin_says(
    said: object, held: int | None
) -> None:
    robin = _Robin()
    robin.options["models"][0]["context_window"] = said
    async with _agent(robin) as agent:
        choice = await agent.model_choice(_THREAD)

    assert choice is not None
    assert [model.context_window for model in choice.models] == [held, None]


async def test_what_robin_says_a_model_takes_goes_with_the_model() -> None:
    robin = _Robin()
    robin.options["models"][0]["supports_images"] = True
    robin.options["models"][1]["supports_images"] = "yes"
    async with _agent(robin) as agent:
        choice = await agent.model_choice(_THREAD)

    assert choice is not None
    # By the name a model profile gives it, and only when Robin says.
    assert [model.profile for model in choice.models] == [{"image_inputs": True}, {}]


async def test_a_deployment_that_describes_its_models_is_taken_at_its_word() -> None:
    robin = _Robin()
    robin.options["models"][0] |= {
        "supports_images": False,
        "profile": {
            "max_output_tokens": 64_000,
            "tool_calling": True,
            "image_inputs": True,
            # Neither a count nor a yes or no, so not something to show.
            "name": "Careful\x1b[5m",
            "pdf_inputs": "yes",
        },
    }
    robin.options["models"][1]["profile"] = ["tool_calling"]
    async with _agent(robin) as agent:
        choice = await agent.model_choice(_THREAD)

    assert choice is not None
    assert [model.profile for model in choice.models] == [
        # Whether Robin sends a model images is what its own table says.
        {"max_output_tokens": 64_000, "tool_calling": True, "image_inputs": False},
        {},
    ]


async def test_robins_models_are_asked_for_once_while_the_answer_is_fresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code.client import robin as robin_client

    now = [1_000.0]
    monkeypatch.setattr(robin_client, "monotonic", lambda: now[0])
    robin = _Robin()
    async with _agent(robin) as agent:
        first = await agent.model_choice(_THREAD)
        del robin.options["models"][1]
        again = await agent.model_choice(_THREAD)
        asked_while_fresh = robin.asked_for_options
        now[0] += robin_client._OPTIONS_HELD + 1
        later = await agent.model_choice(_THREAD)

    assert first is not None
    assert again is not None
    assert later is not None
    assert again.models == first.models
    assert asked_while_fresh == 1
    # An answer that has aged is asked for again.
    assert robin.asked_for_options == 2
    assert later.models != first.models


async def test_models_robin_could_not_list_are_asked_for_again() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        robin.unreachable = True
        with pytest.raises(RobinError):
            await agent.model_choice(_THREAD)
        robin.unreachable = False
        choice = await agent.model_choice(_THREAD)

    assert choice is not None


async def test_a_thread_just_described_is_not_asked_about_to_list_the_models() -> None:
    robin = _Robin()
    robin.summary = {"model": "b:fast", "effort": "low"}
    async with _agent(robin) as agent:
        undescribed = await agent.model_choice(_THREAD)
        asked_first = robin.asked_about_thread
        await agent.describe(_THREAD)
        described = await agent.model_choice(_THREAD)

    assert undescribed is not None
    assert described is not None
    # Robin is asked what the thread runs with until it has said so.
    assert asked_first == 1
    assert robin.asked_about_thread == 2
    assert (described.model, described.effort) == ("b:fast", "low")
    assert (undescribed.model, undescribed.effort) == ("b:fast", "low")


async def test_a_model_or_effort_robin_lists_twice_is_offered_once() -> None:
    robin = _Robin()
    robin.options["models"] = [
        {"id": "a:careful", "label": "Careful", "efforts": ["low", "high", "low"]},
        {"id": "a:careful", "label": "Careful again", "efforts": ["high"]},
        # A name that cannot be shown is not one a person can choose.
        {"id": "b:fast\x1b[2J", "label": "Fast", "efforts": ["low"]},
        {"id": "c:plain", "label": "Plain", "efforts": ["low\x07", "medium"]},
    ]
    async with _agent(robin) as agent:
        choice = await agent.model_choice(_THREAD)

    assert choice is not None
    assert [(model.model, model.label, model.efforts) for model in choice.models] == [
        ("a:careful", "Careful", ("low", "high")),
        ("c:plain", "Plain", ("medium",)),
    ]


async def test_description_requests_options_while_waiting_for_the_thread() -> None:
    robin = _Robin()
    robin.summary = {"model": "a:careful"}
    robin.options["models"][0]["context_window"] = 400_000
    requesting_options = asyncio.Event()
    requesting_thread = asyncio.Event()

    async def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/options"):
            requesting_options.set()
            await requesting_thread.wait()
        else:
            requesting_thread.set()
            await requesting_options.wait()
        return robin(request)

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(answer)
    ) as http:
        agent = RobinAgent(RobinClient(http), thread=_THREAD)
        async with asyncio.timeout(5):
            described = await agent.describe(_THREAD)
        assert described is not None
        assert described.context_window == 400_000


async def test_a_thread_is_described_with_how_much_its_model_holds() -> None:
    """Robin's own app sizes its context meter with the same figure."""
    robin = _Robin()
    robin.options["models"][0]["context_window"] = 400_000
    robin.options["models"][1]["context_window"] = True
    asked = 0

    def counted(request: httpx.Request) -> httpx.Response:
        nonlocal asked
        asked += request.url.path.endswith("/options")
        return robin(request)

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(counted)
    ) as http:
        agent = RobinAgent(RobinClient(http), thread=_THREAD)
        robin.summary = {"model": "a:careful"}
        described = await agent.describe(_THREAD)
        assert described is not None
        assert described.context_window == 400_000

        # A thread may name its model without the provider.
        robin.summary = {"model": "careful"}
        described = await agent.describe(_THREAD)
        assert described is not None
        assert described.context_window == 400_000

        # A size that is not a count of tokens is no size, and neither is one
        # Robin does not list.
        for unsized in ("b:fast", "z:unknown", ""):
            robin.summary = {"model": unsized, "title": "Still described"}
            described = await agent.describe(_THREAD)
            assert described is not None
            assert described.context_window is None

    # A thread is described after every turn, and the list is asked for once.
    assert asked == 1


async def test_a_thread_is_described_when_robin_cannot_list_its_models() -> None:
    robin = _Robin()

    def no_options(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/options"):
            return httpx.Response(503)
        return robin(request)

    async with httpx.AsyncClient(
        base_url=_API, transport=httpx.MockTransport(no_options)
    ) as http:
        agent = RobinAgent(RobinClient(http), thread=_THREAD)
        described = await agent.describe(_THREAD)

    assert described is not None
    assert (described.model, described.context_window) == ("openai:gpt-5", None)


@pytest.mark.parametrize(
    ("saved", "used"),
    [
        pytest.param(
            [
                {"type": "human", "content": _envelope("Hello")},
                {
                    "type": "ai",
                    "content": "Hi",
                    "usage_metadata": {"input_tokens": 900, "output_tokens": 100},
                },
                {"type": "human", "content": _envelope("More")},
                {
                    "type": "ai",
                    "content": "Sure",
                    "usage_metadata": {"input_tokens": 4_000, "output_tokens": 200},
                },
                # Still being written, so it has reported nothing yet.
                {"type": "ai", "content": "And", "usage_metadata": None},
            ],
            4_200,
            id="the newest answer that reported any",
        ),
        pytest.param(
            [{"type": "ai", "content": "Hi", "usage_metadata": {"total_tokens": 750}}],
            750,
            id="a total when that is all there is",
        ),
        pytest.param(
            [
                {"type": "ai", "content": "Hi"},
                {"type": "ai", "content": "A", "usage_metadata": {"input_tokens": -4}},
                {
                    "type": "ai",
                    "content": "B",
                    "usage_metadata": {"input_tokens": True},
                },
            ],
            0,
            id="nothing that counts",
        ),
    ],
)
async def test_a_saved_thread_says_how_full_its_context_is(
    saved: list[dict[str, Any]], used: int
) -> None:
    """The app reads the count from a thread's state, as with its own server."""
    robin = _Robin()
    robin.saved = saved
    async with _agent(robin) as agent:
        state = await agent.aget_state(_config())

    assert state.values["_context_tokens"] == used


@pytest.mark.parametrize(
    ("summary", "expected_auto"),
    [
        # Robin lists a thread left on the deployment's default this way.
        ({"model": "Default", "effort": None}, True),
        ({"model": "Default", "effort": None, "modelSelection": "auto"}, True),
        # Once Auto routes a turn, Robin records the routed model alongside
        # `modelSelection: "auto"`; the thread is still on Auto, not pinned.
        ({"model": "b:fast", "effort": "medium", "modelSelection": "auto"}, True),
        # Explicitly pinned retired/unoffered models are not on Auto.
        ({"model": "z:retired", "effort": "high"}, False),
        (
            {"model": "z:retired", "effort": "high", "modelSelection": "explicit"},
            False,
        ),
    ],
)
async def test_a_thread_robin_picks_the_model_for_names_none(
    summary: dict[str, Any], *, expected_auto: bool
) -> None:
    robin = _Robin()
    robin.summary = summary
    async with _agent(robin) as agent:
        choice = await agent.model_choice(_THREAD)

    assert choice is not None
    assert choice.supports_auto is True
    assert choice.auto is expected_auto
    assert (choice.model, choice.effort) == ("", "")
    assert choice.running() is None


@pytest.mark.parametrize(
    ("summary", "expected_window", "expected_resolution"),
    [
        (
            {"model": "Default", "effort": None, "modelSelection": "auto"},
            None,
            ("", ""),
        ),
        (
            {"model": "b:fast", "effort": "medium", "modelSelection": "auto"},
            128_000,
            ("b:fast", "medium"),
        ),
    ],
)
async def test_a_thread_on_auto_is_described_as_auto(
    summary: dict[str, Any],
    expected_window: int | None,
    expected_resolution: tuple[str, str],
) -> None:
    robin = _Robin()
    robin.options["models"][1]["context_window"] = 128_000
    robin.summary = summary
    async with _agent(robin) as agent:
        described = await agent.describe(_THREAD)

    assert described is not None
    assert (described.model, described.effort) == ("Auto", "")
    assert (described.resolved_model, described.resolved_effort) == expected_resolution
    assert described.context_window == expected_window


async def test_switching_to_auto_goes_to_robin_with_the_next_message_only() -> None:
    robin = _Robin()
    robin.summary = {
        "model": "b:fast",
        "effort": "medium",
        "modelSelection": "explicit",
    }
    async with _agent(robin) as agent:
        agent.choose_model("", "")
        described = await agent.describe(_THREAD)
        choice = await agent.model_choice(_THREAD)
        robin.summary = {
            "model": "b:fast",
            "effort": "medium",
            "modelSelection": "auto",
        }
        await _turn(agent, "First")
        await _turn(agent, "Second")
        after = await agent.describe(_THREAD)

    assert described is not None
    assert (described.model, described.effort) == ("Auto", "")
    assert not described.resolved_model
    assert choice is not None
    assert choice.auto is True
    assert (choice.model, choice.effort) == ("", "")
    assert choice.running() is None
    assert [run.get("config") for run in robin.started] == [
        {
            "configurable": {
                "model_selection": "auto",
                "model_selection_changed": True,
            }
        },
        None,
    ]
    assert after is not None
    assert (after.model, after.effort) == ("Auto", "")


@pytest.mark.parametrize("enabled", [False, None])
async def test_a_deployment_that_picks_the_model_itself_offers_none(
    *, enabled: bool | None
) -> None:
    robin = _Robin()
    robin.options["model_selection_enabled"] = enabled
    async with _agent(robin) as agent:
        assert await agent.model_choice(_THREAD) is None


async def test_a_model_chosen_here_goes_to_robin_with_the_next_message_only() -> None:
    robin = _Robin()
    async with _agent(robin) as agent:
        agent.choose_model("b:fast", "medium")
        # What was chosen is what the thread is shown to run with, before
        # Robin has heard of it.
        described = await agent.describe(_THREAD)
        choice = await agent.model_choice(_THREAD)
        await _turn(agent, "First")
        await _turn(agent, "Second")
        after = await agent.describe(_THREAD)

    assert described is not None
    assert (described.model, described.effort) == ("b:fast", "medium")
    assert choice is not None
    assert (choice.model, choice.effort) == ("b:fast", "medium")
    assert [run.get("config") for run in robin.started] == [
        {
            "configurable": {
                "agent_model_id": "b:fast",
                "agent_effort": "medium",
                "model_selection": "explicit",
                "model_selection_changed": True,
            }
        },
        # Robin keeps the choice for the thread, so a later change made in its
        # own app is not undone from here.
        None,
    ]
    assert after is not None
    assert (after.model, after.effort) == ("openai:gpt-5", "medium")


async def test_a_new_thread_shows_the_model_chosen_for_it() -> None:
    robin = _Robin()
    async with _agent(robin, thread=None) as agent:
        assert await agent.describe("local-thread") == HostedThread(
            model="Auto", started=False
        )
        initial = await agent.model_choice("local-thread")
        agent.choose_model("b:fast", "low")
        described = await agent.describe("local-thread")

    assert initial is not None
    assert initial.supports_auto is True
    assert initial.auto is True
    # Shown as what the thread will run with, and not as a thread Robin has.
    assert described == HostedThread(model="b:fast", effort="low", started=False)


@pytest.mark.parametrize(
    ("opened", "url", "called"),
    [
        (
            {"number": 7, "url": "https://github.com/org/repo/pull/7", "state": "open"},
            "https://github.com/org/repo/pull/7",
            "#7",
        ),
        # Only an HTTPS address is handed to a browser.
        ({"number": 7, "url": "file:///etc/passwd"}, "", "#7"),
        ({"number": True, "url": "javascript:alert(1)"}, "", ""),
        # A link with a control character in it is dropped, not tidied into
        # one that looks safe.
        (
            {"number": 7, "url": "https://github.com/org/repo/pull/7\nhttps://x.test/"},
            "",
            "#7",
        ),
        ({"number": 7, "url": "https://github.com/org/repo/pull/7\x1b[2J"}, "", "#7"),
        # Nor one that names a host only to be read as another, or that a
        # browser would open as something other than what is shown.
        ({"number": 7, "url": "https://github.com@x.test/org/repo/pull/7"}, "", "#7"),
        ({"number": 7, "url": "https://:github.com@x.test/org/repo/pull/7"}, "", "#7"),
        ({"number": 7, "url": "https://@x.test/org/repo/pull/7"}, "", "#7"),
        ({"number": 7, "url": "https://github.com/org/repo/pull/7 8"}, "", "#7"),
        # Nor is something that cannot be read as an address at all.
        ({"number": 7, "url": "https://[half/pull/7"}, "", "#7"),
        ("https://github.com/org/repo/pull/7", "", ""),
        (None, "", ""),
    ],
)
async def test_a_thread_names_the_pull_request_robin_opened(
    opened: object, url: str, called: str
) -> None:
    robin = _Robin()
    assert robin.summary is not None
    robin.summary["pr"] = opened
    async with _agent(robin) as agent:
        described = await agent.describe(_THREAD)

    assert described is not None
    assert (described.pull_request_url, described.pull_request) == (url, called)
    assert [pr.url for pr in described.available_pull_requests] == (
        [url] if url else []
    )


async def test_a_coordinator_lists_distinct_prs_from_readable_workers() -> None:
    robin = _Robin()
    assert robin.summary is not None
    first = {
        "number": 7,
        "url": "https://github.com/org/repo/pull/7",
        "createdAt": "2026-12-26T00:00:00Z",
    }
    worker = {
        "number": 8,
        "url": "https://github.com/org/other/pull/8",
        "createdAt": "2026-12-27T00:00:00Z",
        "repoFullName": "org/other",
        "title": "Worker fix",
        "state": "draft",
    }
    robin.summary.update(
        pr=first,
        pullRequests=[first],
        taskWorkers=[{"pullRequests": [first, worker, {"url": "file:///etc/passwd"}]}],
    )
    async with _agent(robin) as agent:
        described = await agent.describe(_THREAD)

    assert described is not None
    listed = described.available_pull_requests
    assert [pr.url for pr in listed] == [worker["url"], first["url"]]
    assert (listed[0].label, listed[0].title, listed[0].state) == (
        "org/other#8",
        "Worker fix",
        "draft",
    )
