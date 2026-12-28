"""Tests for listing a hosting service's threads in the thread selector."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import pytest

from deepagents_code.client.hosted_agent import HostedError, HostedThreadEntry
from deepagents_code.tui.hosted_thread_source import HostedThreads

if TYPE_CHECKING:
    from deepagents_code.client.hosted_agent import HostedAgent


def _at(hour: int) -> datetime:
    return datetime(2026, 3, 1, hour, tzinfo=UTC)


class _Service:
    """A hosting service that lists two threads, or fails to."""

    label = "Elsewhere"

    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.asked: list[str] = []
        """The open thread, each time the service was asked for its list."""

    async def recent_threads(self, thread_id: str) -> list[HostedThreadEntry]:
        self.asked.append(thread_id)
        if self.error is not None:
            raise self.error
        return [
            HostedThreadEntry(
                thread="s1",
                title="Fix the flaky test",
                repository="acme/widgets",
                branch="fix/flaky",
                created=_at(9),
                updated=_at(10),
                working=True,
            ),
            HostedThreadEntry(
                thread="s2", title="Add a changelog", created=_at(8), updated=_at(11)
            ),
        ]

    def service_thread(self, thread_id: str | None) -> str | None:
        return {"local-1": "s1"}.get(thread_id or "")

    async def thread_url(self, thread_id: str) -> str | None:
        return f"https://elsewhere.test/{thread_id}"


def _source(service: _Service) -> HostedThreads:
    return HostedThreads(cast("HostedAgent", service), "local-1")


class TestHostedThreads:
    """The selector's rows come from the service, described the app's way."""

    async def test_a_services_thread_is_described_the_way_the_selector_shows_one(
        self,
    ) -> None:
        rows = await _source(_Service()).fetch(20, sort_by="created", cwd="/here")

        assert cast("list[dict[str, Any]]", rows) == [
            {
                "thread_id": "s1",
                "agent_name": None,
                "thread_name": "Fix the flaky test (working)",
                "created_at": _at(9).isoformat(),
                "updated_at": _at(10).isoformat(),
                "git_branch": "fix/flaky",
                "cwd": "acme/widgets",
            },
            {
                "thread_id": "s2",
                "agent_name": None,
                "thread_name": "Add a changelog",
                "created_at": _at(8).isoformat(),
                "updated_at": _at(11).isoformat(),
                "git_branch": None,
                "cwd": None,
            },
        ]

    async def test_resorting_and_loading_more_do_not_ask_the_service_again(
        self,
    ) -> None:
        service = _Service()
        source = _source(service)

        newest = await source.fetch(1, sort_by="updated", cwd=None)
        both = await source.fetch(20, sort_by="created", cwd=None)

        assert [row["thread_id"] for row in newest] == ["s2"]
        assert [row["thread_id"] for row in both] == ["s1", "s2"]
        assert service.asked == ["local-1"]

    async def test_threads_listed_last_time_are_what_the_selector_opens_with(
        self,
    ) -> None:
        service = _Service()
        first = _source(service)
        assert first.known_rows(20) is None
        await first.fetch(20, sort_by="created", cwd=None)

        again = HostedThreads(
            cast("HostedAgent", service), "local-1", known=first.listed
        )
        rows = again.known_rows(1)

        # Latest first, the order the selector expects of rows it is handed,
        # and described without asking the service.
        assert rows is not None
        assert [row["thread_id"] for row in rows] == ["s2"]
        assert service.asked == ["local-1"]

    @pytest.mark.parametrize(
        ("error", "said"),
        [
            (
                HostedError("could not list your threads (HTTP 500)."),
                "Elsewhere could not list your threads (HTTP 500)",
            ),
            (
                KeyError("id"),
                (
                    "Elsewhere did not list them in a way that could be read. "
                    "See the debug console (ctrl+\\)"
                ),
            ),
        ],
    )
    async def test_a_list_the_service_cannot_give_names_the_service(
        self, error: Exception, said: str
    ) -> None:
        service = _Service(error=error)
        source = _source(service)

        with pytest.raises(HostedError) as raised:
            await source.fetch(20, sort_by="updated", cwd=None)
        assert str(raised.value) == said

        # A failed answer is not kept: the next try asks again.
        service.error = None
        assert len(await source.fetch(20, sort_by="updated", cwd=None)) == 2

    async def test_asking_for_the_list_again_asks_the_service_again(self) -> None:
        service = _Service()
        source = _source(service)
        await source.fetch(20, sort_by="updated", cwd=None)

        source.forget_listing()
        await source.fetch(20, sort_by="updated", cwd=None)
        await source.fetch(20, sort_by="created", cwd=None)

        # Once per time it was asked for: the change of order that followed
        # is answered from the new list.
        assert service.asked == ["local-1", "local-1"]
        assert source.listed is not None

    async def test_a_refresh_the_service_does_not_answer_keeps_the_last_list(
        self,
    ) -> None:
        service = _Service()
        source = _source(service)
        await source.fetch(20, sort_by="updated", cwd=None)

        source.forget_listing()
        service.error = HostedError("is not answering.")
        with pytest.raises(HostedError):
            await source.fetch(20, sort_by="updated", cwd=None)

        # The list it gave before still answers a change of order.
        rows = await source.fetch(20, sort_by="created", cwd=None)
        assert [row["thread_id"] for row in rows] == ["s1", "s2"]
        assert len(service.asked) == 2

    async def test_a_refresh_cut_short_is_asked_for_again(self) -> None:
        """A refresh superseded while the service answers is not lost."""
        service = _Service()
        source = _source(service)
        await source.fetch(20, sort_by="updated", cwd=None)
        answer = asyncio.Event()
        listed = service.recent_threads

        async def slow(thread_id: str) -> list[HostedThreadEntry]:
            entries = await listed(thread_id)
            await answer.wait()
            return entries

        service.recent_threads = slow  # ty: ignore[invalid-assignment]
        source.forget_listing()
        refresh = asyncio.create_task(source.fetch(20, sort_by="updated", cwd=None))
        await asyncio.sleep(0)
        refresh.cancel()
        with pytest.raises(asyncio.CancelledError):
            await refresh

        # The fetch that took its place, as after a change of sort order.
        answer.set()
        await source.fetch(20, sort_by="created", cwd=None)
        await source.fetch(20, sort_by="updated", cwd=None)

        assert len(service.asked) == 3

    async def test_only_the_open_thread_has_a_page_to_link_to(self) -> None:
        source = _source(_Service())

        assert await source.thread_url("s1") == "https://elsewhere.test/local-1"
        assert await source.thread_url("s2") is None

    async def test_a_services_thread_is_not_deleted_from_here(self) -> None:
        source = _source(_Service())

        assert (source.deletes, source.scopes_to_cwd) == (False, False)
        assert await source.agent_names() == []
        with pytest.raises(HostedError, match="cannot be deleted from here"):
            await source.delete("s2")
