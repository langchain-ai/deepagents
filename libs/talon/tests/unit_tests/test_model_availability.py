from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import anthropic
import httpx
import openai
import pytest

from deepagents_talon.host import TalonHost, _is_model_unavailable
from deepagents_talon.interfaces import AgentRequest, AgentResult, ChannelMessage
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent, _config

if TYPE_CHECKING:
    from pathlib import Path


class UnavailableAgent(BlockingAgent):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    async def invoke(self, request: AgentRequest) -> AgentResult:
        self.requests.append(request)
        raise self.error


def _error(error_type, body: object) -> Exception:
    response = httpx.Response(404, request=httpx.Request("POST", "https://provider.example"))
    return error_type("sensitive provider detail", response=response, body=body)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_error(anthropic.NotFoundError, {"error": {"type": "not_found_error"}}), True),
        (
            _error(anthropic.BadRequestError, {"details": {"error_code": "model_not_available"}}),
            True,
        ),
        (_error(openai.NotFoundError, {"code": "other_resource_missing"}), False),
        (_error(anthropic.BadRequestError, {"details": []}), False),
    ],
)
def test_model_availability(error: Exception, *, expected: bool) -> None:
    assert _is_model_unavailable(error) is expected


def test_model_availability_from_context() -> None:
    wrapper = RuntimeError("wrapped failure")
    wrapper.__context__ = _error(openai.NotFoundError, {"code": "model_not_found"})
    assert _is_model_unavailable(wrapper)


async def test_turn_reports_model_availability(tmp_path: Path) -> None:
    error = RuntimeError("wrapped failure")
    error.__cause__ = _error(openai.NotFoundError, {"code": "model_not_found"})
    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=UnavailableAgent(error), channels=[channel])
    await host.start()
    host._model_selections["__default__"] = "provider:selected-model"
    try:
        await host.receive_message(channel, ChannelMessage("chat", "hello"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)
        [(_, text)] = channel.sent
        assert "provider:selected-model" in text
        assert "/model default" in text
        assert "choose another model" in text
        assert "sensitive provider detail" not in text
    finally:
        await host.stop()


@pytest.mark.parametrize(
    ("code", "nested", "tools_ran"),
    [
        ("cyber_policy", True, True),
        ("content_filter", False, False),
        ("content_policy_violation", False, True),
        ("private_unknown_code", True, False),
    ],
)
async def test_turn_reports_recognized_policy_rejections(
    tmp_path: Path, code: str, *, nested: bool, tools_ran: bool
) -> None:
    body = {"error": {"code": code}} if nested else {"code": code}
    response = httpx.Response(400, request=httpx.Request("POST", "https://provider.example"))
    rejection = openai.BadRequestError("sensitive provider detail", response=response, body=body)
    error = RuntimeError("wrapped failure")
    error.__cause__ = ValueError("another failure") if nested else rejection
    if nested:
        error.__context__ = rejection

    class RejectedAgent(UnavailableAgent):
        async def has_tool_activity(self, _conversation_id: str) -> bool:
            return tools_ran

    channel = RecordingChannel()
    host = TalonHost(config=_config(tmp_path), agent=RejectedAgent(error), channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "private request"))
        await asyncio.wait_for(host._tasks["test:chat"], 2)
        [(_, text)] = channel.sent
        if code == "private_unknown_code":
            assert text == "Something went wrong while working on that. Check Talon logs."
        else:
            assert "content policy" in text
            assert code in text
            assert "Rephrase your request to fit the provider's policy" in text
        assert ("Actions may have partially completed" in text) is tools_ran
        assert ("Check the results before retrying" in text) is tools_ran
        assert "sensitive provider detail" not in text
        assert "private request" not in text
    finally:
        await host.stop()
