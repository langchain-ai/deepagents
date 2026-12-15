from unittest.mock import AsyncMock, Mock

import pytest
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from deepagents_code import headless_time
from deepagents_code._cli_context import CLIContextSchema
from deepagents_code.headless_time import HeadlessTimeMiddleware


@pytest.mark.parametrize(("started", "expected"), [(8, 7), (1, 0)])
async def test_headless_timeout_notice(
    monkeypatch: pytest.MonkeyPatch, started: int, expected: int
) -> None:
    monkeypatch.setattr(headless_time.time, "monotonic_ns", lambda: 11_000_000_000)
    original = HumanMessage("Implement the fix")
    request = ModelRequest(
        model=Mock(),
        messages=[original],
        runtime=Runtime(
            context=CLIContextSchema(
                headless_timeout_seconds=10,
                headless_started_ns=started * 1_000_000_000,
            )
        ),
    )

    handler = AsyncMock(return_value=ModelResponse(result=[AIMessage("done")]))
    await HeadlessTimeMiddleware().awrap_model_call(request, handler)

    assert handler.await_args is not None
    forwarded = handler.await_args.args[0]
    assert forwarded.messages[0] == original
    assert f"about {expected}s remaining" in forwarded.messages[-1].text
    assert request.messages == [original]


def test_no_headless_timeout_passes_request_through() -> None:
    request = ModelRequest(
        model=Mock(), messages=[], runtime=Runtime(context=CLIContextSchema())
    )
    response = ModelResponse(result=[AIMessage("done")])
    handler = Mock(return_value=response)

    assert HeadlessTimeMiddleware().wrap_model_call(request, handler) is response
    handler.assert_called_once_with(request)
