from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest
from deepagents.backends import FilesystemBackend
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables.config import ensure_config
from langchain_core.tools import StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.constants import TAG_NOSTREAM
from pydantic import Field

from deepagents_talon.background import _IN_SUBAGENT
from deepagents_talon.channels.base import ChannelExposure
from deepagents_talon.clock import current_time
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import AgentRequest, ChannelMessage
from deepagents_talon.mcp_middleware import MCP_TOOL_METADATA_KEY
from deepagents_talon.model_selection import (
    ACTIVE_MODEL,
    SelectedModelSummarization,
    _summarization_middleware,
    discover_models,
)
from deepagents_talon.planner import (
    ACTIVE_PLANNING,
    PlannerHomeMiddleware,
    PlanningContext,
)
from deepagents_talon.runtime import DeepAgentRuntime, _resolve_model_from_env
from deepagents_talon.subagents import prepare_subagents
from tests.conftest import RecordingChannel
from tests.test_host import BlockingAgent, _config, _wait_for_request
from tests.unit_tests.test_skill_mcp import ToolRecorder, call

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import RunnableConfig


class ReplyModel(FakeMessagesListChatModel):
    def bind_tools(self, _tools, **_kwargs: object):
        return self


class SelectableAgent(BlockingAgent):
    default_model = "test:primary"

    def __init__(self) -> None:
        super().__init__()
        self.catalog = {"test": ["primary", "alt"], "other": ["one", "two"]}
        self.prepared: list[str] = []

    async def model_catalog(self) -> dict[str, list[str]]:
        return self.catalog

    async def select_model(self, spec: str) -> bool:
        provider, _, name = spec.partition(":")
        if name not in self.catalog.get(provider, ()):
            return False
        self.prepared.append(spec)
        return True


def _operator_channel() -> RecordingChannel:
    channel = RecordingChannel()
    channel.config = SimpleNamespace(exposure=ChannelExposure(operator_ids=frozenset({"op"})))
    return channel


def _from(sender: str, text: str, chat: str = "chat") -> ChannelMessage:
    return ChannelMessage(conversation_id=chat, text=text, sender_id=sender)


async def _turn_model(host: TalonHost, agent: BlockingAgent, channel, chat: str) -> str | None:
    await host.receive_message(channel, _from("op", f"hello {chat}", chat))
    await _wait_for_request(agent, f"hello {chat}")
    return next(r.model for r in agent.requests if r.text == f"hello {chat}")


async def test_switch_applies_to_new_conversations(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("op", "/model other:two"))

        assert channel.sent[-1] == ("chat", "All chats now use other:two.")
        assert await _turn_model(host, agent, channel, "chat") == "other:two"
        assert await _turn_model(host, agent, channel, "elsewhere") == "other:two"
        await host.receive_message(channel, _from("op", "/model other:one", "elsewhere"))
        assert await _turn_model(host, agent, channel, "third-thread") == "other:one"
    finally:
        await host.stop()


_SLACK_FOOTER = "\n*Sent using* <@U0ABFK68KT6|Claude>"
"""Attribution a Slack app appends below a message it posts for a user."""


async def test_trailing_lines_are_not_part_of_the_argument(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("op", "/model" + _SLACK_FOOTER))
        assert channel.sent[-1][1].startswith("All chats use ")

        await host.receive_message(channel, _from("op", "/model other:two" + _SLACK_FOOTER))
        assert channel.sent[-1] == ("chat", "All chats now use other:two.")
    finally:
        await host.stop()


async def test_non_operator_cannot_switch(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("stranger", "/model other:two"))

        assert channel.sent[-1] == ("chat", "Only an operator can change the model.")
        assert agent.prepared == []
        assert await _turn_model(host, agent, channel, "chat") is None
    finally:
        await host.stop()


@pytest.mark.parametrize("spec", ["other:three", "openai:gpt-4o", "other:two extra"])
async def test_unknown_model_is_rejected_without_echoing_it(tmp_path: Path, spec: str) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("op", f"/model {spec}"))

        assert channel.sent[-1] == ("chat", "Not an available model. Send /model to list them.")
        assert await _turn_model(host, agent, channel, "chat") is None
    finally:
        await host.stop()


async def test_selection_survives_new_and_restart(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("op", "/model other:one"))
        await host.receive_message(channel, _from("op", "/new"))
        assert await _turn_model(host, agent, channel, "chat") == "other:one"
    finally:
        await host.stop()

    restarted, agent = (
        TalonHost(config=_config(tmp_path), agent=SelectableAgent(), channels=[channel]),
        None,
    )
    agent = restarted.agent
    await restarted.start()
    try:
        assert await _turn_model(restarted, agent, channel, "new-thread") == "other:one"
    finally:
        await restarted.stop()


async def test_default_clears_the_selection(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    config = _config(tmp_path)
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("op", "/model other:one"))
        await host.receive_message(channel, _from("op", "/model default"))

        assert channel.sent[-1] == ("chat", "All chats now use test:primary.")
        assert json.loads(config.model_state_path.read_text()) == {}
        assert await _turn_model(host, agent, channel, "new-thread") is None
    finally:
        await host.stop()


async def test_listing_shows_current_model_and_providers_to_anyone(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("stranger", "/model"))
        overview = channel.sent[-1][1]
        await host.receive_message(channel, _from("stranger", "/model other"))
        listing = channel.sent[-1][1]
    finally:
        await host.stop()

    assert overview.startswith("All chats use test:primary (default).")
    assert "other — 2 models" in overview
    assert "test — 2 models" in overview
    assert listing.splitlines()[:2] == ["other:one", "other:two"]
    assert "test:alt" not in listing
    assert agent.requests == []


@pytest.fixture
def discovered(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    catalog = {"test": ["alt"], "nokey": ["x"]}
    credentials = {"test": "TEST_API_KEY", "nokey": "NOKEY_API_KEY"}
    monkeypatch.setattr("deepagents_talon.model_selection.get_available_models", lambda: catalog)
    monkeypatch.setattr("deepagents_talon.model_selection.get_credential_env_var", credentials.get)
    monkeypatch.setenv("TEST_API_KEY", "key")
    monkeypatch.delenv("NOKEY_API_KEY", raising=False)
    return catalog


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    models = {
        "test:primary": ReplyModel(responses=[AIMessage(content="from primary")]),
        "test:alt": ReplyModel(responses=[AIMessage(content="from alt")]),
    }
    calls: list[str] = []

    def resolve(model: str, *_args: object, **_kwargs: object) -> ReplyModel:
        calls.append(model)
        return models[model]

    monkeypatch.setattr("deepagents_talon.runtime._resolve_model_from_env", resolve)
    return calls


def _runtime(tmp_path: Path, **kwargs: Any) -> DeepAgentRuntime:
    kwargs.setdefault("memory", ())
    return DeepAgentRuntime(
        model="test:primary",
        assistant_dir=tmp_path,
        include_web_tools=False,
        skills=(),
        **kwargs,
    )


@pytest.mark.usefixtures("discovered")
async def test_runtime_answers_with_the_selected_model_built_once(
    tmp_path: Path, built: list[str]
) -> None:
    runtime = _runtime(tmp_path)
    await runtime.start()
    try:
        assert "test:alt" not in built
        first = await runtime.invoke(AgentRequest("a", "hi", model="test:alt"))
        second = await runtime.invoke(AgentRequest("c", "hi", model="test:alt"))
        default = await runtime.invoke(AgentRequest("b", "hi"))
    finally:
        await runtime.stop()

    assert (first.text, second.text, default.text) == ("from alt", "from alt", "from primary")
    assert built.count("test:alt") == 1


@pytest.mark.usefixtures("discovered")
async def test_runtime_ignores_a_selection_that_is_no_longer_available(
    tmp_path: Path, built: list[str]
) -> None:
    runtime = _runtime(tmp_path)
    await runtime.start()
    try:
        result = await runtime.invoke(AgentRequest("a", "hi", model="nokey:x"))
    finally:
        await runtime.stop()

    assert result.text == "from primary"
    assert "nokey:x" not in built


@pytest.mark.usefixtures("discovered")
@pytest.mark.parametrize("spec", ["nokey:x", "test:alt2", "test", "openai:gpt-4o", ":alt"])
async def test_only_discovered_credentialed_models_are_selectable(
    tmp_path: Path, built: list[str], spec: str
) -> None:
    runtime = _runtime(tmp_path)

    assert await runtime.select_model(spec) is False
    assert await runtime.select_model("test:alt") is True
    assert spec not in built


@pytest.mark.usefixtures("discovered")
async def test_catalog_lists_credentialed_providers_and_the_default(tmp_path: Path) -> None:
    runtime = _runtime(tmp_path)

    assert await runtime.model_catalog() == {"test": ["alt", "primary"]}


def test_gateway_catalog_lists_models_beyond_installed_profiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "openai/gpt-6-luna", "object": "model"},
                    {"id": "openai/gpt-6-astra", "object": "model"},
                    {"id": "anthropic/claude-test", "object": "model"},
                    {"id": "openai/gpt-6-astra", "object": "model"},
                    {"id": "invalid id with spaces", "object": "model"},
                    {"id": "openai/non-chat", "supported_endpoints": ["/v1/systemone"]},
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("deepagents_talon.model_selection.httpx.Client", lambda **_kwargs: client)
    monkeypatch.setattr(
        "deepagents_talon.model_selection.get_available_models",
        lambda: {"openai": ["gpt-6-luna"]},
    )
    catalog = discover_models(
        {
            "OPENAI_API_KEY": "test-key",
            "OPENAI_BASE_URL": "https://gateway.smith.langchain.com/v1",
        }
    )
    assert catalog == {
        "openai": ["gpt-6-luna", "openai/gpt-6-luna", "openai/gpt-6-astra", "anthropic/claude-test"]
    }
    assert len(requests) == 1
    assert str(requests[0].url) == "https://gateway.smith.langchain.com/v1/models"
    assert requests[0].headers["Authorization"] == "Bearer test-key"


def test_gateway_flag_uses_langsmith_key_and_unified_model_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url == "https://gateway.smith.langchain.com/v1/models"
        assert request.headers["Authorization"] == "Bearer gateway-key"
        return httpx.Response(200, json={"object": "list", "data": [{"id": "openai/gpt-6-terra"}]})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr("deepagents_talon.model_selection.httpx.Client", lambda **_kwargs: client)
    monkeypatch.setattr("deepagents_talon.model_selection.get_available_models", dict)
    assert discover_models(
        {"LANGSMITH_GATEWAY": "true", "LANGSMITH_GATEWAY_API_KEY": "gateway-key"}
    ) == {"openai": ["openai/gpt-6-terra"]}


def test_gateway_model_build_uses_unified_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[tuple[str, dict[str, object]]] = []
    model = ReplyModel(responses=[AIMessage(content="ok")])

    def build(spec: str, **kwargs: object) -> ReplyModel:
        built.append((spec, kwargs))
        return model

    monkeypatch.setattr("deepagents_talon.runtime.init_chat_model", build)
    env = {"LANGSMITH_GATEWAY": "true", "LANGSMITH_GATEWAY_API_KEY": "gateway-key"}
    assert _resolve_model_from_env("openai:openai/gpt-6-terra", env) is model
    assert len(built) == 1
    assert built[0][0] == "openai:openai/gpt-6-terra"
    assert built[0][1]["base_url"] == "https://gateway.smith.langchain.com/v1"
    assert built[0][1]["api_key"] == "gateway-key"
    assert built[0][1]["use_responses_api"] is False


@pytest.mark.parametrize(
    "base_url",
    [
        "https://gateway.smith.langchain.com.evil.test/v1",
        "http://gateway.smith.langchain.com/v1",
        "https://gateway.smith.langchain.com:444/v1",
        "https://gateway.smith.langchain.com/v1/other",
        "https://gateway.smith.langchain.com/v1?redirect=evil",
        "https://attacker@gateway.smith.langchain.com/v1",
    ],
)
def test_gateway_catalog_refuses_untrusted_urls(
    monkeypatch: pytest.MonkeyPatch, base_url: str
) -> None:
    def unexpected_client(**_kwargs: object) -> None:
        pytest.fail("unexpected gateway request")

    monkeypatch.setattr("deepagents_talon.model_selection.httpx.Client", unexpected_client)
    monkeypatch.setattr("deepagents_talon.model_selection.get_available_models", dict)
    assert discover_models({"OPENAI_BASE_URL": base_url, "OPENAI_API_KEY": "test-key"}) == {}


def test_gateway_catalog_requires_matching_model_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_client(**_kwargs: object) -> None:
        pytest.fail("unexpected gateway request")

    monkeypatch.setattr("deepagents_talon.model_selection.httpx.Client", unexpected_client)
    monkeypatch.setattr("deepagents_talon.model_selection.get_available_models", dict)
    assert discover_models({"OPENAI_BASE_URL": "https://gateway.smith.langchain.com/v1"}) == {}
    assert (
        discover_models(
            {
                "OPENAI_BASE_URL": "https://gateway.smith.langchain.com/v1",
                "LANGSMITH_GATEWAY_API_KEY": "test-key",
            }
        )
        == {}
    )


class GatedTranscriber:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def transcribe(self, _message: ChannelMessage) -> str:
        self.started.set()
        await self.release.wait()
        return "hello voice"


async def test_switch_during_a_started_turn_waits_for_the_next_turn(tmp_path: Path) -> None:
    agent, channel, transcriber = SelectableAgent(), _operator_channel(), GatedTranscriber()
    host = TalonHost(
        config=_config(tmp_path), agent=agent, channels=[channel], voice_transcriber=transcriber
    )
    await host.start()
    try:
        voice = ChannelMessage(
            conversation_id="chat",
            text="",
            sender_id="op",
            metadata={"media_type": "voice", "voice_path": "voice.ogg"},
        )
        await host.receive_message(channel, voice)
        await asyncio.wait_for(transcriber.started.wait(), timeout=1)
        await host.receive_message(channel, _from("op", "/model other:two"))
        transcriber.release.set()
        await _wait_for_request(agent, "hello voice")
    finally:
        await host.stop()

    assert channel.sent[0] == ("chat", "All chats now use other:two.")
    assert agent.requests[0].model is None


async def test_listing_flags_a_selection_that_is_no_longer_available(tmp_path: Path) -> None:
    agent, channel = SelectableAgent(), _operator_channel()
    host = TalonHost(config=_config(tmp_path), agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, _from("op", "/model other:two"))
        agent.catalog = {"test": ["primary"]}
        await host.receive_message(channel, _from("op", "/model"))
    finally:
        await host.stop()

    assert channel.sent[-1][1].startswith(
        "All chats use test:primary (default). Its selected model other:two is unavailable."
    )


class RecordingModel(ReplyModel):
    seen: list[str] = Field(default_factory=list)
    input_sizes: list[int] = Field(default_factory=list)

    def _generate(self, messages, *args: object, **kwargs: object):
        self.seen.append(str(messages[-1].content))
        self.input_sizes.append(count_tokens_approximately(messages))
        return super()._generate(messages, *args, **kwargs)


def _sized(monkeypatch: pytest.MonkeyPatch, primary: int, alt: int) -> RecordingModel:
    models = {
        "test:primary": RecordingModel(
            responses=[AIMessage(content="from primary")], profile={"max_input_tokens": primary}
        ),
        "test:alt": RecordingModel(
            responses=[AIMessage(content="from alt")], profile={"max_input_tokens": alt}
        ),
    }
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env",
        lambda model, *_args, **_kwargs: models[model],
    )
    return models["test:alt"]


@pytest.mark.usefixtures("discovered")
async def test_selected_model_brings_its_own_context_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A switch to a larger model must not be held to the startup model's limit."""
    alt = _sized(monkeypatch, primary=2_000, alt=1_000_000)
    long_text = "context " * 4_000
    runtime = _runtime(tmp_path)
    await runtime.start()
    try:
        result = await runtime.invoke(AgentRequest("a", long_text, model="test:alt"))
    finally:
        await runtime.stop()

    assert result.text == "from alt"
    assert len(alt.seen) == 1
    assert alt.seen[0].startswith(long_text)


@pytest.mark.usefixtures("discovered")
async def test_selected_smaller_model_is_held_to_its_own_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A switch to a smaller model must not send it input sized for the startup model."""
    alt = _sized(monkeypatch, primary=1_000_000, alt=2_000)
    long_text = "context " * 4_000
    runtime = _runtime(tmp_path)
    await runtime.start()
    try:
        await runtime.invoke(AgentRequest("a", long_text, model="test:alt"))
    except Exception:  # noqa: BLE001, S110  # rejecting before the call is also correct
        pass
    finally:
        await runtime.stop()

    assert all(long_text not in text for text in alt.seen)


@pytest.mark.usefixtures("discovered")
@pytest.mark.parametrize("smaller_default", [False, True])
async def test_long_conversation_can_switch_to_a_smaller_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, smaller_default: bool
) -> None:
    small = RecordingModel(
        responses=[AIMessage(content="from small")], profile={"max_input_tokens": 16_000}
    )
    large = RecordingModel(
        responses=[AIMessage(content="from large")], profile={"max_input_tokens": 1_000_000}
    )
    models = {
        "test:primary": small if smaller_default else large,
        "test:alt": large if smaller_default else small,
    }
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env",
        lambda model, *_args, **_kwargs: models[model],
    )
    runtime = _runtime(tmp_path)
    await runtime.start()
    try:
        for _ in range(8):
            await runtime.invoke(
                AgentRequest("a", "context " * 2_000, model="test:alt" if smaller_default else None)
            )
        result = await runtime.invoke(
            AgentRequest("a", "Continue.", model=None if smaller_default else "test:alt")
        )
    finally:
        await runtime.stop()

    assert large.input_sizes[-1] > 16_000
    assert result.text == "from small"
    assert len(small.input_sizes) >= 2  # Summarization and the main reply both ran.
    assert max(small.input_sizes) <= 16_000


class _FakeSummarizer:
    name = "SummarizationMiddleware"
    trace_policy = None

    def __init__(self, model: object) -> None:
        self.model = model

    def wrap_model_call(self, request, handler):
        return handler((self.model, request))


class _Request:
    def __init__(self) -> None:
        self.model = "startup"

    def override(self, *, model: object) -> tuple[str, object]:
        return ("overridden", model)


def _summarization(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[SelectedModelSummarization, list[object]]:
    builds: list[object] = []

    def build(model: object, _backend: object, **_kwargs: object) -> _FakeSummarizer:
        builds.append(model)
        return _FakeSummarizer(model)

    monkeypatch.setattr("deepagents_talon.model_selection._summarization_middleware", build)
    middleware = SelectedModelSummarization(lambda: cast("Any", "startup"), cast("Any", None))
    return middleware, builds


def _run(middleware: SelectedModelSummarization, selected: object | None) -> tuple:
    token = ACTIVE_MODEL.set(cast("Any", selected))
    try:
        return middleware.wrap_model_call(cast("Any", _Request()), lambda seen: seen)
    finally:
        ACTIVE_MODEL.reset(token)


def test_summarizer_follows_the_selected_model_and_is_built_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    middleware, builds = _summarization(monkeypatch)
    selected = object()

    first = _run(middleware, selected)
    second = _run(middleware, selected)

    assert middleware.name == "SummarizationMiddleware"
    assert first == second == (selected, ("overridden", selected))
    assert builds == [selected]
    assert _run(middleware, None)[0] == "startup"
    assert builds == [selected, "startup"]


def _compaction_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selected: ToolRecorder
) -> DeepAgentRuntime:
    models = {"test:primary": ReplyModel(responses=[]), "test:alt": selected}
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env",
        lambda model, *_args, **_kwargs: models[model],
    )
    deferred = StructuredTool(
        name="lookup",
        description="word " * 20_000,
        args_schema={},
        metadata={MCP_TOOL_METADATA_KEY: True},
    )
    return _runtime(
        tmp_path,
        tools=[deferred],
        env={
            "TEST_API_KEY": "key",
            "DEEPAGENTS_TALON_MCP_EAGER_TOOL_LIMIT": "0",
            "DEEPAGENTS_TALON_VERBOSITY": "2",
        },
    )


@pytest.mark.usefixtures("discovered", "turn_clock")
@pytest.mark.parametrize("fallback", [False, True], ids=["success", "tool-call"])
async def test_automatic_compaction_on_selected_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, fallback: bool
) -> None:
    replies = [AIMessage("ok") for _ in range(9)]
    if fallback:
        replies.append(call("send_message", text="internal"))
    replies.extend([AIMessage("the summary"), AIMessage("answer")])
    selected = ToolRecorder(responses=replies, profile={"max_input_tokens": 100_000})
    runtime = _compaction_runtime(tmp_path, monkeypatch, selected)
    progress = AsyncMock()
    await runtime.start()
    try:
        for index in range(10):
            text = f"turn {index} " + "word " * 6_600
            result = await runtime.invoke(
                AgentRequest("chat", text, model="test:alt", message_handler=progress)
            )
    finally:
        await runtime.stop()

    assert result.text == "answer"
    progress.assert_not_awaited()
    normal, summary, *standalone, main = selected.seen[8:]
    assert summary[: len(normal)] == normal
    assert normal[0] == main[0]
    assert "lookup" not in selected.schemas[-1]
    assert "send_message" in selected.schemas[-1]
    assert selected.bindings[-3] == selected.bindings[-2] == selected.bindings[-1]
    assert len(standalone) == int(fallback)
    if fallback:
        assert len(standalone[0]) == 1
        assert "turn 1" in standalone[0][0].text
        assert "turn 8" in standalone[0][0].text
    assert "the summary" in main[1].text
    assert main[2:] == summary[-3:-1]
    assert main[-1].text.startswith(text)


def _compaction(tmp_path: Path) -> tuple[Any, ModelRequest[Any]]:
    model = ReplyModel(responses=[])
    model.profile = {"max_input_tokens": 100_000}
    middleware = _summarization_middleware(model, FilesystemBackend(root_dir=tmp_path))
    history = [
        HumanMessage(content=f"turn {index} " + "word " * 7_000, id=f"m{index}")
        for index in range(10)
    ]
    request = ModelRequest(
        model=model,
        messages=history,
        system_message=SystemMessage(content="agent instructions"),
        tools=[{"name": "t", "description": "d", "input_schema": {"type": "object"}}],
        state=cast("Any", {"messages": history}),
        runtime=cast("Any", SimpleNamespace(context=None, store=None, stream_writer=None)),
    )
    return middleware, request


@pytest.mark.parametrize("home", [False, True], ids=["planner", "home"])
async def test_summary_instructions_stay_last_with_planner_goals(
    tmp_path: Path, *, home: bool
) -> None:
    middleware, request = _compaction(tmp_path)
    goals = tmp_path / "planner" / "GOALS.md"
    goals.parent.mkdir()
    goals.write_text("- Ship planner\n", encoding="utf-8")
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=False)
    planner = PlannerHomeMiddleware(backend=backend, goals_path=str(goals))
    sent: list[tuple[ModelRequest[Any], RunnableConfig]] = []

    async def model(seen: ModelRequest[Any]) -> ModelResponse[Any]:
        sent.append((seen, ensure_config()))
        reply = "the summary" if len(sent) == 1 else "done"
        return ModelResponse(result=[AIMessage(content=reply)])

    async def handler(seen: ModelRequest[Any]) -> ModelResponse[Any]:
        return await planner.awrap_model_call(seen, model)

    with ACTIVE_PLANNING.set(PlanningContext(lambda: True, scheduled=not home)):
        response = await middleware.awrap_model_call(request, handler)

    (fork, summary_config), (main, main_config) = sent
    assert TAG_NOSTREAM in summary_config["tags"]
    assert summary_config["metadata"]["lc_source"] == "summarization"
    assert "lc_source" not in main_config["metadata"]
    assert TAG_NOSTREAM not in main_config["tags"]
    assert fork.messages[:-1] == request.messages
    assert not any("planner_goals" in message.text for message in fork.messages)
    assert fork.system_message == main.system_message
    assert "Ship planner" in main.messages[-1].text
    assert main.messages[-2].id == "m9"
    assert "the summary" in main.messages[0].text
    assert response.model_response.result[0] == main.messages[-1]


def test_subagents_keep_the_startup_summarizer(monkeypatch: pytest.MonkeyPatch) -> None:
    middleware, _builds = _summarization(monkeypatch)
    token = _IN_SUBAGENT.set(True)
    try:
        model, request = _run(middleware, object())
    finally:
        _IN_SUBAGENT.reset(token)

    assert model == "startup"
    assert isinstance(request, _Request)


@asynccontextmanager
async def _cache_model(
    provider: str, requests: list[dict[str, Any]], *, call_tool: bool = False
) -> AsyncIterator[BaseChatModel]:
    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if provider == "anthropic":
            first = call_tool and len(requests) == 1
            action = {"type": "tool_use", "id": "t", "name": "current_time", "input": {}}
            body = {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "test-model",
                "content": [action if first else {"type": "text", "text": "done"}],
                "stop_reason": "tool_use" if first else "end_turn",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 1,
                    "cache_creation_input_tokens": 20 if first else 0,
                    "cache_read_input_tokens": 0 if first else 15,
                },
            }
        elif provider == "gemini":
            content = {"role": "model", "parts": [{"text": "done"}]}
            body = {"candidates": [{"content": content, "finishReason": "STOP"}]}
        else:
            message = {"role": "assistant", "content": "done"}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            body = {"model": "test-model", "choices": [choice]}
        return httpx.Response(200, json=body)

    transport = httpx.MockTransport(respond)
    async with httpx.AsyncClient(transport=transport) as client:
        if provider == "anthropic":
            yield ChatAnthropic(model="test-model", api_key="test", http_async_client=client)
        elif provider == "gemini":
            yield ChatGoogleGenerativeAI(
                model="test-model",
                api_key="test",
                client_args={"transport": transport},
                vertexai=False,
            )
        else:
            yield ChatOpenAI(
                model="test-model",
                api_key="test",
                http_async_client=client,
                base_url=f"https://{provider}.example/v1",
                use_responses_api=False,
            )


@pytest.mark.usefixtures("discovered")
@pytest.mark.parametrize(
    "memory_text", [None, "Prefers short answers."], ids=["no-memory", "memory"]
)
@pytest.mark.parametrize("provider", ["anthropic", "openai", "baseten", "gateway"])
async def test_selected_model_request_cache_lifetime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str, memory_text: str | None
) -> None:
    requests: list[dict[str, Any]] = []
    async with _cache_model(provider, requests) as selected:
        models = {
            "test:primary": ReplyModel(responses=[AIMessage(content="primary")]),
            "test:alt": selected,
        }
        monkeypatch.setattr(
            "deepagents_talon.runtime._resolve_model_from_env",
            lambda model, *_args, **_kwargs: models[model],
        )
        memory: tuple[str, ...] = ()
        if memory_text is not None:
            source = tmp_path / "memory.md"
            source.write_text(memory_text)
            memory = (str(source),)
        runtime = _runtime(tmp_path, memory=memory)
        await runtime.start()
        try:
            result = await runtime.invoke(AgentRequest("a", "hi", model="test:alt"))
        finally:
            await runtime.stop()

    assert result.text == "done"
    assert len(requests) == 1
    payload = requests[0]
    if provider == "anthropic":
        control = {"type": "ephemeral", "ttl": "1h"}
        assert payload["cache_control"] == control
        assert payload["system"][-1]["cache_control"] == control
        assert payload["tools"][-1]["cache_control"] == control
        # Anthropic rejects a 1h breakpoint after a 5m one, so every marker must match.
        markers = [
            block["cache_control"]
            for block in [*payload["tools"], *payload["system"]]
            if "cache_control" in block
        ]
        assert all(marker == control for marker in markers)
        if memory_text is not None:
            assert memory_text in json.dumps(payload["system"])
    else:
        assert "cache_control" not in json.dumps(payload)


class _Usage(UsageMetadataCallbackHandler):
    def __init__(self) -> None:
        super().__init__()
        self.roles: list[str] = []

    def on_chat_model_start(
        self, *_args: object, metadata: dict[str, Any] | None = None, **_kwargs: object
    ) -> None:
        self.roles.append((metadata or {}).get("talon_agent", "unknown"))


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
async def test_worker_cache_prefix_and_usage(tmp_path: Path, provider: str) -> None:
    requests: list[dict[str, Any]] = []
    usage = _Usage()
    async with _cache_model(provider, requests, call_tool=True) as model:
        model.callbacks = [usage]
        clock = current_time.model_copy(update={"name": "clock"})
        for assignment, tools in (
            ("Check A", [current_time, clock]),
            ("Check B", [clock, current_time]),
        ):
            spec = {
                "name": "worker",
                "description": "Check",
                "system_prompt": "Help.",
                "tools": tools,
            }
            prepared, _ = prepare_subagents([spec], model, interrupt_on={})
            await prepared[0]["runnable"].ainvoke({"messages": [("user", assignment)]})
        for payload in requests:
            messages = payload["contents" if provider == "gemini" else "messages"]
            opener = next(msg for msg in messages if msg["role"] == "user")
            assert "Check " in json.dumps(opener)
            assert "Host local time" in json.dumps(opener)
            assert "talon_turn_time" not in json.dumps(payload)
        if provider != "anthropic":
            assert len(requests) == 2
            assert "cache_control" not in json.dumps(requests)
            return
        runtime = DeepAgentRuntime(model=model, assistant_dir=tmp_path, env={})
        await runtime.start()
        try:
            await runtime.invoke(AgentRequest("chat", "Hello"))
            await runtime.invoke(
                AgentRequest(
                    "planner", "Wake", planning=PlanningContext(lambda: True, scheduled=True)
                )
            )
        finally:
            await runtime.stop()

    first, followup, fresh, main, planner = requests
    assert first["tools"] == followup["tools"] == fresh["tools"]
    assert first["system"] == followup["system"] == fresh["system"]
    assert first["messages"] == followup["messages"][:1]
    assert first["messages"] != fresh["messages"]
    assert first["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    for payload in (first, main, planner):
        assert "Host local time" in json.dumps(payload["messages"])
        assert payload["system"][-1]["cache_control"] == payload["cache_control"]
    assert main["cache_control"] == planner["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert usage.roles == ["worker", "worker", "worker", "main", "main"]
    details = usage.usage_metadata["test-model"]["input_token_details"]
    assert details["cache_creation"] == 20
    assert details["cache_read"] == 60


async def test_idle_compaction_saves_inline_photos_it_summarizes(tmp_path: Path) -> None:
    prompts: list[str] = []

    class Model(FakeMessagesListChatModel):
        async def ainvoke(self, prompt: object, *_args: object, **_kwargs: object) -> AIMessage:
            prompts.append(str(prompt))
            return AIMessage("summary")

    model = Model(responses=[], profile={"max_input_tokens": 1_000})
    backend = FilesystemBackend(root_dir=tmp_path, virtual_mode=True)
    photo = {"type": "image", "base64": "aGVsbG8=", "mime_type": "image/png"}
    words = "word " * 300
    state = {
        "messages": [
            HumanMessage(content=[{"type": "text", "text": words}, photo]),
            AIMessage("ok"),
            HumanMessage(words),
            AIMessage("ok"),
        ]
    }

    update = await SelectedModelSummarization(lambda: model, backend).acompact(state)

    assert update is not None
    rendered = prompts[0].rsplit("<messages>", 1)[-1]
    assert '<image url="' in rendered
