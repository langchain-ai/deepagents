"""T01: inert browser configuration and status in the core host."""

import builtins
import importlib
import json
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from deepagents_talon import browser_config
from deepagents_talon.__main__ import _agent_runtime
from deepagents_talon.browser_config import BrowserConfig, browser_status, load_browser_config
from deepagents_talon.browser_local import LocalBrowserProvider
from deepagents_talon.channels.base import ChannelExposure, ExposureMode
from deepagents_talon.config import TalonConfig
from deepagents_talon.host import TalonHost
from deepagents_talon.interfaces import ChannelMessage
from deepagents_talon.mcp import MCPToolProvider
from deepagents_talon.questions import Answer
from deepagents_talon.runtime import DeepAgentRuntime
from tests.conftest import RecordingChannel
from tests.test_host import ApprovalAgent, BlockingAgent, _wait_for_sent_count
from tests.unit_tests.test_planner_handoff import _ScriptedChatModel
from tests.unit_tests.test_questions import QuestionAgent

_INACTIVE = (
    " Live instances: Main 0, Public 0. Conversation windows: 0 (Main). "
    "Remaining idle: n/a. Pending job handoffs: 0. Main controller: none."
)


@pytest.mark.parametrize("contents", [None, "{}", '{"provider":"disabled"}'])
def test_disabled_does_not_probe_or_write(tmp_path, monkeypatch, contents):
    monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_PROVIDER", "local")
    probe = Mock(side_effect=AssertionError("disabled must not check prerequisites"))
    monkeypatch.setattr(browser_config, "find_spec", probe)
    monkeypatch.setattr(browser_config, "_chrome_executable", probe)
    path = tmp_path / "browser.json"
    if contents is not None:
        path.write_text(contents)
    assert load_browser_config(tmp_path) == BrowserConfig("disabled", 900, 3600)
    assert browser_status(tmp_path) == "Browser: disabled."
    probe.assert_not_called()
    if contents is None:
        assert not path.exists()
    else:
        assert path.read_text() == contents


@pytest.mark.parametrize("key", ["idle_timeout_seconds", "handoff_timeout_seconds"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1", None])
def test_timeouts_must_be_positive_integers(tmp_path, key, value):
    (tmp_path / "browser.json").write_text(json.dumps({key: value}))
    assert browser_status(tmp_path) == (
        f"Browser configuration error: Set {key} in browser.json to a positive integer."
    )


@pytest.mark.parametrize(
    ("contents", "hint"),
    [
        ('{"provider": "secret-canary"}', "Set provider"),
        ('{"provider": []}', "Set provider"),
        ('{"debug": "secret-canary"}', "Set debug"),
        ('{"debug": 1}', "Set debug"),
        ('{"api_key": "secret-canary"}', "Only provider"),
        ('{"provider": "local", "provider": "disabled"}', "duplicate fields"),
        ('{"provider":', "UTF-8 JSON object"),
        ("[]", "JSON object"),
        (" " * 8193, "8 KiB"),
    ],
)
def test_invalid_config_reports_safe_hint(tmp_path, contents, hint):
    (tmp_path / "browser.json").write_text(contents)
    reply = browser_status(tmp_path)
    assert reply.startswith("Browser configuration error:")
    assert hint in reply
    assert "secret-canary" not in reply


def test_config_rejects_symlink(tmp_path):
    other = tmp_path / "other.json"
    other.write_text("{}")
    (tmp_path / "browser.json").symlink_to(other)
    assert "readable regular browser.json" in browser_status(tmp_path)


def test_unsupported_provider_never_probes_local(tmp_path, monkeypatch):
    (tmp_path / "browser.json").write_text('{"provider": "langsmith"}')
    probe = Mock(side_effect=AssertionError("must not probe local"))
    monkeypatch.setattr(browser_config, "find_spec", probe)
    assert "langsmith is unsupported" in browser_status(tmp_path)
    probe.assert_not_called()


def test_local_reports_prerequisites_without_launch(tmp_path, monkeypatch):
    (tmp_path / "browser.json").write_text('{"provider": "local", "idle_timeout_seconds": 17}')
    assert load_browser_config(tmp_path) == BrowserConfig("local", 17, 3600)
    spec = Mock(return_value=None)
    chrome = Mock(return_value=None)
    monkeypatch.setattr(browser_config, "find_spec", spec)
    monkeypatch.setattr(browser_config.shutil, "which", chrome)
    monkeypatch.setattr(browser_config.sys, "platform", "unsupported")
    assert "requires Linux or macOS" in browser_status(tmp_path)
    spec.assert_not_called()
    monkeypatch.setattr(browser_config.sys, "platform", "linux")
    assert "Install 'deepagents-talon[browser]'" in browser_status(tmp_path)
    spec.assert_called_once_with("stagehand")
    chrome.assert_not_called()
    spec.return_value = object()
    assert "Install Chrome or Chromium" in browser_status(tmp_path)
    chrome.return_value = "/synthetic/chromium"
    monkeypatch.delenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", raising=False)
    assert "DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER=1" in browser_status(tmp_path)
    monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", "1")
    reply = browser_status(tmp_path)
    assert "local prerequisites found (not launched" in reply
    assert "Idle timeout: 17s; handoff timeout: 3600s." in reply


def _owner_channel():
    channel = RecordingChannel()
    channel.config = SimpleNamespace(
        exposure=ChannelExposure(mode=ExposureMode.OPEN, operator_ids=frozenset({"owner"}))
    )
    return channel


async def test_slash_browser_commands_bypass_pending_approval_but_aliases_do_not(tmp_path):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    agent, channel = ApprovalAgent(), _owner_channel()
    agent.browser_status = Mock(return_value="synthetic activity")
    agent.browser_control = AsyncMock(return_value="Main window shown.")
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "work", "owner"))
        await _wait_for_sent_count(channel, 1)
        _, prompt = channel.sent[0]
        await host.receive_message(channel, ChannelMessage("chat", "/browser show", "owner"))
        assert channel.sent[-1] == ("chat", "Main window shown.")
        await host.receive_message(channel, ChannelMessage("chat", "show the browser", "owner"))
        assert channel.sent[-1] == ("chat", prompt)
        agent.browser_control.assert_awaited_once()
        await host.receive_message(channel, ChannelMessage("chat", "approve", "owner"))
        await _wait_for_sent_count(channel, 4)
        assert channel.sent[-1] == ("chat", "decision:approve")
        assert len(agent.requests) == len(agent.approvals) == 1
    finally:
        await host.stop()


async def test_browser_alias_requires_owner_but_slash_rejects_nonowners(tmp_path):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    agent, channel = BlockingAgent(), _owner_channel()
    agent.browser_status = Mock(return_value="synthetic activity")
    agent.browser_control = AsyncMock(return_value="Main window closed.")
    host = TalonHost(config=config, agent=agent, channels=[channel])
    forged = {"from_self": True, "browser_operator": True, "sender_id": "owner"}
    await host.start()
    try:
        await host.receive_message(
            channel, ChannelMessage("chat", "/browser close", "visitor", metadata=forged)
        )
        assert channel.sent[-1] == ("chat", "Browser controls are available only to the owner.")
        alias = "Close the browser."
        await host.receive_message(
            channel, ChannelMessage("chat", alias, "visitor", metadata=forged)
        )
        await _wait_for_sent_count(channel, 2)
        assert channel.sent[-1] == ("chat", f"reply:{alias}")
        agent.browser_control.assert_not_awaited()
        await host.receive_message(channel, ChannelMessage("chat", alias, "owner"))
        assert channel.sent[-1] == ("chat", "Main window closed.")
        agent.browser_control.assert_awaited_once()
        assert [request.text for request in agent.requests] == [alias]
    finally:
        await host.stop()


async def test_browser_alias_can_answer_a_pending_question(tmp_path):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    agent, channel = QuestionAgent(), _owner_channel()
    agent.browser_status = Mock(return_value="synthetic activity")
    agent.browser_control = AsyncMock(return_value="Main window closed.")
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "ask", "owner"))
        await _wait_for_sent_count(channel, 1)
        await host.receive_message(channel, ChannelMessage("chat", "/browser close", "owner"))
        assert channel.sent[-1] == ("chat", "Main window closed.")
        await host.receive_message(channel, ChannelMessage("chat", "Close the browser.", "owner"))
        await _wait_for_sent_count(channel, 4)
        assert channel.sent[-1] == ("chat", "done")
        assert agent.answers == [(Answer(other="Close the browser."),)]
        agent.browser_control.assert_awaited_once()
    finally:
        await host.stop()


async def test_tb06_non_commands_do_not_dispatch_browser_controls(tmp_path):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    agent, channel = BlockingAgent(), _owner_channel()
    agent.browser_status = Mock(return_value="synthetic activity")
    agent.browser_control = AsyncMock(side_effect=AssertionError)
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        messages = (
            ChannelMessage("chat", 'Explain "show the browser"', "owner"),
            ChannelMessage("chat", "do not pause the browser", "owner"),
            ChannelMessage("chat", "notes:\nclose the browser", "owner"),
            ChannelMessage(
                "chat", "resume the browser", "owner", metadata={"voice_transcribed": True}
            ),
        )
        for count, message in enumerate(messages, 1):
            await host.receive_message(channel, message)
            await _wait_for_sent_count(channel, count)
        assert [request.text for request in agent.requests] == [
            message.text for message in messages
        ]
    finally:
        await host.stop()


async def test_browser_status_stays_out_of_the_agent_and_invalid_config_does_not_break_chat(
    tmp_path,
):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    config.ensure_home()
    path = config.home / "browser.json"
    path.write_text("not json")
    channel = _owner_channel()
    agent = BlockingAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        for text in ("/browser status", "/browser open"):
            await host.receive_message(channel, ChannelMessage("chat", text, "owner"))
        assert channel.sent[0][1].startswith("Browser configuration error:")
        assert channel.sent[1][1] == "Usage: /browser status|show|pause|resume|close|downloads"
        assert not agent.requests
        await host.receive_message(channel, ChannelMessage(conversation_id="chat", text="hello"))
        await _wait_for_sent_count(channel, 3)
        assert channel.sent[2][1] == "reply:hello"
        path.unlink()
        await host.receive_message(channel, ChannelMessage("chat", "/browser status", "owner"))
        assert channel.sent[3][1] == "Browser: disabled." + _INACTIVE
    finally:
        await host.stop()


@pytest.fixture
def no_browser_io(monkeypatch):
    blocked = {"stagehand", "browserbase", "deepagents_talon.browser_trial"}
    attempts: list[str] = []

    def guard(original):
        def checked(name: str, *args: object, **kwargs: object):
            if any(name == module or name.startswith(f"{module}.") for module in blocked):
                attempts.append(name)
                msg = f"Unexpected browser import: {name}"
                raise AssertionError(msg)
            return original(name, *args, **kwargs)

        return checked

    monkeypatch.setattr(builtins, "__import__", guard(builtins.__import__))
    monkeypatch.setattr(importlib, "import_module", guard(importlib.import_module))
    launch = Mock(side_effect=AssertionError("Browser status must not launch a process"))
    monkeypatch.setattr(subprocess, "Popen", launch)
    yield
    assert not attempts
    launch.assert_not_called()


@pytest.mark.parametrize(
    ("provider", "sdk", "hint"),
    [
        pytest.param(
            "langsmith",
            None,
            "langsmith is unsupported. Set provider to local or disabled.",
            id="unsupported-langsmith",
        ),
        pytest.param(
            "local",
            None,
            "Install 'deepagents-talon[browser]' in Talon's environment.",
            id="local-missing-sdk",
        ),
        pytest.param(
            "local",
            object(),
            "Install Chrome or Chromium and make it available on PATH.",
            id="local-missing-chrome",
        ),
    ],
)
@pytest.mark.usefixtures("no_browser_io")
async def test_unavailable_browser_status_does_not_break_chat(
    tmp_path, monkeypatch, provider, sdk, hint
):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    path = config.ensure_home() / "browser.json"
    contents = json.dumps({"provider": provider})
    path.write_text(contents)
    spec = Mock(return_value=sdk)
    chrome = Mock(return_value=None)
    monkeypatch.setattr(browser_config, "find_spec", spec)
    monkeypatch.setattr(browser_config, "_chrome_executable", chrome)
    channel, agent = _owner_channel(), BlockingAgent()
    host = TalonHost(config=config, agent=agent, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "/browser status", "owner"))
        prefix = (
            "Browser unavailable:" if provider == "langsmith" else "Browser: local unavailable."
        )
        assert channel.sent == [("chat", f"{prefix} {hint}" + _INACTIVE)]
        assert not agent.requests
        assert path.read_text() == contents
        await channel.receive("hello")
        await _wait_for_sent_count(channel, 2)
        assert channel.sent[-1] == ("chat", "reply:hello")
        assert [request.text for request in agent.requests] == ["hello"]
        assert path.read_text() == contents
        if provider == "langsmith":
            spec.assert_not_called()
        else:
            spec.assert_called_once_with("stagehand")
        if sdk is None:
            chrome.assert_not_called()
        else:
            chrome.assert_called_once_with()
    finally:
        await host.stop()


@pytest.mark.usefixtures("no_browser_io")
async def test_disabled_browser_status_and_runtime_catalog(tmp_path, monkeypatch):
    config = TalonConfig.from_env({}, base_home=tmp_path)
    path = config.ensure_home() / "browser.json"
    path.write_text('{"provider":"disabled"}')
    probe = Mock(side_effect=AssertionError("disabled must not check prerequisites"))
    monkeypatch.setattr(browser_config, "find_spec", probe)
    monkeypatch.setattr(browser_config, "_chrome_executable", probe)
    model = _ScriptedChatModel(responses=[AIMessage(content="synthetic reply")])
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", Mock(return_value=model)
    )
    runtime = DeepAgentRuntime(
        model="synthetic:model", assistant_dir=config.home, env={}, include_web_tools=False
    )
    channel = _owner_channel()
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "/browser status", "owner"))
        assert channel.sent == [("chat", "Browser: disabled." + _INACTIVE)]
        assert not model.model_messages
        await host.receive_message(channel, ChannelMessage("chat", "browser status", "owner"))
        await _wait_for_sent_count(channel, 2)
        assert channel.sent[-1] == ("chat", "synthetic reply")
        for names in (runtime._full_tool_catalog, model.bound_tool_names[-1]):
            assert {"read_file", "ls"} <= set(names)
            assert not any("browser" in name.lower() for name in names)
        probe.assert_not_called()
    finally:
        await host.stop()


@pytest.mark.parametrize("operator_debug", [False, True])
async def test_tb11_cli_wires_lazy_local_provider_and_redacted_host_status(
    tmp_path, monkeypatch, operator_debug
):
    if operator_debug:
        monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_DEBUG", "1")
    else:
        monkeypatch.delenv("DEEPAGENTS_TALON_BROWSER_DEBUG", raising=False)
    config = TalonConfig.from_env({"DEEPAGENTS_TALON_MODEL": "synthetic:model"}, base_home=tmp_path)
    home = config.ensure_home()
    (home / "browser.json").write_text('{"provider":"local","debug":true}')
    load = AsyncMock(return_value=SimpleNamespace(servers=(), tools=()))
    monkeypatch.setattr(MCPToolProvider, "load", load)
    launch = AsyncMock(side_effect=AssertionError("status must not start Chrome"))
    monkeypatch.setattr(LocalBrowserProvider, "start", launch)
    monkeypatch.setattr(browser_config, "find_spec", Mock(return_value=object()))
    monkeypatch.setattr(
        browser_config, "_chrome_executable", Mock(return_value="/synthetic/chrome")
    )
    model = _ScriptedChatModel(responses=[])
    monkeypatch.setattr(
        "deepagents_talon.runtime._resolve_model_from_env", Mock(return_value=model)
    )
    monkeypatch.delenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", raising=False)
    assert (await _agent_runtime(config))._browser is None
    monkeypatch.setenv("DEEPAGENTS_TALON_BROWSER_TRUSTED_SINGLE_USER", "1")
    runtime = await _agent_runtime(config)
    manager, _ = runtime._browser
    assert manager._config.debug is operator_debug
    channel = _owner_channel()
    host = TalonHost(config=config, agent=runtime, channels=[channel])
    await host.start()
    try:
        await host.receive_message(channel, ChannelMessage("chat", "/browser status", "owner"))
        assert channel.sent == [
            (
                "chat",
                "Browser: local prerequisites found (not launched by status). "
                "Idle timeout: 900s; handoff timeout: 3600s." + _INACTIVE,
            )
        ]
        assert not model.model_messages
        assert not (home / "browser-profiles").exists()
        assert "browser_snapshot" in runtime._full_tool_catalog
    finally:
        await host.stop()
    launch.assert_not_awaited()
