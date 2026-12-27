"""Tests for Robin channel-reply rendering (`slack_reply`, `linear_comment`)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from textual.app import App, ComposeResult
from textual.widgets import Static

from deepagents_code.app import DeepAgentsApp, TextualSessionState
from deepagents_code.client.hosted_agent import HostedAgent
from deepagents_code.client.robin_replies import (
    delivery_error_detail,
    delivery_label,
    delivery_state,
    extract_robin_reply,
    is_robin_reply_tool,
    parse_reply_result,
    rewrite_slack_tokens,
)
from deepagents_code.tui.textual_adapter import TextualUIAdapter, execute_task_textual
from deepagents_code.tui.widgets.message_store import (
    MessageData,
    MessageType,
    ToolStatus,
)
from deepagents_code.tui.widgets.messages import ToolCallMessage, ToolGroupSummary
from deepagents_code.tui.widgets.robin_reply import RobinReplyMessage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from textual.widget import Widget

    from deepagents_code.client.hosted_agent import HostedThread
    from deepagents_code.event_bus import EventSource

_SLACK_PERMALINK = "https://langchain.slack.com/archives/C0B4H54MB35/p1798328173701819"


class _ReplyHostApp(App[None]):
    """Minimal Textual host for mounting `RobinReplyMessage` widgets."""

    def __init__(self, widget: RobinReplyMessage) -> None:
        super().__init__()
        self._widget = widget

    def compose(self) -> ComposeResult:
        yield self._widget


class _FakeHostedAgent(HostedAgent):
    """Minimal `HostedAgent` stub for live-stream `execute_task_textual` tests."""

    service = "Robin"

    def __init__(self, events: list[tuple[object, ...]]) -> None:
        self._events = events

    def label(self) -> str:
        return "Robin"

    async def describe(self, thread_id: str) -> HostedThread | None:
        del thread_id
        return None

    async def thread_url(self, thread_id: str) -> str | None:
        return f"https://robin.example.com/agents/{thread_id}"

    def unavailable_reason(self, value: str, mode: str) -> str | None:
        del value, mode
        return None

    def external_events(self) -> EventSource:
        raise NotImplementedError

    async def aput_store_item(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    async def astream(
        self,
        input: object,  # noqa: A002
        config: object = None,
        *,
        stream_mode: object = None,
        subgraphs: bool = False,
        context: object = None,
    ) -> AsyncIterator[tuple[object, ...]]:
        del input, config, stream_mode, subgraphs, context
        for event in self._events:
            yield event

    async def aget_state(self, config: object) -> None:
        del config

    async def aupdate_state(
        self, config: object, values: object, as_node: object = None
    ) -> None:
        del config, values, as_node


class _FakeLocalAgent:
    """Non-hosted agent stub verifying local tools stay `ToolCallMessage`."""

    def __init__(self, events: list[tuple[object, ...]]) -> None:
        self._events = events

    async def aput_store_item(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    async def astream(
        self,
        input: object,  # noqa: A002
        config: object = None,
        *,
        stream_mode: object = None,
        subgraphs: bool = False,
        context: object = None,
    ) -> AsyncIterator[tuple[object, ...]]:
        del input, config, stream_mode, subgraphs, context
        for event in self._events:
            yield event


class TestRobinReplyHelpers:
    """Tests for `deepagents_code.client.robin_replies` parsing and formatting."""

    def test_rewrite_slack_tokens_formats_mentions_links_and_preserves_code(
        self,
    ) -> None:
        pr_url = "https://github.com/langchain-ai/deepagents/pull/1"
        raw = (
            "Hi <@U0917JZ8NLB|bossman> and <@U12345> in <#C0B4H54MB35|mason-brain> "
            "<!here> <!subteam^S99|eng-team> — see "
            f"<{pr_url}|deepagents#1 &amp; docs> "
            "and <https://example.com>. "
            "Keep `<@U0917JZ8NLB|raw>` and:\n```python\nx = '<#C123|code>'\n```"
        )

        rewritten = rewrite_slack_tokens(raw)

        assert "@bossman" in rewritten
        assert "@U12345" in rewritten
        assert "#mason-brain" in rewritten
        assert "@here" in rewritten
        assert "@eng-team" in rewritten
        assert f"[deepagents#1 & docs]({pr_url})" in rewritten
        assert "https://example.com." in rewritten
        assert "`<@U0917JZ8NLB|raw>`" in rewritten
        assert "x = '<#C123|code>'" in rewritten

    def test_extract_slack_message_and_options_capped_at_five(self) -> None:
        spec = extract_robin_reply(
            "slack_reply",
            {
                "message": "Ship it? <https://example.com|Details>",
                "options": ["One", "", "Two", "Three", "Four", "Five", "Six"],
            },
        )

        assert spec is not None
        assert spec.channel == "slack"
        assert spec.body == "Ship it? [Details](https://example.com)"
        assert spec.options == ("One", "Two", "Three", "Four", "Five")

    def test_extract_slack_blocks_renders_sections_and_action_buttons(self) -> None:
        spec = extract_robin_reply(
            "slack_reply",
            {
                "message": "fallback",
                "blocks": [
                    {
                        "type": "header",
                        "text": {"type": "plain_text", "text": "PR Ready"},
                    },
                    {
                        "type": "section",
                        "text": {"type": "mrkdwn", "text": "Reviewed by <@U1|alice>"},
                    },
                    {"type": "divider"},
                    {
                        "type": "context",
                        "elements": [{"type": "mrkdwn", "text": "Checks green"}],
                    },
                    {
                        "type": "actions",
                        "elements": [
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "Merge"},
                            },
                            {
                                "type": "button",
                                "text": {"type": "plain_text", "text": "Hold"},
                            },
                        ],
                    },
                ],
            },
        )

        assert spec is not None
        assert "### PR Ready" in spec.body
        assert "Reviewed by @alice" in spec.body
        assert "---" in spec.body
        assert "Checks green" in spec.body
        assert spec.options == ("Merge", "Hold")

    @pytest.mark.parametrize(
        ("block", "expected"),
        [
            ({"type": "markdown", "text": "**Ship it?**"}, "**Ship it?**"),
            (
                {
                    "type": "rich_text",
                    "elements": [
                        {
                            "type": "rich_text_section",
                            "elements": [
                                {"type": "text", "text": "Hi "},
                                {"type": "user", "user_id": "U123"},
                            ],
                        }
                    ],
                },
                "Hi @U123",
            ),
            ({"type": "future_block"}, "Fallback question"),
        ],
    )
    def test_slack_block_reply_keeps_body_and_options(
        self, block: dict[str, object], expected: str
    ) -> None:
        spec = extract_robin_reply(
            "slack_reply",
            {
                "message": "Fallback question",
                "blocks": [
                    block,
                    {
                        "type": "actions",
                        "elements": [
                            {"type": "button", "text": {"text": "Yes"}},
                        ],
                    },
                ],
            },
        )
        assert spec is not None
        assert spec.body == expected
        assert spec.options == ("Yes",)

    def test_extract_linear_comment_and_reject_empty_calls(self) -> None:
        linear = extract_robin_reply(
            "linear_comment", {"comment_body": "Fixed in #42."}
        )
        assert linear is not None
        assert linear.channel == "linear"
        assert linear.body == "Fixed in #42."
        assert linear.options == ()

        assert not is_robin_reply_tool("slack_reply", {})
        assert not is_robin_reply_tool("slack_reply", {"message": "   "})
        assert not is_robin_reply_tool("linear_comment", {"comment_body": ""})
        assert not is_robin_reply_tool("read_file", {"file_path": "a.py"})

    @pytest.mark.parametrize(
        ("raw_output", "expected_success", "expected_url", "expected_error"),
        [
            (
                json.dumps({"success": True, "message_url": _SLACK_PERMALINK}),
                True,
                _SLACK_PERMALINK,
                None,
            ),
            (
                [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"success": True, "message_url": _SLACK_PERMALINK}
                        ),
                    },
                    {"type": "image", "source": {"type": "base64"}},
                ],
                True,
                _SLACK_PERMALINK,
                None,
            ),
            (
                json.dumps({"success": True, "message_url": _SLACK_PERMALINK})
                + "\n[image]",
                True,
                _SLACK_PERMALINK,
                None,
            ),
            (
                json.dumps({"success": False, "error": "channel_not_found"}),
                False,
                None,
                "channel_not_found",
            ),
            (
                json.dumps(
                    {
                        "success": True,
                        "message_url": "https://evil.example/archives/C1/p123",
                    }
                ),
                True,
                None,
                None,
            ),
            (
                json.dumps({"success": True, "message_url": "javascript:alert(1)"}),
                True,
                None,
                None,
            ),
        ],
    )
    def test_parse_reply_result_shapes_and_url_validation(
        self,
        raw_output: object,
        expected_success: bool | None,
        expected_url: str | None,
        expected_error: str | None,
    ) -> None:
        parsed = parse_reply_result(raw_output)
        assert parsed is not None
        assert parsed.success is expected_success
        assert parsed.message_url == expected_url
        assert parsed.error == expected_error

    def test_delivery_states_and_labels(self) -> None:
        ok = parse_reply_result(json.dumps({"success": True}))
        failed = parse_reply_result(
            json.dumps({"success": False, "error": "rate_limited"})
        )

        assert delivery_state("running", None) == "pending"
        assert (
            delivery_label("slack", "pending", ellipsis="...") == "Sending to Slack..."
        )
        assert (
            delivery_label("linear", "pending", ellipsis="...")
            == "Commenting on Linear..."
        )

        assert delivery_state("success", ok) == "delivered"
        assert delivery_label("slack", "delivered") == "Sent to Slack"
        assert delivery_label("linear", "delivered") == "Commented on Linear"

        assert delivery_state("success", failed) == "failed"
        assert delivery_label("slack", "failed") == "Failed to send to Slack"
        assert delivery_error_detail("success", failed, None, None) == "rate_limited"

        assert delivery_state("rejected", None) == "unconfirmed"
        assert delivery_label("slack", "unconfirmed") == "Slack delivery not confirmed"
        assert delivery_label("linear", "unconfirmed") == "Linear comment not confirmed"


class TestRobinReplyWidgetAndStore:
    """Tests for `RobinReplyMessage` rendering and `MessageData` round-trips."""

    async def test_widget_transitions_from_sending_to_linked_sent_state(self) -> None:
        widget = RobinReplyMessage(
            "slack_reply",
            {"message": "Found the bug in `app.py`.", "options": ["Fix it", "Skip"]},
        )
        widget.set_running()

        async with _ReplyHostApp(widget).run_test() as pilot:
            await pilot.pause()
            header = widget.query_one("#reply-header", Static)
            assert "Sending to Slack" in str(header.render())

            options = widget.query_one("#reply-options", Static)
            options_text = str(options.render())
            assert "Fix it" in options_text
            assert "Skip" in options_text

            widget.set_success(
                json.dumps({"success": True, "message_url": _SLACK_PERMALINK})
            )
            await pilot.pause()

            rendered_header = widget._format_header()
            assert rendered_header.plain == "Sent to Slack"
            assert any(
                span.style.link == _SLACK_PERMALINK
                for span in rendered_header.spans
                if not isinstance(span.style, str)
            )
            assert widget.query_one("#reply-error", Static).display is False

    async def test_widget_shows_error_detail_safely_with_brackets(self) -> None:
        widget = RobinReplyMessage(
            "slack_reply",
            {"message": "Attempting reply"},
        )
        async with _ReplyHostApp(widget).run_test() as pilot:
            await pilot.pause()
            widget.set_error("[/tmp/bad] Slack API 500")
            await pilot.pause()

            header = widget.query_one("#reply-header", Static)
            error_slot = widget.query_one("#reply-error", Static)
            assert header.has_class("-failed")
            assert "Failed to send to Slack" in str(header.render())
            assert error_slot.display is True
            assert "[/tmp/bad] Slack API 500" in str(error_slot.render())

    async def test_message_data_roundtrip_restores_delivery_state(self) -> None:
        original = RobinReplyMessage(
            "slack_reply",
            {"message": "All checks passed.", "options": ["Merge"]},
            id="robin-reply-1",
        )
        original.set_success(json.dumps({"success": False, "error": "not_in_channel"}))

        data = MessageData.from_widget(original)
        assert data.type == MessageType.ROBIN_REPLY
        assert data.content == "All checks passed."
        assert data.tool_name == "slack_reply"
        assert data.tool_status == ToolStatus.SUCCESS

        restored = data.to_widget()
        assert isinstance(restored, RobinReplyMessage)
        assert restored.reply_text == "All checks passed."

        async with _ReplyHostApp(restored).run_test() as pilot:
            await pilot.pause()
            header = restored.query_one("#reply-header", Static)
            error_slot = restored.query_one("#reply-error", Static)
            assert header.has_class("-failed")
            assert "Failed to send to Slack" in str(header.render())
            assert error_slot.display is True
            assert "not_in_channel" in str(error_slot.render())

    def test_message_data_requires_tool_name_for_robin_reply(self) -> None:
        with pytest.raises(ValueError, match="ROBIN_REPLY"):
            MessageData(type=MessageType.ROBIN_REPLY, content="hello")


class TestRobinReplyHistoryConversion:
    """Tests for `_convert_messages_to_data` handling of Robin replies."""

    def test_robin_history_renders_replies_and_splits_tool_groups(self) -> None:
        messages = [
            HumanMessage(content="what's up"),
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "tc-1", "name": "read_file", "args": {"file_path": "a.py"}},
                    {
                        "id": "tc-2",
                        "name": "slack_reply",
                        "args": {
                            "message": "Investigating <@U0917JZ8NLB|bossman>.",
                            "response_type": "progress",
                        },
                    },
                    {"id": "tc-3", "name": "execute", "args": {"command": "pytest"}},
                    {
                        "id": "tc-4",
                        "name": "slack_reply",
                        "args": {
                            "message": "All done.",
                            "response_type": "final",
                        },
                    },
                ],
            ),
            ToolMessage(content="file contents", tool_call_id="tc-1"),
            ToolMessage(
                content=[
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"success": True, "message_url": _SLACK_PERMALINK}
                        ),
                    },
                    {"type": "image", "source": {"type": "base64"}},
                ],
                tool_call_id="tc-2",
            ),
            ToolMessage(content="1 passed", tool_call_id="tc-3"),
            # tc-4 intentionally unmatched to verify unconfirmed status.
        ]

        rows = DeepAgentsApp._convert_messages_to_data(messages, robin=True)

        assert [r.type for r in rows] == [
            MessageType.USER,
            MessageType.TOOL_GROUP,
            MessageType.ROBIN_REPLY,
            MessageType.TOOL_GROUP,
            MessageType.ROBIN_REPLY,
        ]
        first_reply = rows[2]
        assert first_reply.content == "Investigating @bossman."
        assert first_reply.tool_status == ToolStatus.SUCCESS
        parsed = parse_reply_result(first_reply.tool_output)
        assert parsed is not None
        assert parsed.message_url == _SLACK_PERMALINK

        second_reply = rows[4]
        assert second_reply.content == "All done."
        assert second_reply.tool_status == ToolStatus.REJECTED

    def test_non_robin_history_keeps_slack_reply_as_tool_group(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc-1",
                        "name": "slack_reply",
                        "args": {"message": "Not a Robin session"},
                    }
                ],
            ),
            ToolMessage(content="ok", tool_call_id="tc-1"),
        ]

        rows = DeepAgentsApp._convert_messages_to_data(messages, robin=False)
        assert len(rows) == 1
        assert rows[0].type == MessageType.TOOL_GROUP

    def test_malformed_empty_robin_reply_falls_back_to_tool_row(self) -> None:
        messages = [
            AIMessage(
                content="",
                tool_calls=[{"id": "tc-1", "name": "slack_reply", "args": {}}],
            ),
            ToolMessage(content="error", tool_call_id="tc-1", status="error"),
        ]

        rows = DeepAgentsApp._convert_messages_to_data(messages, robin=True)
        assert len(rows) == 1
        assert rows[0].type == MessageType.TOOL


class TestRobinReplyLiveStreamAndCopy:
    """Tests for live streaming via `execute_task_textual` and `/copy`."""

    async def test_live_stream_mounts_robin_reply_for_hosted_agent(self) -> None:
        events: list[tuple[object, ...]] = [
            (
                (),
                "messages",
                (
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "slack_reply",
                                "args": json.dumps(
                                    {"message": "Live update from Robin."}
                                ),
                                "id": "call-reply-1",
                                "index": 0,
                            }
                        ],
                    ),
                    {},
                ),
            ),
            (
                (),
                "messages",
                (
                    ToolMessage(
                        content=json.dumps(
                            {"success": True, "message_url": _SLACK_PERMALINK}
                        ),
                        tool_call_id="call-reply-1",
                        name="slack_reply",
                    ),
                    {},
                ),
            ),
        ]

        mounted: list[Widget] = []
        synced: list[ToolCallMessage | RobinReplyMessage] = []

        mount_message = AsyncMock(
            side_effect=lambda widget: (mounted.append(widget), True)[1]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=lambda _s: None,
            request_approval=AsyncMock(return_value=None),
            sync_tool_message=synced.append,
        )

        await execute_task_textual(
            "check status",
            _FakeHostedAgent(events),
            "robin",
            TextualSessionState(thread_id="robin-thread", auto_approve=True),
            adapter,
        )

        assert len(mounted) == 1
        reply_widget = mounted[0]
        assert isinstance(reply_widget, RobinReplyMessage)
        assert reply_widget.reply_text == "Live update from Robin."
        assert reply_widget._status == "success"
        parsed = parse_reply_result(reply_widget._output)
        assert parsed is not None
        assert parsed.message_url == _SLACK_PERMALINK
        assert synced[-1] is reply_widget

    async def test_live_stream_keeps_tool_call_message_for_local_agent(self) -> None:
        events: list[tuple[object, ...]] = [
            (
                (),
                "messages",
                (
                    AIMessageChunk(
                        content="",
                        tool_call_chunks=[
                            {
                                "name": "slack_reply",
                                "args": json.dumps({"message": "Local MCP tool"}),
                                "id": "call-local-1",
                                "index": 0,
                            }
                        ],
                    ),
                    {},
                ),
            ),
            (
                (),
                "messages",
                (
                    ToolMessage(
                        content="ok",
                        tool_call_id="call-local-1",
                        name="slack_reply",
                    ),
                    {},
                ),
            ),
        ]

        mounted: list[Widget] = []

        mount_message = AsyncMock(
            side_effect=lambda widget: (mounted.append(widget), True)[1]
        )
        adapter = TextualUIAdapter(
            mount_message=mount_message,
            update_status=lambda _s: None,
            request_approval=AsyncMock(return_value=None),
        )

        await execute_task_textual(
            "run tool",
            _FakeLocalAgent(events),
            "local",
            TextualSessionState(thread_id="local-thread", auto_approve=True),
            adapter,
        )

        assert len(mounted) == 1
        assert isinstance(mounted[0], ToolCallMessage)

    async def test_copy_command_copies_latest_robin_reply_and_keeps_it_ungrouped(
        self,
    ) -> None:
        app = DeepAgentsApp()
        copied: list[str] = []

        def fake_copy(_app: DeepAgentsApp, text: str) -> tuple[bool, str | None]:
            copied.append(text)
            return True, None

        async with app.run_test() as pilot:
            await pilot.pause()
            tool = ToolCallMessage("read_file", {"file_path": "a.py"})
            await app._mount_message(tool)
            tool.set_success("ok")
            app._sync_tool_message_state(tool)

            reply = RobinReplyMessage(
                "slack_reply",
                {"message": "Shipped PR #42."},
            )
            await app._mount_message(reply)
            reply.set_success(json.dumps({"success": True}))
            app._sync_tool_message_state(reply)
            await pilot.pause()

            assert len(list(app.query(RobinReplyMessage))) == 1
            assert len(list(app.query(ToolGroupSummary))) == 1
            assert app._store_has_server_output() is True

            with patch(
                "deepagents_code.clipboard.copy_text_to_clipboard",
                side_effect=fake_copy,
            ):
                await app._handle_command("/copy")
                await pilot.pause()

            assert copied == ["Shipped PR #42."]
