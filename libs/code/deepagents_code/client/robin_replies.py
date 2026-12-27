"""Helpers for recognizing and formatting Robin channel-reply tool calls.

In Slack- and Linear-originated Robin threads, the agent replies to the user
through `slack_reply` and `linear_comment` tool calls rather than plain
assistant text. This module extracts the readable reply body, interactive
option labels, and delivery state so `dcode robin` can render those replies as
visible transcript messages instead of collapsing them into tool summaries.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlparse

ReplyChannel = Literal["slack", "linear"]
DeliveryState = Literal["pending", "delivered", "failed", "unconfirmed"]

_REPLY_CHANNELS: dict[str, ReplyChannel] = {
    "slack_reply": "slack",
    "linear_comment": "linear",
}

_MAX_OPTIONS = 5
_MAX_RICH_TEXT_DEPTH = 8

# Match fenced code blocks, inline code spans, or Slack angle-bracket tokens
# (`<target>` / `<target|label>`). Code matches are kept verbatim.
_SLACK_TOKEN_RE = re.compile(
    r"(?P<code>```[\s\S]*?```|`[^`\n]+`)|<([^<>\n|]+)(?:\|([^<>\n]*))?>"
)
_USER_MENTION_RE = re.compile(r"^@[UW][A-Z0-9]+$")
_CHANNEL_MENTION_RE = re.compile(r"^#[CG][A-Z0-9]+$")
_SUBTEAM_MENTION_RE = re.compile(r"^!subteam\^[A-Z0-9]+$")
_BROADCAST_MENTIONS = frozenset({"!here", "!channel", "!everyone"})
_SLACK_ARCHIVE_PATH_RE = re.compile(r"^/archives/[A-Za-z0-9]+/p\d+$")
_SAFE_URL_SCHEMES = frozenset({"http", "https", "mailto"})


@dataclass(frozen=True, slots=True)
class RobinReplySpec:
    """Extracted display payload for a Robin channel-reply tool call."""

    channel: ReplyChannel
    body: str
    options: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RobinReplyResult:
    """Parsed delivery result from a reply tool's `ToolMessage` output."""

    success: bool | None = None
    message_url: str | None = None
    error: str | None = None


def reply_channel(tool_name: str) -> ReplyChannel | None:
    """Return the destination channel for a Robin reply tool, or `None`."""
    return _REPLY_CHANNELS.get(tool_name)


def _decode_slack_entities(text: str) -> str:
    """Return `text` with Slack's escaped angle-bracket HTML entities decoded."""
    return text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")


def _safe_href(target: str) -> str | None:
    """Return `target` if it uses an allowed URL scheme, else `None`."""
    parsed = urlparse(target)
    if parsed.scheme.lower() in _SAFE_URL_SCHEMES and (parsed.netloc or parsed.path):
        return target
    return None


def _safe_slack_message_url(value: object) -> str | None:
    """Return a validated Slack archive permalink, or `None`."""
    if not isinstance(value, str) or not value:
        return None
    parsed = urlparse(value)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https":
        return None
    if host != "slack.com" and not host.endswith(".slack.com"):
        return None
    if not _SLACK_ARCHIVE_PATH_RE.match(parsed.path):
        return None
    return value


def _format_slack_token(raw_target: str, raw_label: str) -> str | None:
    """Return readable Markdown for a Slack `<target|label>` token, or `None`."""
    target = _decode_slack_entities(raw_target)
    label = _decode_slack_entities(raw_label)

    if _USER_MENTION_RE.match(target):
        if label:
            return label if label.startswith("@") else f"@{label}"
        return target

    if _CHANNEL_MENTION_RE.match(target):
        if label:
            return label if label.startswith("#") else f"#{label}"
        return target

    if _SUBTEAM_MENTION_RE.match(target):
        if label:
            return label if label.startswith("@") else f"@{label}"
        return "@subteam"

    if target in _BROADCAST_MENTIONS:
        return f"@{target[1:]}"

    href = _safe_href(target)
    if href is not None:
        if label and label != href:
            return f"[{label}]({href})"
        return href

    return None


def rewrite_slack_tokens(text: str) -> str:
    """Return `text` with Slack mrkdwn tokens rewritten outside code spans."""

    def _replace(match: re.Match[str]) -> str:
        code = match.group("code")
        if code is not None:
            return code
        formatted = _format_slack_token(match.group(2), match.group(3) or "")
        return formatted if formatted is not None else match.group(0)

    return _SLACK_TOKEN_RE.sub(_replace, text)


def _block_text(obj: object) -> str:
    """Return trimmed text from a Slack Block Kit text object or plain string."""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, Mapping):
        text = obj.get("text")
        if isinstance(text, str):
            return text.strip()
    return ""


def _rich_text_leaf(node: Mapping[Any, object]) -> str | None:
    """Return readable text for a rich-text leaf, or `None` if unsupported."""
    match node.get("type"):
        case "text":
            value = node.get("text")
            return value if isinstance(value, str) else None
        case "link":
            url = node.get("url")
            return _block_text(node.get("text")) or (
                url if isinstance(url, str) else None
            )
        case "user" | "channel" | "emoji":
            kind = node.get("type")
            if kind == "emoji":
                name = node.get("name")
                return f":{name}:" if isinstance(name, str) else None
            key, prefix = ("user_id", "@") if kind == "user" else ("channel_id", "#")
            value = node.get(key)
            return f"{prefix}{value}" if isinstance(value, str) else None
        case _:
            return None


def _rich_text_body(node: object, *, depth: int = 0) -> tuple[str, bool]:
    """Return readable rich text and whether all elements were understood."""
    if not isinstance(node, Mapping) or depth > _MAX_RICH_TEXT_DEPTH:
        return "", False
    kind = node.get("type")
    if not isinstance(kind, str) or kind not in {
        "rich_text",
        "rich_text_section",
        "rich_text_list",
        "rich_text_quote",
        "rich_text_preformatted",
    }:
        text = _rich_text_leaf(node)
        return text or "", text is not None
    elements = node.get("elements")
    if not isinstance(elements, list):
        return "", False
    parts = [_rich_text_body(item, depth=depth + 1) for item in elements]
    sep = "\n" if kind in {"rich_text", "rich_text_list"} else ""
    return sep.join(text for text, _ in parts), all(ok for _, ok in parts)


def _extract_slack_blocks(
    blocks: list[object],
) -> tuple[str, tuple[str, ...], bool]:
    """Return Block Kit text, button labels, and whether extraction was complete."""
    sections: list[str] = []
    options: list[str] = []
    complete = True

    for block in blocks:
        if not isinstance(block, Mapping):
            complete = False
            continue
        block_type = block.get("type")
        if block_type == "divider":
            sections.append("---")
        elif block_type == "markdown":
            text = _block_text(block.get("text"))
            if text:
                sections.append(rewrite_slack_tokens(text))
            else:
                complete = False
        elif block_type == "rich_text":
            text, understood = _rich_text_body(block)
            if text.strip():
                sections.append(text.strip())
            complete = complete and understood
        elif block_type == "header":
            text = _block_text(block.get("text"))
            if text:
                sections.append(f"### {rewrite_slack_tokens(text)}")
        elif block_type == "section":
            parts: list[str] = []
            text = _block_text(block.get("text"))
            if text:
                parts.append(rewrite_slack_tokens(text))
            fields = block.get("fields")
            if isinstance(fields, list):
                field_texts = [
                    rewrite_slack_tokens(t)
                    for item in fields
                    if (t := _block_text(item))
                ]
                if field_texts:
                    parts.append("\n".join(field_texts))
            if parts:
                sections.append("\n\n".join(parts))
        elif block_type == "context":
            elements = block.get("elements")
            if isinstance(elements, list):
                ctx_texts = [
                    rewrite_slack_tokens(t)
                    for item in elements
                    if (t := _block_text(item))
                ]
                if ctx_texts:
                    sections.append(" · ".join(ctx_texts))
        elif block_type == "actions":
            elements = block.get("elements")
            if isinstance(elements, list):
                for item in elements:
                    if not isinstance(item, Mapping):
                        continue
                    label = _block_text(item.get("text"))
                    if label:
                        options.append(label)
        else:
            complete = False

    return "\n\n".join(sections), tuple(options[:_MAX_OPTIONS]), complete


def _extract_options(raw: object) -> tuple[str, ...]:
    """Return up to `_MAX_OPTIONS` non-empty string option labels."""
    if not isinstance(raw, list):
        return ()
    labels = [item.strip() for item in raw if isinstance(item, str) and item.strip()]
    return tuple(labels[:_MAX_OPTIONS])


def extract_robin_reply(
    tool_name: str,
    args: Mapping[str, Any] | None,
) -> RobinReplySpec | None:
    """Return extracted display content for a Robin reply tool call, or `None`."""
    channel = reply_channel(tool_name)
    if channel is None or not isinstance(args, Mapping):
        return None

    if channel == "linear":
        raw_body = args.get("comment_body")
        body = raw_body.strip() if isinstance(raw_body, str) else ""
        if not body:
            return None
        return RobinReplySpec(channel=channel, body=body)

    raw_message = args.get("message")
    body = (
        rewrite_slack_tokens(raw_message.strip())
        if isinstance(raw_message, str)
        else ""
    )
    raw_blocks = args.get("blocks")
    if isinstance(raw_blocks, list) and raw_blocks:
        block_body, block_options, complete = _extract_slack_blocks(raw_blocks)
        if block_body or block_options:
            return RobinReplySpec(
                channel=channel,
                body=(block_body or body) if complete else (body or block_body),
                options=block_options,
            )

    options = _extract_options(args.get("options"))
    if not body and not options:
        return None
    return RobinReplySpec(channel=channel, body=body, options=options)


def is_robin_reply_tool(
    tool_name: str,
    args: Mapping[str, Any] | None,
) -> bool:
    """Return whether `tool_name`/`args` should render as a Robin reply."""
    return extract_robin_reply(tool_name, args) is not None


def _parse_json_object(text: str) -> Mapping[Any, Any] | None:
    """Return a JSON dict parsed from `text` or its first non-empty line."""
    stripped = text.strip()
    if not stripped:
        return None
    for candidate in (stripped, stripped.splitlines()[0].strip()):
        if not candidate or candidate[0] not in {"{", "["}:
            continue
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(parsed, dict):
            if "success" in parsed or "message_url" in parsed or "error" in parsed:
                return parsed
            nested_text = parsed.get("text")
            if isinstance(nested_text, str):
                nested = _parse_json_object(nested_text)
                if nested is not None:
                    return nested
            return parsed
        if isinstance(parsed, list):
            extracted = _dict_from_content_blocks(parsed)
            if extracted is not None:
                return extracted
    return None


def _dict_from_content_blocks(blocks: Sequence[object]) -> Mapping[Any, Any] | None:
    """Return a JSON result dict extracted from LangChain content blocks."""
    for item in blocks:
        if isinstance(item, Mapping):
            if "success" in item or "message_url" in item or "error" in item:
                return item
            text = item.get("text")
            if isinstance(text, str):
                parsed = _parse_json_object(text)
                if parsed is not None:
                    return parsed
        elif isinstance(item, str):
            parsed = _parse_json_object(item)
            if parsed is not None:
                return parsed
    return None


def parse_reply_result(output: object) -> RobinReplyResult | None:
    """Return parsed delivery metadata from a reply tool's `ToolMessage` output."""
    data: Mapping[Any, Any] | None = None
    if isinstance(output, Mapping):
        data = output
    elif isinstance(output, list):
        data = _dict_from_content_blocks(output)
    elif isinstance(output, str):
        data = _parse_json_object(output)

    if data is None:
        return None

    raw_success = data.get("success")
    success = raw_success if isinstance(raw_success, bool) else None
    message_url = _safe_slack_message_url(data.get("message_url"))
    raw_error = data.get("error")
    error = (
        raw_error.strip() if isinstance(raw_error, str) and raw_error.strip() else None
    )

    if success is None and message_url is None and error is None:
        return None
    return RobinReplyResult(
        success=success,
        message_url=message_url,
        error=error,
    )


def delivery_state(
    status: str,
    result: RobinReplyResult | None,
) -> DeliveryState:
    """Return the delivery state for a tool lifecycle status and parsed result."""
    if status in {"pending", "running"}:
        return "pending"
    if status == "error":
        return "failed"
    if status in {"rejected", "skipped"}:
        return "unconfirmed"
    if status == "success":
        if result is not None and result.success is False:
            return "failed"
        return "delivered"
    return "unconfirmed"


def delivery_label(
    channel: ReplyChannel,
    state: DeliveryState,
    *,
    ellipsis: str = "…",
) -> str:
    """Return the header label matching Robin Web's `ReplyCard`."""
    if channel == "slack":
        if state == "pending":
            return f"Sending to Slack{ellipsis}"
        if state == "delivered":
            return "Sent to Slack"
        if state == "failed":
            return "Failed to send to Slack"
        return "Slack delivery not confirmed"

    if state == "pending":
        return f"Commenting on Linear{ellipsis}"
    if state == "delivered":
        return "Commented on Linear"
    if state == "failed":
        return "Failed to comment on Linear"
    return "Linear comment not confirmed"


def delivery_error_detail(
    status: str,
    result: RobinReplyResult | None,
    raw_output: str | None,
    reject_reason: str | None,
) -> str | None:
    """Return an error or rejection detail line to show under a reply, if any."""
    state = delivery_state(status, result)
    if state == "failed":
        if result is not None and result.error:
            return result.error
        if raw_output:
            stripped = raw_output.strip()
            if stripped and _parse_json_object(stripped) is None:
                return stripped
    if state == "unconfirmed" and reject_reason and reject_reason.strip():
        return reject_reason.strip()
    return None
