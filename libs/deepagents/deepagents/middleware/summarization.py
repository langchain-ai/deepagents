"""Summarization middleware for automatic and tool-based conversation compaction.

This module provides two middleware classes and a convenience factory:

- `SummarizationMiddleware` — automatically compacts the conversation when token
    usage exceeds a configurable threshold.

    Older messages are summarized via an LLM call and the full history is
    offloaded to a backend for later retrieval.
- `SummarizationToolMiddleware` — exposes a `compact_conversation` tool that
    lets the agent (or a human-in-the-loop approval flow) trigger compaction on
    demand.

    Composes with a `SummarizationMiddleware` instance and reuses its
    summarization engine.
- `create_summarization_tool_middleware` — convenience factory that creates both
    middleware layers with model-aware defaults.

## Usage

```python
from deepagents import create_deep_agent
from deepagents.middleware.summarization import (
    SummarizationMiddleware,
    SummarizationToolMiddleware,
)
from deepagents.backends import FilesystemBackend

backend = FilesystemBackend(root_dir="/data")

summ = SummarizationMiddleware(
    model="gpt-5.5",
    backend=backend,
    trigger=("fraction", 0.85),
    keep=("fraction", 0.10),
)
tool_mw = SummarizationToolMiddleware(summ)

agent = create_deep_agent(middleware=[summ, tool_mw])
```

## Storage

Offloaded messages are stored as markdown at `/conversation_history/{session_id}.md`,
where `session_id` is an internally generated per-invocation id.

Each summarization event appends a new section to this file, creating a running
log of all evicted messages. Base64 media in evicted messages is written
separately under `<artifacts_root>/conversation_history/media/` and referenced
by path from the markdown, so the history file stays text-only (see
`_offload_inline_media` for the exact path).

## Summary prompt

`DEEPAGENTS_DEFAULT_SUMMARY_PROMPT` augments LangChain's `DEFAULT_SUMMARY_PROMPT`
with a deepagents-specific addendum explaining the media reference tags that the
offloading behavior introduces, so the summarizing model knows to preserve them.
It is the default `summary_prompt` for `SummarizationMiddleware` and both
factories.
"""

from __future__ import annotations

import asyncio
import base64
import contextvars
import hashlib
import inspect
import logging
import mimetypes
import urllib.parse
import uuid
import warnings
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Never, NotRequired, cast, get_args

from langchain.agents.middleware.summarization import (
    _DEFAULT_MESSAGES_TO_KEEP,
    _DEFAULT_TRIM_TOKEN_LIMIT,
    DEFAULT_SUMMARY_PROMPT,
    ContextSize,
    SummarizationMiddleware as LCSummarizationMiddleware,
    TokenCounter,
)
from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain.tools import (
    ToolRuntime,  # noqa: TC002  # runtime import: StructuredTool resolves the compact-tool annotations at schema-inference time
)
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
    add_notification_metadata,
    get_buffer_string,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.runnables.config import ensure_config, merge_configs, var_child_runnable_config
from langgraph.constants import TAG_NOSTREAM
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command
from pydantic import BaseModel
from typing_extensions import TypedDict

from deepagents.backends import CompositeBackend
from deepagents.middleware._overflow_clip import _aclip_overflow_tail, _clip_overflow_tail
from deepagents.middleware._utils import append_to_system_message

_MEDIA_REFERENCE_SUMMARY_PROMPT = """<media_reference_information>
Conversation history may include XML media reference tags, for example:
<image url=\"/conversation_history/media/{{hash}}.png\" />
These tags mean the original message included media that was preserved at the referenced backend path.
Treat the tag and path as part of the conversation context. Do not infer visual details that are not available from surrounding text.
When the media could be important for future context, preserve the media reference in your summary.
The model consuming the summary can call `read_file` on the referenced path if it needs to inspect the media.
</media_reference_information>"""

# NOTE: This splices the media-reference addendum in just before the
# `<messages>` marker that `DEFAULT_SUMMARY_PROMPT` exposes. That marker is a
# load-bearing contract -- see the `DEFAULT_SUMMARY_PROMPT` docstring in
# langchain for the downstream-dependency note.
DEEPAGENTS_DEFAULT_SUMMARY_PROMPT = DEFAULT_SUMMARY_PROMPT.replace(
    "\n<messages>\n",
    f"\n{_MEDIA_REFERENCE_SUMMARY_PROMPT}\n\n<messages>\n",
    1,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.summarization import Summarizer
    from langchain.agents.middleware.types import ModelRequest
    from langchain.chat_models import BaseChatModel
    from langchain_core.runnables import RunnableConfig
    from langchain_core.tools import BaseTool

    from deepagents.backends.protocol import BackendProtocol, FileUploadResponse

logger = logging.getLogger(__name__)

_OUTPUT_RESERVE_CAP_DIVISOR = 4
"""Cap on the output reservation, as a fraction of the input limit, when output fills the whole budget."""

_OUTPUT_LIMIT_KEYS = ("max_tokens", "max_completion_tokens", "max_output_tokens")
"""Model settings that limit the length of a reply, across providers."""

_INPUT_HEADROOM = 0.95
"""Share of the advertised input limit a request may fill."""

_SUMMARY_REPLY_FLOOR = 8192
"""Least room, in tokens, a shared summary request must leave for its reply when its reply limit is lowered."""

_AGENT_CALL: contextvars.ContextVar[tuple[ModelRequest, Callable[[ModelRequest], Any]] | None] = contextvars.ContextVar(
    "deepagents_summarized_agent_call", default=None
)
"""The agent's model request being compacted, with the handler that sends it."""

_AGENT_PROMPT_SUMMARY_PREFIX = (
    "Pause the task for this one reply: the older part of the conversation above is about to be "
    "replaced by a summary, and you write that summary now. Do not call any tools. Reply with only "
    "the summary.\n\n"
)

_AGENT_PROMPT_SUMMARY_FAILED = "Summary through the agent's prompt failed; summarizing standalone."


class CompactConversationSchema(BaseModel):
    """Input schema for the `compact_conversation` tool."""


SUMMARIZATION_EVENT_KEY = "_summarization_event"
"""State key holding the most recent `SummarizationEvent`."""

SUMMARIZATION_SESSION_ID_KEY = "_summarization_session_id"
"""State key holding the id that names the offload history file."""

SUMMARIZATION_REQUESTED_KEY = "_summarization_requested"
"""State key a host sets to compact on the next model call.

Set it from a middleware hook that runs before the model call, `before_agent`
or `before_model`. The summarization middleware then compacts on its next model
call even below its trigger, and clears the key in the same state update.

The value names the prompt the summary is written with:

- `"agent_prompt"`: continue the agent's own request, as automatic summaries do
    when `reuse_agent_prompt` is on. Use it while the provider still caches the
    thread's prompt, such as soon after a turn ends.
- `"standalone"`: the standalone summary prompt. Use it once the cache has likely
    expired, where continuing the agent's request would write the whole history
    to the cache just before the summary replaces it.

When the thread ends in the agent's finished reply, there is nothing to answer,
so the run ends after the summary without another model reply. Otherwise the
agent answers from the compacted thread.

The key takes one write per graph step. Do not set it from `wrap_model_call` or
from tools, where it can meet a second write in the same step. It is private
state, so a value passed in the graph input is ignored.
"""

CompactionPrompt = Literal["agent_prompt", "standalone"]
"""The prompt a requested compaction writes its summary with."""

_BEDROCK_PROVIDERS = frozenset({"bedrock", "bedrock_converse"})
"""`model_provider` values for Amazon Bedrock, which serves Claude among other models."""

_NATIVE_REASONING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning_content"})
"""Reasoning block types in the Anthropic and Bedrock Converse native formats."""


class SummarizationEvent(TypedDict):
    """Represents a summarization event."""

    cutoff_index: int
    """The index in the messages list where summarization occurred."""

    cutoff_message_id: NotRequired[str | None]
    """Id of the message at `cutoff_index`; stays correct when earlier messages are removed.

    `None` if that message has no id. Absent on events created before this field existed.
    """

    summary_message: HumanMessage
    """The `HumanMessage` containing the summary."""

    file_path: str | None
    """Path where the conversation history was offloaded, or `None` if offload failed."""

    created_at_index: NotRequired[int]
    """Number of state messages when the summary was created.

    Messages from `cutoff_index` up to this index were kept verbatim from before
    the summary. Claude binds each reasoning block to the conversation before it
    and can reject a request once that conversation changes, so their reasoning
    blocks are left out of the messages the model sees. Absent on events created
    before this field existed.
    """


class TriggerClause(TypedDict, total=False):
    """Dictionary-based summarization trigger with AND semantics."""

    tokens: int
    """Trigger when token count reaches or exceeds this value."""

    messages: int
    """Trigger when message count reaches or exceeds this value."""

    fraction: float
    """Trigger when token count reaches this fraction of the model context window."""


class TruncateArgsSettings(TypedDict, total=False):
    """Settings for truncating large tool-call arguments in older messages.

    This is a lightweight, pre-summarization optimization that fires at a lower
    token threshold than full conversation compaction. When triggered, only the
    `args` values on `AIMessage.tool_calls` in messages *before* the keep window
    are shortened — recent messages are left intact.

    Typical large arguments include `write_file` content, `edit_file` patches,
    and verbose `execute` outputs.
    """

    trigger: ContextSize | None
    """Token/message/fraction threshold that activates truncation.

    Uses the same `ContextSize` format as the summarization trigger.

    If `None`, truncation is disabled.
    """

    keep: ContextSize
    """How many recent messages, tokens, or fraction of context to leave untouched."""

    max_length: int
    """Character limit per argument value before it is clipped."""

    truncation_text: str
    """Replacement suffix appended after the first 20 characters of a truncated argument."""


class SummarizationState(AgentState):
    """State for the summarization middleware.

    Extends AgentState with a private field for tracking summarization events.
    """

    _summarization_event: Annotated[NotRequired[SummarizationEvent | None], PrivateStateAttr]
    """Private field storing the most recent summarization event."""

    _summarization_session_id: Annotated[NotRequired[str | None], PrivateStateAttr]
    """Private, internally generated id naming the offload history file.

    Scoped per graph invocation so parallel sub-agents do not share one history file.
    """

    _summarization_requested: Annotated[NotRequired[CompactionPrompt | None], PrivateStateAttr]
    """Private field a host sets to ask for compaction on the next model call."""


class SummarizationDefaults(TypedDict):
    """Default settings computed from model profile."""

    trigger: ContextSize
    """Conversation size threshold that activates summarization."""

    keep: ContextSize
    """How much recent conversation context to leave untouched."""

    truncate_args_settings: TruncateArgsSettings
    """Settings for shortening large older tool-call arguments before summarization."""


def _token_counter_accepts_tools(counter: TokenCounter) -> bool | None:
    """Determine whether `counter` accepts a `tools` keyword argument.

    The `TokenCounter` contract only requires accepting messages, but the
    default counter (and most modern ones) also accept `tools=` so tool schemas
    contribute to the count. Rather than probe by calling and catching
    `TypeError` — which cannot distinguish a signature that rejects `tools`
    from a genuine `TypeError` raised inside the counter's body — the signature
    is inspected directly.

    Args:
        counter: The token-counting callable to inspect.

    Returns:
        `True` if the signature declares a `tools` parameter or accepts
            arbitrary keyword arguments (`**kwargs`), `False` if it clearly does
            not, or `None` when the signature cannot be introspected (some C-level
            callables expose no signature), signaling that callers should fall back
            to probing.
    """
    try:
        parameters = inspect.signature(counter).parameters
    except (TypeError, ValueError):
        return None
    for param in parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "tools" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def compute_summarization_defaults(model: BaseChatModel) -> SummarizationDefaults:
    """Compute default summarization settings based on model profile.

    Args:
        model: A resolved chat model instance.

    Returns:
        Default settings for trigger, keep, and truncate_args_settings.
            If the model has a profile with `max_input_tokens`, uses
            fraction-based settings. Otherwise, uses fixed token/message counts.
    """
    has_profile = (
        model.profile is not None
        and isinstance(model.profile, dict)
        and "max_input_tokens" in model.profile
        and isinstance(model.profile["max_input_tokens"], int)
    )

    if has_profile:
        return {
            "trigger": ("fraction", 0.85),
            "keep": ("fraction", 0.10),
            "truncate_args_settings": {"trigger": None},
        }

    # Defaults for models without profile info are more conservative to avoid
    # overshooting context limits.
    return {
        "trigger": ("tokens", 170000),
        "keep": ("messages", 6),
        "truncate_args_settings": {"trigger": None},
    }


_OFFLOAD_FAILED_PLACEHOLDER = '<image error="failed_to_offload" />'
"""Text placeholder written when a media block cannot be offloaded.

Marks the spot so the saved history shows a block was present rather than
silently omitting it.
"""


def _is_data_url(url: str) -> bool:
    """Return whether `url` is an inline `data:` URL.

    Any `data:` URL is treated as inline media to offload, because the XML
    history renderer drops `data:` URL blocks entirely (only `http(s)`-style
    references survive). This covers both base64 (`data:<mime>;base64,<payload>`)
    and percent-encoded / plaintext (`data:<mime>,<payload>`, e.g. an inline SVG)
    forms; whether the payload actually decodes is left to `_decode_data_url`.
    """
    return url.startswith("data:")


def _extract_data_url(block: Any) -> str | None:  # noqa: ANN401
    """Return the embedded `data:` URL for an inline-media content block.

    Detects the three inline-data content-block shapes that appear across
    LangChain messages:

    1. A standard content block with an explicit `base64` field.
    2. A `data:` URL on the `url` field.
    3. An OpenAI-style `image_url` block whose `url` is a `data:` URL.

    Both base64 (`;base64,`) and percent-encoded / plaintext `data:` URLs are
    detected -- e.g. an inline SVG (`data:image/svg+xml,<svg .../>`) -- because
    the XML history renderer drops *any* inline `data:` URL, so all of them must
    be offloaded to a referenceable path rather than left inline.

    Shape 3 is defensive: `content_blocks` normalizes most `image_url` blocks
    (a base64 `data:` URL becomes shape 1; an `https` URL becomes a plain `url`
    image block), so this branch rarely fires for normalized input; it is kept
    for raw, un-normalized blocks.

    This is pure detection and never raises: it reports *whether* a block
    carries inline data, leaving decoding (which can fail) to `_decode_data_url`.

    Args:
        block: A single content block (usually a dict).

    Returns:
        The block's `data:` URL, or `None` if the block carries no inline data.
    """
    if not isinstance(block, dict):
        return None

    # 1. Standard content block with an explicit base64 field.
    raw_b64 = block.get("base64")
    if raw_b64:
        mime = block.get("mime_type") or "application/octet-stream"
        return f"data:{mime};base64,{raw_b64}"

    # 2. Top-level data: URL.
    url = block.get("url", "")
    if isinstance(url, str) and _is_data_url(url):
        return url

    # 3. OpenAI-style image_url with a data: URL.
    image_url = block.get("image_url")
    if isinstance(image_url, dict):
        inner = image_url.get("url", "")
        if isinstance(inner, str) and _is_data_url(inner):
            return inner

    return None


def _decode_data_url(data_url: str) -> tuple[bytes, str, str] | None:
    """Decode a `data:` URL to raw bytes, a file extension, and a MIME type.

    Handles both encodings a `data:` URL can use: a `;base64,` payload is
    base64-decoded, while a plain `data:<mime>,<payload>` payload is treated as
    percent-encoded text (e.g. an inline SVG).

    Args:
        data_url: A `data:<mime>[;base64],<payload>` URL.

    Returns:
        A `(raw_bytes, extension, mime_type)` tuple, or `None` if decoding fails
            (including a malformed URL with no `,` payload separator). A failure
            is logged here and, like an upload failure, surfaces as a
            failed-offload placeholder that counts toward the caller's aggregate
            warning -- it is never swallowed silently.
    """
    try:
        header, payload = data_url.split(",", 1)
        mime = header.split(":")[1].split(";")[0] if ":" in header else "application/octet-stream"
        ext = (mimetypes.guess_extension(mime) or ".bin").lstrip(".")
        is_base64 = "base64" in header.lower().split(";")
        raw = base64.b64decode(payload) if is_base64 else urllib.parse.unquote_to_bytes(payload)
    except Exception as e:  # noqa: BLE001
        logger.warning("Failed to decode data: content block (%s): %s", type(e).__name__, e)
        return None
    else:
        return raw, ext, mime


def _media_reference_block(path: str, mime: str) -> dict[str, Any]:
    """Build a content block referencing offloaded media by backend path.

    The block type is chosen so the XML history renderer serializes the
    reference: `image`, `audio`, and `video` map to their typed blocks, while
    any other MIME type falls back to a text block (the renderer has no generic
    file block and would otherwise drop it).

    Args:
        path: Backend path where the media was stored.
        mime: MIME type of the original media, used to pick the block type.

    Returns:
        A content block carrying the path reference.
    """
    major = mime.split("/", 1)[0]
    if major in {"image", "audio", "video"}:
        return {"type": major, "url": path}
    return {"type": "text", "text": f'<file url="{path}" />'}


def _rewrite_data_url_blocks(
    messages: list[AnyMessage],
    path_map: dict[str, str],
) -> tuple[list[AnyMessage], int]:
    """Rewrite inline `data:` URL blocks using uploaded media paths.

    Each inline-data block whose content hash appears in `path_map` becomes a
    typed media reference block. Blocks whose upload failed -- or whose payload
    could not be decoded -- become an `<image error="failed_to_offload" />` text
    placeholder so the saved history records that media was present rather than
    silently dropping it. Blocks without inline data pass through unchanged.

    Args:
        messages: Messages whose inline-data blocks should be rewritten.
        path_map: Mapping of `sha256[:16]` to backend paths for uploaded media.

    Returns:
        A `(messages, failed_block_count)` tuple. `messages` has inline-data
            blocks replaced (messages without inline data are returned without
            copying). `failed_block_count` is the number of blocks rewritten to a
            failed-offload placeholder -- covering both upload failures (key not
            in `path_map`) and decode failures -- so the caller can report how
            much media is unrecoverable.
    """
    rewritten: list[AnyMessage] = []
    failed_blocks = 0
    for msg in messages:
        new_blocks: list[Any] = []
        modified = False
        for block in msg.content_blocks:
            data_url = _extract_data_url(block)
            if data_url is None:
                new_blocks.append(block)
                continue
            modified = True
            decoded = _decode_data_url(data_url)
            if decoded is not None:
                raw, _ext, mime = decoded
                key = hashlib.sha256(raw).hexdigest()[:16]
                if key in path_map:
                    new_blocks.append(_media_reference_block(path_map[key], mime))
                    continue
            failed_blocks += 1
            new_blocks.append({"type": "text", "text": _OFFLOAD_FAILED_PLACEHOLDER})
        if modified:
            new_msg = msg.model_copy()
            new_msg.content = new_blocks
            rewritten.append(new_msg)
        else:
            rewritten.append(msg)
    return rewritten, failed_blocks


def _upload_response_error(responses: list[FileUploadResponse]) -> str | None:
    """Extract an error from a single-file batch upload result.

    Args:
        responses: Backend upload responses. `upload_files`/`aupload_files`
            are batch APIs that return one `FileUploadResponse` per input file
            in order. Image offloading passes exactly one file at a time, so the
            expected length is 1 and `responses[0]` maps to that file.

    Returns:
        The upload error, `"missing_upload_response"` if the backend returned
            no response, or `None` when the upload succeeded.
    """
    if not responses:
        return "missing_upload_response"
    error = responses[0].error
    if error is None:
        return None
    return str(error)


def _is_context_overflow(exc: Exception) -> bool:
    """Recognize context errors without retrying unrelated bad requests."""
    if isinstance(exc, ContextOverflowError):
        return True
    if getattr(exc, "status_code", None) not in {400, 413, 422}:
        return False
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "context_length_exceeded",
            "contextwindowexceedederror",
            "maximum context length",
            "exceeds the context window",
            "exceeds the available context size",
            "context window exceeded",
            "context limit exceeded",
            "input tokens exceed the configured limit",
            "prompt is too long",
        )
    )


def _bound_reasoning_types(message: AIMessage) -> frozenset[str]:
    """Return the block types in `message` that carry reasoning bound to earlier history.

    Only Claude binds reasoning this way. Bedrock messages count when their model
    is Claude, read from `model_name`, so other Bedrock models such as OpenAI's keep
    their reasoning. Messages tagged with any other provider keep theirs too
    (Gemini, for example, also uses `thinking` blocks). Untagged messages, such as
    those from integrations that do not set `model_provider`, are checked for the
    native block types only.
    """
    provider = message.response_metadata.get("model_provider")
    if provider is None:
        return _NATIVE_REASONING_BLOCK_TYPES
    model = str(message.response_metadata.get("model_name", "")).lower()
    if provider == "anthropic" or (provider in _BEDROCK_PROVIDERS and ("claude" in model or "anthropic" in model)):
        return _NATIVE_REASONING_BLOCK_TYPES | {"reasoning"}
    return frozenset()


def _resolve_cutoff_index(
    messages: list[AnyMessage],
    event: SummarizationEvent,
) -> int:
    """Return the event's cutoff index, by `cutoff_message_id` when it is still present.

    Args:
        messages: Full message list from state.
        event: A `_summarization_event` dict.

    Returns:
        The cutoff index in `messages`.
    """
    cutoff_id = event.get("cutoff_message_id")
    if cutoff_id:
        for index, message in enumerate(messages):
            if message.id == cutoff_id:
                return index
    return event["cutoff_index"]


def _cutoff_message_id(messages: list[AnyMessage], cutoff_index: int) -> str | None:
    """Return the id of the message at `cutoff_index`, or `None` if out of range."""
    if 0 <= cutoff_index < len(messages):
        return messages[cutoff_index].id
    return None


def _drop_bound_reasoning(message: AnyMessage) -> AnyMessage:
    """Return `message` without reasoning blocks bound to the conversation before it.

    Args:
        message: A message kept from before a summary.

    Returns:
        A copy of an AI message with those blocks removed, or `message` unchanged
            when it has none.
    """
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    bound = _bound_reasoning_types(message)
    content = [block for block in message.content if not (isinstance(block, dict) and block.get("type") in bound)]
    if len(content) == len(message.content):
        return message
    return message.model_copy(update={"content": content})


class _DeepAgentsSummarizationMiddleware(AgentMiddleware):
    """Summarization middleware with backend for conversation history offloading."""

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    state_schema = SummarizationState
    serialized_name: ClassVar[str] = "SummarizationMiddleware"
    """Preferred config-file reference for class-form exclusion export."""

    @property
    def name(self) -> str:
        """Report the public `SummarizationMiddleware` alias for string-form exclusion.

        The impl class is private (`_DeepAgentsSummarizationMiddleware`) but
        ships under the public `SummarizationMiddleware` name, so
        `excluded_middleware={"SummarizationMiddleware"}` targets this class.
        Subclasses fall back to `type(self).__name__` so user-authored
        extensions don't silently inherit the alias.
        """
        if type(self) is _DeepAgentsSummarizationMiddleware:
            return "SummarizationMiddleware"
        return type(self).__name__

    def __init__(
        self,
        model: str | BaseChatModel,
        *,
        backend: BackendProtocol,
        trigger: ContextSize | TriggerClause | list[ContextSize | TriggerClause] | None = None,
        keep: ContextSize = ("messages", _DEFAULT_MESSAGES_TO_KEEP),
        token_counter: TokenCounter = count_tokens_approximately,
        summary_prompt: str = DEEPAGENTS_DEFAULT_SUMMARY_PROMPT,
        trim_tokens_to_summarize: int | None = _DEFAULT_TRIM_TOKEN_LIMIT,
        truncate_args_settings: TruncateArgsSettings | None = None,
        summarizer: Summarizer | None = None,
        reuse_agent_prompt: bool = True,
        **deprecated_kwargs: Any,
    ) -> None:
        """Initialize summarization middleware with backend support.

        Args:
            model: The language model to use for generating summaries.
            backend: Backend instance for persisting conversation history.
            trigger: Threshold(s) that trigger summarization. A tuple is a single threshold,
                a dict combines thresholds with AND semantics, and a list combines items
                with OR semantics.
            keep: Context retention policy after summarization.

                Defaults to keeping last 20 messages.
            token_counter: Function to count tokens in messages.
            summary_prompt: Prompt template for generating summaries.
            trim_tokens_to_summarize: Token budget for the older history sent to the
                summarization model, measured by `token_counter`. Applied after
                setting aside the recent messages selected by `keep`.

                If the older history exceeds this budget, trim it to its most
                recent messages before summarizing. History excluded by this
                trimming is not summarized. This does not set the summarization
                trigger or limit the generated summary's length.

                For example, with `keep=("messages", 20)` and
                `trim_tokens_to_summarize=4000`, preserve the latest 20 messages
                and summarize up to 4,000 tokens from the end of the older
                history. The agent receives that summary followed by the
                preserved messages.

                Pass `None` to summarize all selected history without this
                trimming. Unlike `create_summarization_middleware`, which
                defaults to `None`, this constructor defaults to 4000.
            truncate_args_settings: Settings for truncating large tool arguments in old messages.

                Provide a [`TruncateArgsSettings`][deepagents.middleware.summarization.TruncateArgsSettings]
                dictionary to configure when and how to truncate tool arguments. If `None`,
                argument truncation is disabled.

                !!! example

                    ```python
                    # Truncate when 50 messages is reached, ignoring the last 20 messages
                    {"trigger": ("messages", 50), "keep": ("messages", 20), "max_length": 2000, "truncation_text": "...(truncated)"}

                    # Truncate when 50% of context window reached, ignoring messages in last 10% of window
                    {"trigger": ("fraction", 0.5), "keep": ("fraction", 0.1), "max_length": 2000, "truncation_text": "...(truncated)"}

            summarizer: Optional replacement for the summarization model call.

                Used for both automatic summarization and the
                `compact_conversation` tool. `model` is still used for its profile
                and token counting, but is not called to write summaries.

                Pass a model name or a `BaseChatModel` instance to summarize with
                a different chat model; it is prompted with `summary_prompt`. Pass
                a `Runnable` or function to generate the summary text another way;
                it receives the messages to summarize and `summary_prompt` is not
                used. See LangChain's `SummarizationMiddleware` for details.

                !!! example

                    ```python
                    from deepagents import create_deep_agent
                    from deepagents.backends import StateBackend
                    from deepagents.middleware.summarization import SummarizationMiddleware

                    backend = StateBackend()

                    # Manage gpt-6-sol's context window, summarize with gpt-6-luna
                    summarization = SummarizationMiddleware(
                        model="openai:gpt-6-sol",
                        backend=backend,
                        trigger=("fraction", 0.85),
                        keep=("fraction", 0.10),
                        summarizer="openai:gpt-6-luna",
                    )
                    agent = create_deep_agent(
                        model="openai:gpt-6-sol",
                        backend=backend,
                        middleware=[summarization],  # replaces the default
                    )
                    ```
            reuse_agent_prompt: Write automatic summaries as a continuation of the
                agent's own request, so provider prompt caching covers the history.

                The summary request goes through the agent's model-call handler with
                the same system prompt, tools, and messages, followed by the summary
                instructions. Inner middleware sees it, tagged with
                `lc_source: summarization` metadata. It falls back to the standalone
                summary when `summarizer` is set, the agent calls another model, the
                agent's request forces a `response_format` or `tool_choice`, the request
                would not fit, the call fails, or the reply is not plain text.
                Calls outside a model call, such as `compact_conversation`, always
                summarize standalone, and so do compactions requested through
                `SUMMARIZATION_REQUESTED_KEY` with `"standalone"`.

        Raises:
            TypeError: If the removed `history_path_prefix` argument is provided.

        Example:
            ```python
            from deepagents.middleware.summarization import SummarizationMiddleware
            from deepagents.backends import StateBackend

            middleware = SummarizationMiddleware(
                model="gpt-5.5",
                backend=StateBackend(),
                trigger=("tokens", 100000),
                keep=("messages", 20),
            )
            ```
        """
        if "history_path_prefix" in deprecated_kwargs:
            msg = "`history_path_prefix` was removed in deepagents 0.7. Configure `CompositeBackend.artifacts_root` instead."
            raise TypeError(msg)

        # Initialize langchain helper for core summarization logic
        self._lc_helper = LCSummarizationMiddleware(
            model=model,
            trigger=trigger,
            keep=keep,
            token_counter=token_counter,
            summary_prompt=summary_prompt,
            trim_tokens_to_summarize=trim_tokens_to_summarize,
            summarizer=summarizer,
            **deprecated_kwargs,
        )

        self._reuse_agent_prompt = reuse_agent_prompt and summarizer is None

        # Whether the configured token counter accepts a `tools` kwarg. Resolved
        # once here (the counter is fixed after construction) so the per-call
        # token count never pays signature-introspection cost. `None` means the
        # signature could not be introspected, so `_count_tokens` probes instead.
        self._counter_accepts_tools = _token_counter_accepts_tools(self.token_counter)

        # Deep Agents specific attributes
        self._backend = backend

        artifacts_root = backend.artifacts_root if isinstance(backend, CompositeBackend) else "/"
        _root = artifacts_root.rstrip("/")
        self._history_path_prefix = f"{_root}/conversation_history"
        self._large_tool_results_prefix = f"{_root}/large_tool_results"

        self._media_prefix = f"{self._history_path_prefix}/media"

        # Parse truncate_args_settings
        if truncate_args_settings is None:
            self._truncate_args_trigger = None
            self._truncate_args_keep: ContextSize = ("messages", 20)
            self._max_arg_length = 2000
            self._truncation_text = "...(argument truncated)"
        else:
            self._truncate_args_trigger = truncate_args_settings.get("trigger")
            self._truncate_args_keep = truncate_args_settings.get("keep", ("messages", 20))
            self._max_arg_length = truncate_args_settings.get("max_length", 2000)
            self._truncation_text = truncate_args_settings.get("truncation_text", "...(argument truncated)")

    # Delegated properties and methods from langchain helper
    @property
    def model(self) -> BaseChatModel:
        """The language model used for generating summaries."""
        return self._lc_helper.model

    @property
    def token_counter(self) -> TokenCounter:
        """Function to count tokens in messages."""
        return self._lc_helper.token_counter

    def _get_profile_limits(self) -> int | None:
        """Retrieve max input token limit from the model profile."""
        return self._lc_helper._get_profile_limits()

    def _should_summarize(self, messages: list[AnyMessage], total_tokens: int) -> bool:
        """Determine whether summarization should run for the current token usage."""
        return self._lc_helper._should_summarize(messages, total_tokens)

    def _determine_cutoff_index(self, messages: list[AnyMessage]) -> int:
        """Choose cutoff index respecting retention configuration."""
        return self._lc_helper._determine_cutoff_index(messages)

    def _partition_messages(
        self,
        conversation_messages: list[AnyMessage],
        cutoff_index: int,
    ) -> tuple[list[AnyMessage], list[AnyMessage]]:
        """Partition messages into those to summarize and those to preserve."""
        return self._lc_helper._partition_messages(conversation_messages, cutoff_index)

    def _create_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        """Generate summary for the given messages."""
        if (call := self._agent_prompt_summary_call()) is not None:
            request, handler = call
            try:
                with _summary_call_config():
                    summary = _summary_text(handler(request), _reply_limit(request))
            except GraphBubbleUp:
                raise
            except Exception:  # noqa: BLE001  # the standalone summary below is the fallback
                logger.warning(_AGENT_PROMPT_SUMMARY_FAILED, exc_info=True)
                summary = None
            if summary:
                return summary
        return self._lc_helper._create_summary(messages_to_summarize)

    async def _acreate_summary(self, messages_to_summarize: list[AnyMessage]) -> str:
        """Generate summary for the given messages (async)."""
        if (call := self._agent_prompt_summary_call()) is not None:
            request, handler = call
            try:
                with _summary_call_config():
                    summary = _summary_text(await handler(request), _reply_limit(request))
            except GraphBubbleUp:
                raise
            except Exception:  # noqa: BLE001  # the standalone summary below is the fallback
                logger.warning(_AGENT_PROMPT_SUMMARY_FAILED, exc_info=True)
                summary = None
            if summary:
                return summary
        return await self._lc_helper._acreate_summary(messages_to_summarize)

    @contextmanager
    def _sharing_agent_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Any],
        *,
        overflowed: bool,
        standalone: bool,
    ) -> Generator[None]:
        """Expose the agent's request to the summary call made while compacting it."""
        if not self._reuse_agent_prompt or overflowed or standalone:
            yield
            return
        token = _AGENT_CALL.set((request, handler))
        try:
            yield
        finally:
            _AGENT_CALL.reset(token)

    def _as_previously_sent(self, request: ModelRequest) -> ModelRequest:
        """Return the request with its history as the previous model call sent it.

        Argument truncation is recomputed on every call, and which messages count as
        old moves as the conversation grows. The messages truncated for this call can
        therefore differ from the ones the provider cached. Truncating only what the
        previous call saw, with that call's token count, reproduces its request, and
        the messages added since follow unchanged.

        Args:
            request: The model request, with messages not yet truncated.

        Returns:
            The request to continue with the summary instructions.
        """
        messages = request.messages
        last_reply = next((index for index in range(len(messages) - 1, -1, -1) if isinstance(messages[index], AIMessage)), None)
        if last_reply is None:
            return request
        earlier = messages[:last_reply]
        sent, _ = self._truncate_args(earlier, self._count_tokens(earlier, request.system_message, request.tools))
        return request.override(messages=[*sent, *messages[last_reply:]])

    def _agent_prompt_summary_call(self) -> tuple[ModelRequest, Callable[[ModelRequest], Any]] | None:
        """Return the summary request that continues the agent's prompt, if it can be sent."""
        if (call := _AGENT_CALL.get()) is None:
            return None
        request, handler = call
        if not request.messages or not _same_model(request.model, self.model) or _constrains_reply(request):
            return None
        request = self._as_previously_sent(request)
        instructions = _AGENT_PROMPT_SUMMARY_PREFIX + self._lc_helper.summary_prompt.format(messages="Every message above this one.")
        summary_request = request.override(messages=[*request.messages, HumanMessage(content=instructions)])
        tokens = self._count_tokens(summary_request.messages, summary_request.system_message, summary_request.tools)
        summary_request = self._with_fitting_reply_limit(summary_request, tokens)
        if summary_request is None or self._over_budget(summary_request, tokens):
            return None
        return summary_request, handler

    @staticmethod
    def _with_fitting_reply_limit(request: ModelRequest, tokens: int) -> ModelRequest | None:
        """Lower the summary request's reply limits to the room its input leaves.

        A model's default reply limit can reserve so much of the window that every
        request large enough to compact is over budget. A summary needs far less, so
        limits above the remaining room are lowered to it. A limit that already fits
        is kept. A reasoning budget is spent from the same limit, so it is added to
        the room the reply needs.

        Args:
            request: The summary request.
            tokens: Its input token count.

        Returns:
            The request to send, or `None` when a limit must be lowered and fewer than
                `_SUMMARY_REPLY_FLOOR` tokens remain for the reply after any reasoning
                budget. A request with no limit to lower is returned as it is.
        """
        profile = request.model.profile
        limit = profile.get("max_input_tokens") if isinstance(profile, dict) else None
        if not isinstance(limit, int) or isinstance(limit, bool):
            return request
        room = int(limit * _INPUT_HEADROOM) - tokens
        settings = dict(request.model_settings)
        lowered = {}
        for key in _OUTPUT_LIMIT_KEYS:
            value = settings.get(key, getattr(request.model, key, None))
            if isinstance(value, int) and not isinstance(value, bool) and value > room:
                lowered[key] = room
        if not lowered:
            return request
        thinking = settings.get("thinking", getattr(request.model, "thinking", None))
        reasoning = thinking.get("budget_tokens") if isinstance(thinking, dict) else None
        if not isinstance(reasoning, int) or isinstance(reasoning, bool):
            reasoning = 0
        if room < _SUMMARY_REPLY_FLOOR + reasoning:
            return None
        return request.override(model_settings={**settings, **lowered})

    def _resolve_session_id(self, state: Mapping[str, Any]) -> tuple[str, bool]:
        """Resolve the history-file id and whether this call created it.

        Reuses a previously persisted `_summarization_session_id` so history
        appends to one file across turns; otherwise generates a fresh id, which
        the caller persists in the state update so later turns reuse it.

        A created id has no file yet, so the first offload writes it directly.

        The id is internal and scoped per graph invocation, so each invocation
        -- including each sub-agent -- gets its own history file.

        Args:
            state: The agent state to read the persisted id from.

        Returns:
            The session id (e.g. `'session_<uuid4 hex>'`) and whether it was
            created on this call.
        """
        existing = state.get(SUMMARIZATION_SESSION_ID_KEY)
        if isinstance(existing, str) and existing:
            return existing, False
        # Full uuid4 entropy: history filenames must not collide across
        # independent sessions sharing a backend, or their evicted history mixes.
        return f"session_{uuid.uuid4().hex}", True

    def _get_session_id(self, state: Mapping[str, Any]) -> str:
        """Return the session id naming the offload history file.

        Args:
            state: The agent state to read the persisted id from.

        Returns:
            A session id (e.g. `'session_<uuid4 hex>'`).
        """
        session_id, _created = self._resolve_session_id(state)
        return session_id

    def _get_history_path(self, session_id: str) -> str:
        """Generate path for storing conversation history.

        Returns a single file per session id that gets appended to over time.

        Args:
            session_id: An id from `_get_session_id`.

        Returns:
            Path string like `'/conversation_history/{session_id}.md'`
        """
        return f"{self._history_path_prefix}/{session_id}.md"

    def _is_summary_message(self, msg: AnyMessage) -> bool:
        """Check if a message is a previous summarization message.

        Summary messages are `HumanMessage` objects with `lc_source='summarization'` in
        `additional_kwargs`. These should be filtered from offloads to avoid redundant
        storage during chained summarization.

        Args:
            msg: Message to check.

        Returns:
            Whether this is a summary `HumanMessage` from a previous summarization.
        """
        if not isinstance(msg, HumanMessage):
            return False
        return msg.additional_kwargs.get("lc_source") == "summarization"

    def _filter_summary_messages(self, messages: list[AnyMessage]) -> list[AnyMessage]:
        """Filter out previous summary messages from a message list.

        When chained summarization occurs, we don't want to re-offload the previous
        summary `HumanMessage` since the original messages are already stored in the
        backend.

        Args:
            messages: List of messages to filter.

        Returns:
            Messages without previous summary `HumanMessage` objects.
        """
        return [msg for msg in messages if not self._is_summary_message(msg)]

    def _build_new_messages_with_path(self, summary: str, file_path: str | None) -> list[AnyMessage]:
        """Build the summary message with optional file path reference.

        Args:
            summary: The generated summary text.
            file_path: Path where conversation history was stored, or `None`.

                Optional since offloading may fail.

        Returns:
            List containing the summary `HumanMessage`.
        """
        if file_path is not None:
            content = f"""\
You are in the middle of a conversation that has been summarized.

The full conversation history has been saved to {file_path} should you need to refer back to it for details.

A condensed summary follows:

<summary>
{summary}
</summary>"""
        else:
            content = f"Here is a summary of the conversation to date:\n\n{summary}"

        return [add_notification_metadata(HumanMessage(content=content), source="summarization")]

    def _get_effective_messages(self, request: ModelRequest) -> list[AnyMessage]:
        """Generate effective messages for model call based on summarization event.

        Delegates to `_apply_event_to_messages` so the defensive checks
        (malformed event, out-of-bounds cutoff) are shared with the compact
        tool path.

        Args:
            request: The model request with messages from state.

        Returns:
            The effective message list to use for the model call.
        """
        event = request.state.get(SUMMARIZATION_EVENT_KEY)
        return self._apply_event_to_messages(request.messages, event)

    @staticmethod
    def _apply_event_to_messages(
        messages: list[AnyMessage],
        event: SummarizationEvent | None,
    ) -> list[AnyMessage]:
        """Reconstruct effective messages from raw state messages and a summarization event.

        When a prior summarization event exists, the effective conversation is
        the summary message followed by all messages from `cutoff_index` onward.
        Messages kept from before the summary lose their bound reasoning blocks
        (see `SummarizationEvent.created_at_index`).

        Args:
            messages: Full message list from state.
            event: The `_summarization_event` dict, or `None`.

        Returns:
            The effective message list the model would see.
        """
        if event is None:
            return list(messages)

        try:
            summary_msg = event["summary_message"]
            stored_cutoff = event["cutoff_index"]
        except (KeyError, TypeError) as exc:
            logger.warning("Malformed _summarization_event (missing keys): %s", exc)
            return list(messages)
        cutoff_idx = _resolve_cutoff_index(messages, event)

        if cutoff_idx > len(messages):
            logger.warning(
                "Summarization cutoff_index %d exceeds message count %d; remaining slice will be empty",
                cutoff_idx,
                len(messages),
            )
            return [summary_msg]

        kept_from = event.get("created_at_index")
        if not isinstance(kept_from, int):
            kept_from = cutoff_idx
        elif isinstance(stored_cutoff, int):
            kept_from += cutoff_idx - stored_cutoff
        result: list[AnyMessage] = [summary_msg]
        for index, message in enumerate(messages[cutoff_idx:], start=cutoff_idx):
            result.append(_drop_bound_reasoning(message) if index < kept_from else message)
        return result

    @staticmethod
    def _compute_state_cutoff(
        event: SummarizationEvent | None,
        effective_cutoff: int,
        messages: list[AnyMessage] | None = None,
    ) -> int:
        """Translate an effective-list cutoff index to an absolute state index.

        When a prior summarization event exists, the effective message list
        starts with the summary message at index 0. The -1 accounts for the
        summary message at effective index 0, which does not correspond to a
        real state message -- the effective cutoff already counts it, so we
        subtract 1 to avoid double-counting.

        Args:
            event: The prior `_summarization_event`, or `None`.
            effective_cutoff: Cutoff index within the effective message list.
            messages: Full message list from state, or `None` to use the stored index.

        Returns:
            The absolute cutoff index for the state.
        """
        if event is None:
            return effective_cutoff
        prior_cutoff = event.get("cutoff_index")
        if not isinstance(prior_cutoff, int):
            logger.warning("Malformed _summarization_event: missing cutoff_index")
            return effective_cutoff
        if messages is not None:
            prior_cutoff = _resolve_cutoff_index(messages, event)
        return prior_cutoff + effective_cutoff - 1

    def _should_truncate_args(self, messages: list[AnyMessage], total_tokens: int) -> bool:
        """Check if argument truncation should be triggered.

        Args:
            messages: Current message history.
            total_tokens: Total token count of messages.

        Returns:
            True if truncation should occur, False otherwise.
        """
        if self._truncate_args_trigger is None:
            return False

        trigger_type, trigger_value = self._truncate_args_trigger

        if trigger_type == "messages":
            return len(messages) >= trigger_value
        if trigger_type == "tokens":
            return total_tokens >= trigger_value
        if trigger_type == "fraction":
            max_input_tokens = self._get_profile_limits()
            if max_input_tokens is None:
                return False
            threshold = int(max_input_tokens * trigger_value)
            if threshold <= 0:
                threshold = 1
            return total_tokens >= threshold

        return False

    def _determine_truncate_cutoff_index(self, messages: list[AnyMessage]) -> int:  # noqa: PLR0911
        """Determine the cutoff index for argument truncation based on keep policy.

        Messages at index >= cutoff should be preserved without truncation.
        Messages at index < cutoff can have their tool args truncated.

        Args:
            messages: Current message history.

        Returns:
            Index where truncation cutoff occurs. Messages before this index
            should have args truncated, messages at/after should be preserved.
        """
        keep_type, keep_value = self._truncate_args_keep

        if keep_type == "messages":
            # Keep the most recent N messages
            if len(messages) <= keep_value:
                return len(messages)  # All messages are recent
            return int(len(messages) - keep_value)

        if keep_type in {"tokens", "fraction"}:
            # Calculate target token count
            if keep_type == "fraction":
                max_input_tokens = self._get_profile_limits()
                if max_input_tokens is None:
                    # Fallback to message count if profile not available
                    messages_to_keep = 20
                    if len(messages) <= messages_to_keep:
                        return len(messages)
                    return len(messages) - messages_to_keep
                target_token_count = int(max_input_tokens * keep_value)
            else:
                target_token_count = int(keep_value)

            if target_token_count <= 0:
                target_token_count = 1

            # Keep recent messages up to token limit
            tokens_kept = 0
            for i in range(len(messages) - 1, -1, -1):
                msg_tokens = self._lc_helper._partial_token_counter([messages[i]])
                if tokens_kept + msg_tokens > target_token_count:
                    return i + 1
                tokens_kept += msg_tokens
            return 0  # All messages are within token limit

        return len(messages)

    def _truncate_tool_call(self, tool_call: ToolCall) -> ToolCall:
        """Truncate large arguments in a single tool call.

        Args:
            tool_call: The tool call dictionary to truncate.

        Returns:
            A copy of the tool call with large arguments truncated.
        """
        args = tool_call.get("args", {})

        truncated_args = {}
        modified = False

        for key, value in args.items():
            if isinstance(value, str) and len(value) > self._max_arg_length:
                truncated_args[key] = value[:20] + self._truncation_text
                modified = True
            else:
                truncated_args[key] = value

        if modified:
            return {
                **tool_call,
                "args": truncated_args,
            }
        return tool_call

    def _count_tokens(
        self,
        messages: list[AnyMessage],
        system_message: SystemMessage | None,
        tools: list[BaseTool | dict[str, Any]] | None,
    ) -> int:
        """Count tokens for messages plus optional system message and tools.

        Args:
            messages: Messages to count.
            system_message: Optional system message prepended before counting.
            tools: Optional tools whose schemas contribute to the count.

        Returns:
            Total token count. Counts without `tools` when the configured
                `token_counter` does not accept a `tools` keyword. When the
                counter's signature is introspectable, a `TypeError` raised
                inside the counter's own body is never masked — it propagates so
                a broken counter is not hidden behind a silently wrong count.
                Counters whose signature cannot be introspected are probed
                instead, and only there does a `TypeError` fall back to counting
                without `tools`.
        """
        counted_messages = [system_message, *messages] if system_message is not None else messages
        if self._counter_accepts_tools is True:
            # `tools=` is absent from the `TokenCounter` protocol but accepted
            # here: the signature check above confirmed the counter takes it.
            return self.token_counter(counted_messages, tools=tools)  # ty: ignore[unknown-argument]
        if self._counter_accepts_tools is False:
            return self.token_counter(counted_messages)
        # Signature could not be introspected; probe defensively. This is the
        # only path that swallows a `TypeError`, and only for counters whose
        # signature is opaque (some C-level callables expose no signature).
        try:
            # `tools=` is outside the `TokenCounter` protocol; the probe verifies
            # acceptance at runtime, falling back below if it is rejected.
            return self.token_counter(counted_messages, tools=tools)  # ty: ignore[unknown-argument]
        except TypeError:
            return self.token_counter(counted_messages)

    def _truncate_args(
        self,
        messages: list[AnyMessage],
        total_tokens: int,
    ) -> tuple[list[AnyMessage], bool]:
        """Truncate large tool call arguments in old messages.

        Args:
            messages: Messages to potentially truncate.
            total_tokens: Precomputed token count for `messages` (plus system
                message and tools). Counting tools is expensive (schema
                conversion per tool), so the caller counts once and shares the
                result across the truncation and summarization checks.

        Returns:
            Tuple of (truncated_messages, modified). If modified is False,
            truncated_messages is the same as input messages.
        """
        if not self._should_truncate_args(messages, total_tokens):
            return messages, False

        cutoff_index = self._determine_truncate_cutoff_index(messages)
        if cutoff_index >= len(messages):
            return messages, False

        # Process messages before the cutoff
        truncated_messages = []
        modified = False

        for i, msg in enumerate(messages):
            if i < cutoff_index and isinstance(msg, AIMessage) and msg.tool_calls:
                # Check if this AIMessage has tool calls we need to truncate
                truncated_tool_calls = []
                msg_modified = False

                for tool_call in msg.tool_calls:
                    if tool_call["name"] in {"write_file", "edit_file"}:
                        truncated_call = self._truncate_tool_call(tool_call)
                        if truncated_call != tool_call:
                            msg_modified = True
                        truncated_tool_calls.append(truncated_call)
                    else:
                        truncated_tool_calls.append(tool_call)

                if msg_modified:
                    # Create a new AIMessage with truncated tool calls
                    truncated_msg = msg.model_copy()
                    truncated_msg.tool_calls = truncated_tool_calls
                    truncated_messages.append(truncated_msg)
                    modified = True
                else:
                    truncated_messages.append(msg)
            else:
                truncated_messages.append(msg)

        return truncated_messages, modified

    def _offload_inline_media(
        self,
        backend: BackendProtocol,
        messages: list[AnyMessage],
    ) -> tuple[list[AnyMessage], int]:
        """Decode inline `data:` media blocks to files and replace them with path references.

        Covers any inline `data:` URL (base64 or percent-encoded/plaintext), not
        just base64, because the XML history renderer drops every inline `data:`
        URL. The caller uploads media before both `_offload_to_backend` and
        `_create_summary`, so both paths receive messages with inline data
        replaced by path references (or error placeholders when an upload fails).
        The archive keeps addressable `<image url="..." />` references, and the
        summary prompt does not receive raw media bytes.

        Each unique media file is uploaded once to
        `{artifacts_root}/conversation_history/media/{sha256[:16]}.{ext}` (the
        prefix follows the backend's `artifacts_root`, defaulting to `/`).
        Identical media across messages are deduped by content hash.

        Failures are tracked per block. A block whose upload failed -- or whose
        payload could not be decoded -- is replaced with an
        `<image error="failed_to_offload" />` text placeholder; a successfully
        uploaded block is rewritten to a typed media reference block. The caller
        receives the count of failed blocks so it can warn that those media are
        unrecoverable.

        Args:
            backend: Backend to write media files to.
            messages: Messages to process.

        Returns:
            A `(messages, failed_block_count)` tuple. `messages` has base64
                blocks replaced by path-reference media blocks or error
                placeholders; messages without base64 content are returned
                unchanged. `failed_block_count` is the number of media blocks
                that became failed-offload placeholders.
        """
        path_map: dict[str, str] = {}  # key -> backend path (successfully uploaded)
        failed_keys: set[str] = set()  # keys whose upload failed
        saw_inline_media = False

        # First pass: upload each unique media file individually for per-block failure tracking.
        for msg in messages:
            for block in msg.content_blocks:
                data_url = _extract_data_url(block)
                if data_url is None:
                    continue
                saw_inline_media = True
                decoded = _decode_data_url(data_url)
                if decoded is None:
                    continue  # undecodable; rewrite emits a failed-offload placeholder
                raw, ext, _mime = decoded
                key = hashlib.sha256(raw).hexdigest()[:16]
                if key in path_map or key in failed_keys:
                    continue
                img_path = f"{self._media_prefix}/{key}.{ext}"
                try:
                    responses = backend.upload_files([(img_path, raw)])
                    if error := _upload_response_error(responses):
                        logger.warning(
                            "Failed to upload media %s to backend: %s",
                            img_path,
                            error,
                        )
                        failed_keys.add(key)
                        continue
                    path_map[key] = img_path
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "Failed to upload media %s to backend: %s: %s",
                        img_path,
                        type(e).__name__,
                        e,
                    )
                    failed_keys.add(key)

        if not saw_inline_media:
            return messages, 0  # no inline media present; return originals unchanged

        return _rewrite_data_url_blocks(messages, path_map)

    async def _aoffload_inline_media(
        self,
        backend: BackendProtocol,
        messages: list[AnyMessage],
    ) -> tuple[list[AnyMessage], int]:
        """Async twin of `_offload_inline_media` using `aupload_files`.

        See `_offload_inline_media` for full documentation, including the
        `(messages, failed_block_count)` return contract.
        """
        path_map: dict[str, str] = {}
        failed_keys: set[str] = set()
        saw_inline_media = False

        for msg in messages:
            for block in msg.content_blocks:
                data_url = _extract_data_url(block)
                if data_url is None:
                    continue
                saw_inline_media = True
                decoded = _decode_data_url(data_url)
                if decoded is None:
                    continue  # undecodable; rewrite emits a failed-offload placeholder
                raw, ext, _mime = decoded
                key = hashlib.sha256(raw).hexdigest()[:16]
                if key in path_map or key in failed_keys:
                    continue
                img_path = f"{self._media_prefix}/{key}.{ext}"
                try:
                    responses = await backend.aupload_files([(img_path, raw)])
                    if error := _upload_response_error(responses):
                        logger.warning(
                            "Failed to upload media %s to backend: %s",
                            img_path,
                            error,
                        )
                        failed_keys.add(key)
                        continue
                    path_map[key] = img_path
                except Exception as e:  # noqa: BLE001
                    logger.warning(
                        "Failed to upload media %s to backend: %s: %s",
                        img_path,
                        type(e).__name__,
                        e,
                    )
                    failed_keys.add(key)

        if not saw_inline_media:
            return messages, 0

        return _rewrite_data_url_blocks(messages, path_map)

    def _offload_to_backend(
        self,
        backend: BackendProtocol,
        messages: list[AnyMessage],
        session_id: str,
        *,
        create: bool = False,
    ) -> str | None:
        """Persist messages to backend before summarization.

        Appends evicted messages to a single markdown file per session. Each
        summarization event adds a new section with a timestamp header.

        Previous summary messages are filtered out to avoid redundant storage during
        chained summarization events.

        A `None` return is non-fatal; callers may proceed without the
        offloaded history.

        Args:
            backend: Backend to write to.
            messages: Messages being summarized.
            session_id: Id naming the history file.
            create: When `True`, the history file does not exist yet, so skip
                the read and write it directly.

        Returns:
            The file path where history was offloaded, or `None` on failure.
        """
        path = self._get_history_path(session_id)

        # Filter out previous summary messages to avoid redundant storage.
        # Base64 images are already converted to path references by the caller.
        filtered_messages = self._filter_summary_messages(messages)

        timestamp = datetime.now(UTC).isoformat()
        new_section = f"## Summarized at {timestamp}\n\n{get_buffer_string(filtered_messages, format='xml')}\n\n"

        # Read existing content (if any) and append.
        # Note: We use download_files() instead of read() because read() returns
        # line-numbered content (for LLM consumption), but edit() expects raw content.
        existing_content = ""
        if not create:
            try:
                responses = backend.download_files([path])
                if responses and responses[0].content is not None and responses[0].error is None:
                    existing_content = responses[0].content.decode("utf-8")
            except Exception as e:  # noqa: BLE001
                # File likely doesn't exist yet, but log for observability
                logger.debug(
                    "Exception reading existing history from %s (treating as new file): %s: %s",
                    path,
                    type(e).__name__,
                    e,
                )

        combined_content = existing_content + new_section

        try:
            result = backend.edit(path, existing_content, combined_content) if existing_content else backend.write(path, combined_content)
            if result is None or result.error:
                error_msg = result.error if result else "backend returned None"
                logger.warning(
                    "Failed to offload conversation history to %s (%d messages): %s",
                    path,
                    len(filtered_messages),
                    error_msg,
                )
                return None
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Exception offloading conversation history to %s (%d messages): %s: %s",
                path,
                len(filtered_messages),
                type(e).__name__,
                e,
            )
            return None
        else:
            logger.debug("Offloaded %d messages to %s", len(filtered_messages), path)
            return path

    async def _aoffload_to_backend(
        self,
        backend: BackendProtocol,
        messages: list[AnyMessage],
        session_id: str,
        *,
        create: bool = False,
    ) -> str | None:
        """Persist messages to backend before summarization (async).

        Appends evicted messages to a single markdown file per session. Each
        summarization event adds a new section with a timestamp header.

        Previous summary messages are filtered out to avoid redundant storage during
        chained summarization events.

        A `None` return is non-fatal; callers may proceed without the
        offloaded history.

        Args:
            backend: Backend to write to.
            messages: Messages being summarized.
            session_id: Id naming the history file.
            create: When `True`, the history file does not exist yet, so skip
                the read and write it directly.

        Returns:
            The file path where history was offloaded, or `None` on failure.
        """
        path = self._get_history_path(session_id)

        # Filter out previous summary messages to avoid redundant storage.
        # Base64 images are already converted to path references by the caller.
        filtered_messages = self._filter_summary_messages(messages)

        timestamp = datetime.now(UTC).isoformat()
        new_section = f"## Summarized at {timestamp}\n\n{get_buffer_string(filtered_messages, format='xml')}\n\n"

        # Read existing content (if any) and append.
        # Note: We use adownload_files() instead of aread() because read() returns
        # line-numbered content (for LLM consumption), but edit() expects raw content.
        existing_content = ""
        if not create:
            try:
                responses = await backend.adownload_files([path])
                if responses and responses[0].content is not None and responses[0].error is None:
                    existing_content = responses[0].content.decode("utf-8")
            except Exception as e:  # noqa: BLE001
                # File likely doesn't exist yet, but log for observability
                logger.debug(
                    "Exception reading existing history from %s (treating as new file): %s: %s",
                    path,
                    type(e).__name__,
                    e,
                )

        combined_content = existing_content + new_section

        try:
            result = (
                await backend.aedit(path, existing_content, combined_content) if existing_content else await backend.awrite(path, combined_content)
            )
            if result is None or result.error:
                error_msg = result.error if result else "backend returned None"
                logger.warning(
                    "Failed to offload conversation history to %s (%d messages): %s",
                    path,
                    len(filtered_messages),
                    error_msg,
                )
                return None
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Exception offloading conversation history to %s (%d messages): %s: %s",
                path,
                len(filtered_messages),
                type(e).__name__,
                e,
            )
            return None
        else:
            logger.debug("Offloaded %d messages to %s", len(filtered_messages), path)
            return path

    @staticmethod
    def _with_compaction(
        response: ModelResponse,
        event: SummarizationEvent,
        session_id: str,
        tail: list[AnyMessage],
        *,
        requested: bool,
    ) -> ExtendedModelResponse:
        """Return the response with the state update that records a compaction."""
        update: dict[str, Any] = {SUMMARIZATION_EVENT_KEY: event, SUMMARIZATION_SESSION_ID_KEY: session_id}
        if tail:
            update["messages"] = list(tail)
        if requested:
            update[SUMMARIZATION_REQUESTED_KEY] = None
        return ExtendedModelResponse(model_response=response, command=Command(update=update))

    @staticmethod
    def _with_replacements(
        response: ModelResponse, replacements: list[AnyMessage], *, requested: bool = False
    ) -> ModelResponse | ExtendedModelResponse:
        update: dict[str, Any] = {}
        if replacements:
            update["messages"] = replacements
        if requested:
            update[SUMMARIZATION_REQUESTED_KEY] = None
        if update:
            return ExtendedModelResponse(model_response=response, command=Command(update=update))
        return response

    @staticmethod
    def _raise_recovery_exhausted(error: Exception) -> Never:
        """Expose a terminal model error instead of another retryable HTTP response."""
        msg = "Model input still does not fit after recovery; reduce input, tools, or configured output tokens."
        raise ContextOverflowError(msg) from error

    def _input_budget(self, request: ModelRequest) -> int | None:
        """Reserve configured output and 5% headroom from the advertised input limit.

        When the configured output is at least the whole budget, such as a
        provider default that sets `max_tokens` to a model's full window, the
        reservation is capped at a quarter of the limit instead of leaving no
        room for input at all.
        """
        profile = request.model.profile
        limit = profile.get("max_input_tokens") if isinstance(profile, dict) else None
        if not isinstance(limit, int) or isinstance(limit, bool):
            return None
        output = 0
        for key in _OUTPUT_LIMIT_KEYS:
            value = request.model_settings.get(key, getattr(request.model, key, None))
            if isinstance(value, int) and not isinstance(value, bool):
                output = max(output, value)
        headroom = int(limit * _INPUT_HEADROOM)
        reserved = output if output < headroom else min(output, limit // _OUTPUT_RESERVE_CAP_DIVISOR)
        return max(0, headroom - reserved)

    def _over_budget(self, request: ModelRequest, total_tokens: int | None = None) -> bool:
        budget = self._input_budget(request)
        if budget is None:
            return False
        count = total_tokens if total_tokens is not None else self._count_tokens(request.messages, request.system_message, request.tools)
        return count > budget

    def _check_reduction(self, original: ModelRequest, reduced: ModelRequest, error: Exception | None) -> None:
        """Never resend an unchanged rejected request or a known oversized request."""
        count = self._count_tokens(reduced.messages, reduced.system_message, reduced.tools)
        if error is not None and count >= self._count_tokens(original.messages, original.system_message, original.tools):
            self._raise_recovery_exhausted(error)
        budget = self._input_budget(reduced)
        if budget is not None and count > budget:
            msg = "Context remains above the input budget after compaction; reduce input, tools, or configured output tokens."
            raise ContextOverflowError(msg)

    def _call_with_budget(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
        *,
        error: Exception | None = None,
        rejected: ModelRequest | None = None,
    ) -> tuple[ModelResponse, list[AnyMessage]]:
        """Check the complete request and allow one strictly smaller tail recovery."""
        original = rejected if rejected is not None else request
        replacements: list[AnyMessage] = []
        if error is not None or self._over_budget(request):
            messages, replacements = _clip_overflow_tail(
                request.messages,
                self._backend,
                keep=("tokens", 1),
                max_input_tokens=self._get_profile_limits(),
                token_counter=self.token_counter,
                large_tool_results_prefix=self._large_tool_results_prefix,
            )
            request = request.override(messages=messages)
            self._check_reduction(original, request, error)
        try:
            return handler(request), replacements
        except Exception as exc:
            if not _is_context_overflow(exc):
                raise
            if error is not None or replacements:
                self._raise_recovery_exhausted(exc)
            return self._call_with_budget(request, handler, error=exc)

    async def _acall_with_budget(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
        *,
        error: Exception | None = None,
        rejected: ModelRequest | None = None,
    ) -> tuple[ModelResponse, list[AnyMessage]]:
        """Check the complete request and allow one strictly smaller tail recovery."""
        original = rejected if rejected is not None else request
        replacements: list[AnyMessage] = []
        if error is not None or self._over_budget(request):
            messages, replacements = await _aclip_overflow_tail(
                request.messages,
                self._backend,
                keep=("tokens", 1),
                max_input_tokens=self._get_profile_limits(),
                token_counter=self.token_counter,
                large_tool_results_prefix=self._large_tool_results_prefix,
            )
            request = request.override(messages=messages)
            self._check_reduction(original, request, error)
        try:
            return await handler(request), replacements
        except Exception as exc:
            if not _is_context_overflow(exc):
                raise
            if error is not None or replacements:
                self._raise_recovery_exhausted(exc)
            return await self._acall_with_budget(request, handler, error=exc)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse | ExtendedModelResponse:
        """Process messages before model invocation, with history offloading and arg truncation.

        First applies any previous summarization events to reconstruct the effective message list.
        Then truncates large tool arguments in old messages if configured.
        Finally offloads messages to backend before summarization if thresholds are met.

        Control flow details:

        - If thresholds say "do not summarize", we still attempt one normal
            model call with the current effective/truncated messages.
        - A host request in state (`SUMMARIZATION_REQUESTED_KEY`) compacts on
            this call as the thresholds would, and is cleared in the state
            update. With nothing to cut, the thread is sent as it is. When the
            thread ends in the agent's finished reply, no model reply follows.
        - Recognized provider context errors fall back to summarization and
            offloading large trailing tool results. At most one smaller retry
            is sent, including when the first request was already summarized.
        - The complete request is checked against the input budget after
            summarization. Irreducible input raises `ContextOverflowError`.

        History is condensed through a summary event rather than removing raw
        messages. Offloaded tail results are persisted by message ID.

        Args:
            request: The model request to process.
            handler: The handler to call with the (possibly modified) request.

        Returns:
            A plain `ModelResponse` when no state updates are needed, or an
                `ExtendedModelResponse` with the summary event and/or offloaded
                tool result replacements.

                If `cutoff_index <= 0`, no compaction occurs and no
                `_summarization_event` update is emitted.
        """
        # Get effective messages based on previous summarization events
        effective_messages = self._get_effective_messages(request)

        # Count once; tool-schema conversion makes each count expensive, so the
        # count is shared between the truncation check and the summarize check.
        total_tokens = self._count_tokens(effective_messages, request.system_message, request.tools)

        # Step 1: Truncate args if configured
        truncated_messages, truncate_modified = self._truncate_args(
            effective_messages,
            total_tokens,
        )

        # Step 2: Check if summarization should happen
        if truncate_modified:
            total_tokens = self._count_tokens(truncated_messages, request.system_message, request.tools)
        requested = _requested_prompt(request.state)
        finished = requested is not None and _ends_in_reply(truncated_messages)
        should_summarize = (
            requested is not None or self._should_summarize(truncated_messages, total_tokens) or self._over_budget(request, total_tokens)
        )

        # If no summarization needed, return with truncated messages
        overflow_error: Exception | None = None
        if not should_summarize:
            try:
                return handler(request.override(messages=truncated_messages))
            except Exception as exc:
                if not _is_context_overflow(exc):
                    raise
                overflow_error = exc
                # Fallback to summarization on context overflow

        # Step 3: Perform summarization
        cutoff_index = self._determine_cutoff_index(truncated_messages)
        if cutoff_index <= 0:
            if finished:
                return ExtendedModelResponse(model_response=ModelResponse(result=[]), command=Command(update={SUMMARIZATION_REQUESTED_KEY: None}))
            response, replacements = self._call_with_budget(request.override(messages=truncated_messages), handler, error=overflow_error)
            return self._with_replacements(response, replacements, requested=requested is not None)

        messages_to_summarize, preserved_messages = self._partition_messages(truncated_messages, cutoff_index)

        backend = self._backend
        # Upload inline media once so both offload and summary see path references.
        offloaded_media_messages, failed_media = self._offload_inline_media(backend, messages_to_summarize)

        # Resolve the internal history-file id and persist it below so later turns
        # append to the same file.
        session_id, create = self._resolve_session_id(request.state)

        # Offload to backend first so history is preserved before summarization.
        # If offload fails, summarization still proceeds (with file_path=None).
        file_path = self._offload_to_backend(backend, offloaded_media_messages, session_id, create=create)
        if file_path is None:
            msg = "Offloading conversation history to backend failed during summarization. Older messages will not be recoverable."
            logger.error(msg)
            warnings.warn(msg, stacklevel=2)
        elif failed_media:
            # History was saved, but some media became failed-offload placeholders.
            # Tie the warning to the saved file so the recovery pointer is honest.
            msg = (
                f"Conversation history was offloaded to {file_path}, but {failed_media} media "
                "block(s) could not be offloaded and appear as failed placeholders in the saved "
                "history; the original media is not recoverable."
            )
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)

        # Generate summary
        with self._sharing_agent_call(
            request.override(messages=effective_messages),
            handler,
            overflowed=overflow_error is not None,
            standalone=requested == "standalone",
        ):
            summary = self._create_summary(offloaded_media_messages)

        # Build summary message with file path reference
        new_messages = self._build_new_messages_with_path(summary, file_path)

        previous_event = request.state.get(SUMMARIZATION_EVENT_KEY)
        state_messages = request.state.get("messages", [])
        state_cutoff_index = self._compute_state_cutoff(previous_event, cutoff_index, state_messages)

        # Create new summarization event
        new_event: SummarizationEvent = {
            "cutoff_index": state_cutoff_index,
            "cutoff_message_id": _cutoff_message_id(state_messages, state_cutoff_index),
            "summary_message": new_messages[0],  # The HumanMessage with summary  # ty: ignore[invalid-argument-type]
            "file_path": file_path,
            "created_at_index": len(request.messages),
        }

        # Modify request to use summarized messages
        modified_messages = [*new_messages, *map(_drop_bound_reasoning, preserved_messages)]
        modified_request = request.override(messages=modified_messages)
        if finished:
            response, new_state_tail = ModelResponse(result=[]), []
        else:
            response, new_state_tail = self._call_with_budget(
                modified_request,
                handler,
                error=overflow_error,
                rejected=request.override(messages=truncated_messages),
            )

        return self._with_compaction(response, new_event, session_id, new_state_tail, requested=requested is not None)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        """Process messages before model invocation, with history offloading and arg truncation (async).

        First applies any previous summarization events to reconstruct the effective message list.
        Then truncates large tool arguments in old messages if configured.
        Finally offloads messages to backend before summarization if thresholds are met.

        Control flow details:

        - If thresholds say "do not summarize", we still attempt one normal
            model call with the current effective/truncated messages.
        - A host request in state (`SUMMARIZATION_REQUESTED_KEY`) compacts on
            this call as the thresholds would, and is cleared in the state
            update. With nothing to cut, the thread is sent as it is. When the
            thread ends in the agent's finished reply, no model reply follows.
        - Recognized provider context errors fall back to summarization and
            offloading large trailing tool results. At most one smaller retry
            is sent, including when the first request was already summarized.
        - The complete request is checked against the input budget after
            summarization. Irreducible input raises `ContextOverflowError`.

        History is condensed through a summary event rather than removing raw
        messages. Offloaded tail results are persisted by message ID.

        Args:
            request: The model request to process.
            handler: The handler to call with the (possibly modified) request.

        Returns:
            A plain `ModelResponse` when no state updates are needed, or an
                `ExtendedModelResponse` with the summary event and/or offloaded
                tool result replacements.

                If `cutoff_index <= 0`, no compaction occurs and no
                `_summarization_event` update is emitted.
        """
        # Get effective messages based on previous summarization events
        effective_messages = self._get_effective_messages(request)

        # Count once; tool-schema conversion makes each count expensive, so the
        # count is shared between the truncation check and the summarize check.
        total_tokens = self._count_tokens(effective_messages, request.system_message, request.tools)

        # Step 1: Truncate args if configured
        truncated_messages, truncate_modified = self._truncate_args(
            effective_messages,
            total_tokens,
        )

        # Step 2: Check if summarization should happen
        if truncate_modified:
            total_tokens = self._count_tokens(truncated_messages, request.system_message, request.tools)
        requested = _requested_prompt(request.state)
        finished = requested is not None and _ends_in_reply(truncated_messages)
        should_summarize = (
            requested is not None or self._should_summarize(truncated_messages, total_tokens) or self._over_budget(request, total_tokens)
        )

        # If no summarization needed, return with truncated messages
        overflow_error: Exception | None = None
        if not should_summarize:
            try:
                return await handler(request.override(messages=truncated_messages))
            except Exception as exc:
                if not _is_context_overflow(exc):
                    raise
                overflow_error = exc
                # Fallback to summarization on context overflow

        # Step 3: Perform summarization
        cutoff_index = self._determine_cutoff_index(truncated_messages)
        if cutoff_index <= 0:
            if finished:
                return ExtendedModelResponse(model_response=ModelResponse(result=[]), command=Command(update={SUMMARIZATION_REQUESTED_KEY: None}))
            response, replacements = await self._acall_with_budget(request.override(messages=truncated_messages), handler, error=overflow_error)
            return self._with_replacements(response, replacements, requested=requested is not None)

        messages_to_summarize, preserved_messages = self._partition_messages(truncated_messages, cutoff_index)

        backend = self._backend
        # Upload inline media once so both offload and summary see path references.
        # This must complete before the gather since both methods consume the result.
        offloaded_media_messages, failed_media = await self._aoffload_inline_media(backend, messages_to_summarize)

        # Resolve the internal history-file id and persist it below so later turns
        # append to the same file.
        session_id, create = self._resolve_session_id(request.state)

        # Offload to backend and generate summary concurrently -- they are independent.
        # If offload fails, summarization still proceeds (with file_path=None).
        with self._sharing_agent_call(
            request.override(messages=effective_messages),
            handler,
            overflowed=overflow_error is not None,
            standalone=requested == "standalone",
        ):
            file_path, summary = await asyncio.gather(
                self._aoffload_to_backend(backend, offloaded_media_messages, session_id, create=create),
                self._acreate_summary(offloaded_media_messages),
            )
        if file_path is None:
            msg = "Offloading conversation history to backend failed during summarization. Older messages will not be recoverable."
            logger.error(msg)
            warnings.warn(msg, stacklevel=2)
        elif failed_media:
            # History was saved, but some media became failed-offload placeholders.
            # Tie the warning to the saved file so the recovery pointer is honest.
            msg = (
                f"Conversation history was offloaded to {file_path}, but {failed_media} media "
                "block(s) could not be offloaded and appear as failed placeholders in the saved "
                "history; the original media is not recoverable."
            )
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)

        # Build summary message with file path reference
        new_messages = self._build_new_messages_with_path(summary, file_path)

        previous_event = request.state.get(SUMMARIZATION_EVENT_KEY)
        state_messages = request.state.get("messages", [])
        state_cutoff_index = self._compute_state_cutoff(previous_event, cutoff_index, state_messages)

        # Create new summarization event
        new_event: SummarizationEvent = {
            "cutoff_index": state_cutoff_index,
            "cutoff_message_id": _cutoff_message_id(state_messages, state_cutoff_index),
            "summary_message": new_messages[0],  # The HumanMessage with summary  # ty: ignore[invalid-argument-type]
            "file_path": file_path,
            "created_at_index": len(request.messages),
        }

        # Modify request to use summarized messages
        modified_messages = [*new_messages, *map(_drop_bound_reasoning, preserved_messages)]
        modified_request = request.override(messages=modified_messages)
        if finished:
            response, new_state_tail = ModelResponse(result=[]), []
        else:
            response, new_state_tail = await self._acall_with_budget(
                modified_request,
                handler,
                error=overflow_error,
                rejected=request.override(messages=truncated_messages),
            )

        return self._with_compaction(response, new_event, session_id, new_state_tail, requested=requested is not None)


def _requested_prompt(state: Mapping[str, Any]) -> CompactionPrompt | None:
    """The prompt a host asked a compaction on this call to use, if it asked for one."""
    requested = state.get(SUMMARIZATION_REQUESTED_KEY)
    if requested is None or requested in get_args(CompactionPrompt):
        return requested
    msg = f"{SUMMARIZATION_REQUESTED_KEY} must be one of {get_args(CompactionPrompt)} or None, got {requested!r}"
    raise ValueError(msg)


def _ends_in_reply(messages: list[AnyMessage]) -> bool:
    """Whether the thread ends in the agent's finished reply, so nothing is left to answer."""
    return bool(messages) and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls


def _same_model(agent: BaseChatModel, summary: BaseChatModel) -> bool:
    """Whether the agent's request goes to the model configured to write summaries."""
    if agent is summary:
        return True
    names = [getattr(model, "model_name", None) or getattr(model, "model", None) for model in (agent, summary)]
    return type(agent) is type(summary) and names[0] is not None and names[0] == names[1]


def _constrains_reply(request: ModelRequest) -> bool:
    """Whether the request forces a structured output or tool call, which a summary reply cannot satisfy."""
    return request.response_format is not None or request.tool_choice not in (None, "auto", "none")


@contextmanager
def _summary_call_config() -> Generator[None]:
    """Tag the summary model call as internal, so it is neither streamed nor kept."""
    extra: RunnableConfig = {"metadata": {"lc_source": "summarization"}, "tags": [TAG_NOSTREAM]}
    token = var_child_runnable_config.set(merge_configs(ensure_config(), extra))
    try:
        yield
    finally:
        var_child_runnable_config.reset(token)


def _reply_limit(request: ModelRequest) -> int | None:
    """The smallest reply length limit the request carries, if any."""
    values = (request.model_settings.get(key, getattr(request.model, key, None)) for key in _OUTPUT_LIMIT_KEYS)
    return min((value for value in values if isinstance(value, int) and not isinstance(value, bool)), default=None)


def _summary_text(response: ModelResponse | ExtendedModelResponse, reply_limit: int | None) -> str | None:
    """The reply's text, or `None` when it called a tool, wrote nothing, or was cut off.

    A reply whose reported output reaches `reply_limit` stopped at the limit, so its
    text is not a whole summary.
    """
    if isinstance(response, ExtendedModelResponse):
        response = response.model_response
    message = next((m for m in reversed(response.result) if isinstance(m, AIMessage)), None)
    if message is None or message.tool_calls:
        return None
    produced = (message.usage_metadata or {}).get("output_tokens", 0)
    if reply_limit is not None and produced >= reply_limit:
        return None
    return message.text.strip() or None


SummarizationMiddleware = _DeepAgentsSummarizationMiddleware
"""Public alias for `_DeepAgentsSummarizationMiddleware`.

This is the name external callers should import and reference.
"""


def create_summarization_middleware(
    model: BaseChatModel,
    backend: BackendProtocol,
    *,
    summary_prompt: str = DEEPAGENTS_DEFAULT_SUMMARY_PROMPT,
    trim_tokens_to_summarize: int | None = None,
    token_counter: TokenCounter = count_tokens_approximately,
    summarizer: Summarizer | None = None,
) -> _DeepAgentsSummarizationMiddleware:
    """Create a Deep Agents `SummarizationMiddleware` with model-aware defaults.

    ## Why this exists in `deepagents`

    The Deep Agents `SummarizationMiddleware` wraps
    `langchain.agents.middleware.SummarizationMiddleware` to add behavior
    long-running, file-aware agents need. Prefer LangChain's middleware
    directly if none of the below apply:

    - **Backend offload of evicted history.** Evicted messages are appended
        to `/conversation_history/{session_id}.md` (default path) on the
        configured backend before the summary replaces them, and the
        summary embeds that path so the agent can re-open it via
        `read_file` when `FilesystemMiddleware` is registered. LangChain
        drops evicted messages with no recovery path.
    - **Pre-summarization tool-arg truncation.** Large `write_file` /
        `edit_file` arguments in older messages are clipped at a lower
        threshold than full compaction, often reclaiming enough context
        to skip summarizing. Configured via `truncate_args_settings`.
    - **`ContextOverflowError` fallback.** On a provider over-budget
        rejection the middleware summarizes and retries instead of
        bubbling the error up.
    - **Non-mutating message state.** Summarization is tracked in a
        private `_summarization_event` field via `wrap_model_call`,
        leaving `state["messages"]` intact. LangChain rewrites it with
        `RemoveMessage(id=REMOVE_ALL_MESSAGES)` from `before_model`.
        Preserving the raw log enables replay, evals, and shared state
        with `SummarizationToolMiddleware`'s `compact_conversation` tool.
    - **Auto-selected trigger/keep thresholds.** LangChain accepts
        fraction-based thresholds but defaults to `trigger=None` and
        `keep=("messages", 20)`. This factory picks fraction-based
        defaults from the model's profile when `max_input_tokens` is
        exposed, falling back to fixed counts otherwise — see
        [`compute_summarization_defaults`][deepagents.middleware.summarization.compute_summarization_defaults].

    Args:
        model: Resolved `BaseChatModel` instance.

            Use `resolve_model()` first if needed for model strings.
        backend: Backend instance for persisting conversation history.
        summary_prompt: Prompt template for generating summaries.
        trim_tokens_to_summarize: Token budget for the older history sent to the
            summarization model, measured by `token_counter`. Applied after
            setting aside the recent messages selected by the retention policy.

            For example, `4000` summarizes up to 4,000 tokens from the end of
            that older history; earlier history excluded by trimming is not
            summarized. This does not set the summarization trigger or limit
            the generated summary's length.

            `None` skips this trimming and summarizes all selected history.
            This factory defaults to `None`, unlike constructing
            `SummarizationMiddleware` directly, which defaults to 4000.
        token_counter: Function to count tokens in messages.
        summarizer: Optional replacement for the summarization model call. See
            `SummarizationMiddleware`.

    Returns:
        Configured `SummarizationMiddleware` instance.

    Raises:
        TypeError: If `model` is not a `BaseChatModel` instance.
    """
    from langchain.chat_models import BaseChatModel as RuntimeBaseChatModel  # noqa: PLC0415

    if not isinstance(model, RuntimeBaseChatModel):
        msg = "`create_summarization_middleware` expects `model` to be a `BaseChatModel` instance."
        raise TypeError(msg)

    defaults = compute_summarization_defaults(model)
    return SummarizationMiddleware(
        model=model,
        backend=backend,
        trigger=defaults["trigger"],
        keep=defaults["keep"],
        token_counter=token_counter,
        summary_prompt=summary_prompt,
        trim_tokens_to_summarize=trim_tokens_to_summarize,
        truncate_args_settings=defaults["truncate_args_settings"],
        summarizer=summarizer,
    )


def create_summarization_tool_middleware(
    model: str | BaseChatModel,
    backend: BackendProtocol,
    *,
    system_prompt: str | None = None,
) -> SummarizationToolMiddleware:
    """Create a `SummarizationToolMiddleware` with model-aware defaults.

    Convenience factory: builds a `SummarizationMiddleware` via
    [`create_summarization_middleware`][deepagents.middleware.summarization.create_summarization_middleware]
    and wraps it in a `SummarizationToolMiddleware`. Saves a step and
    accepts a model string.

    ## What you get

    Only the tool layer is registered — the wrapped `SummarizationMiddleware`
    is the engine the tool calls into, not a middleware that runs on its
    own. The agent gains:

    - A `compact_conversation` tool to compact its own context window
    - An eligibility gate at ~50% of the auto-summarization trigger so
        the tool refuses to compact too early

    ## Pairing with auto-summarization

    For *automatic* summarization at the trigger threshold, also register
    a `SummarizationMiddleware`. `create_deep_agent` adds one by default,
    so dropping `create_summarization_tool_middleware(...)` into its
    `middleware=[...]` gives you both layers; they share state via the
    `_summarization_event` key.

    Args:
        model: Chat model instance, or a model string
            (e.g. `"anthropic:claude-sonnet-4-6"`).
        backend: Backend instance for persisting conversation history.
        system_prompt: System-prompt fragment nudging the model to call
            `compact_conversation`. Pass `None` to skip appending the nudge.

    Returns:
        Configured `SummarizationToolMiddleware` instance.

    Example:
        Using the default `StateBackend`:

        ```python
        from deepagents import create_deep_agent
        from deepagents.backends import StateBackend
        from deepagents.middleware.summarization import (
            create_summarization_tool_middleware,
        )

        model = "openai:gpt-5.5"
        agent = create_deep_agent(
            model=model,
            middleware=[
                create_summarization_tool_middleware(model, StateBackend()),
            ],
        )
        ```

        Using a custom backend instance (e.g., Daytona Sandbox):

        ```python
        from daytona import Daytona
        from deepagents import create_deep_agent
        from deepagents.middleware.summarization import (
            create_summarization_tool_middleware,
        )
        from langchain_daytona import DaytonaSandbox

        sandbox = Daytona().create()
        backend = DaytonaSandbox(sandbox=sandbox)
        model = "openai:gpt-5.5"
        agent = create_deep_agent(
            model=model,
            backend=backend,
            middleware=[
                create_summarization_tool_middleware(model, backend),
            ],
        )
        ```
    """
    from deepagents._models import resolve_model  # noqa: PLC0415

    if isinstance(model, str):
        model = resolve_model(model)
    summarization = create_summarization_middleware(model, backend)
    return SummarizationToolMiddleware(summarization, system_prompt=system_prompt)


class SummarizationToolMiddleware(AgentMiddleware):
    """Middleware that provides a `compact_conversation` tool for manual compaction.

    This middleware composes with a `SummarizationMiddleware` instance, reusing
    its summarization engine (model, backend, trigger thresholds) to let the
    agent compact its own context window.

    This middleware never compacts automatically. Compaction only occurs when
    `compact_conversation` is called as a normal tool call (by the model or by
    an explicit user action, e.g. as implemented in the deepagents-code CLI).

    To avoid compacting too early, compact tool execution is gated by
    `_is_eligible_for_compaction`, which requires reported usage to reach about
    50% of the configured auto-summarization trigger.

    The tool and auto-summarization share the same `_summarization_event` state
    key, so they interoperate correctly.

    For a simpler setup, use `create_summarization_tool_middleware` which
    handles both steps.

    Example:
        ```python
        from deepagents.middleware.summarization import (
            SummarizationMiddleware,
            SummarizationToolMiddleware,
        )

        summ = SummarizationMiddleware(model="gpt-5.5", backend=backend)
        tool_mw = SummarizationToolMiddleware(summ)

        agent = create_deep_agent(middleware=[summ, tool_mw])
        ```
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    """Omit hook inputs from traces by default; set a `TracePolicy` to override."""

    state_schema = SummarizationState

    def __init__(
        self,
        summarization: _DeepAgentsSummarizationMiddleware,
        *,
        system_prompt: str | None = None,
    ) -> None:
        """Initialize with a reference to the summarization middleware.

        Args:
            summarization: The `SummarizationMiddleware` instance whose
                summarization engine this tool will delegate to.
            system_prompt: System-prompt fragment nudging the model to call
                `compact_conversation`. Pass `None` to skip appending the
                nudge entirely (the tool remains registered and callable
                but the model is unlikely to discover it without an
                external mention).

        Raises:
            TypeError: If `system_prompt` is not `str` or `None`.
        """
        if system_prompt is not None and not isinstance(system_prompt, str):
            msg = f"system_prompt must be str or None, got {type(system_prompt).__name__}"
            raise TypeError(msg)
        self._summarization = summarization
        self.system_prompt = system_prompt
        self.tools: list[BaseTool] = [self._create_compact_tool()]

    def _create_compact_tool(self) -> BaseTool:
        """Create the `compact_conversation` structured tool.

        Returns:
            A `StructuredTool` with both sync and async implementations.
        """
        from langchain_core.tools import StructuredTool  # noqa: PLC0415

        mw = self

        def sync_compact(runtime: ToolRuntime) -> Command:
            return mw._run_compact(runtime)

        async def async_compact(runtime: ToolRuntime) -> Command:
            return await mw._arun_compact(runtime)

        return StructuredTool.from_function(
            name="compact_conversation",
            description=(
                "Compact the conversation by summarizing older messages "
                "into a concise summary. Use this proactively when the "
                "conversation is getting long to free up context window "
                "space. Use it when moving on to a completely new, unrelated "
                "task, or after finishing synthesis or extraction when the "
                "previous working context is no longer needed. This tool "
                "takes no arguments."
            ),
            func=sync_compact,
            coroutine=async_compact,
            # infer_schema=False,  # noqa: ERA001
            # args_schema=CompactConversationSchema,  # noqa: ERA001
        )

    def _build_compact_result(
        self,
        runtime: ToolRuntime,
        to_summarize: list[AnyMessage],
        summary: str,
        file_path: str | None,
        event: SummarizationEvent | None,
        cutoff: int,
        session_id: str,
    ) -> Command:
        """Build the `Command` result for a successful compact operation.

        Shared by both sync and async compact paths to avoid duplicating
        the event construction and cutoff arithmetic.

        Args:
            runtime: The tool runtime context.
            to_summarize: Messages that were summarized.
            summary: The generated summary text.
            file_path: Backend path where history was offloaded, or `None`.
            event: The prior `_summarization_event`, or `None`.
            cutoff: The cutoff index within the effective message list.
            session_id: Id that named the history file, persisted so later
                turns reuse it.

        Returns:
            A `Command` with `_summarization_event` state update and a
            confirmation `ToolMessage`.
        """
        s = self._summarization
        summary_msg = s._build_new_messages_with_path(summary, file_path)[0]
        state_messages = runtime.state.get("messages", [])
        state_cutoff = s._compute_state_cutoff(event, cutoff, state_messages)

        new_event: SummarizationEvent = {
            "cutoff_index": state_cutoff,
            "cutoff_message_id": _cutoff_message_id(state_messages, state_cutoff),
            "summary_message": summary_msg,  # ty: ignore[invalid-argument-type]
            "file_path": file_path,
            "created_at_index": len(state_messages),
        }

        return Command(
            update={
                SUMMARIZATION_EVENT_KEY: new_event,
                SUMMARIZATION_SESSION_ID_KEY: session_id,
                "messages": [
                    ToolMessage(
                        content=f"Conversation compacted. Summarized {len(to_summarize)} messages into a concise summary.",
                        tool_call_id=runtime.tool_call_id,
                    )
                ],
            }
        )

    @staticmethod
    def _nothing_to_compact(tool_call_id: str) -> Command:
        """Return a "nothing to compact" result for the compact tool.

        Args:
            tool_call_id: The originating tool call ID.

        Returns:
            A `Command` with a descriptive `ToolMessage`.
        """
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content="Nothing to compact yet \u2014 conversation is within the token budget.",
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    @staticmethod
    def _compact_error(tool_call_id: str, exc: BaseException) -> Command:
        """Return an error result for the compact tool.

        Args:
            tool_call_id: The originating tool call ID.
            exc: The exception that caused the failure.

        Returns:
            A `Command` with an error `ToolMessage`.
        """
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=(
                            "Compaction failed: an error occurred while "
                            f"generating the summary ({type(exc).__name__}: "
                            f"{exc}). The conversation has not been compacted "
                            "— no messages were summarized or removed."
                        ),
                        tool_call_id=tool_call_id,
                        status="error",
                    )
                ],
            }
        )

    @staticmethod
    def _compact_threshold(value: float) -> int:
        """Return the half-trigger threshold used by the compact tool."""
        return max(1, int(value * 0.5))

    @staticmethod
    def _compact_trigger_clause(condition: object) -> Mapping[str, float]:
        """Normalize old tuple and new dict trigger conditions for compact gating."""
        if isinstance(condition, Mapping):
            return cast("Mapping[str, float]", condition)
        kind, value = cast("tuple[str, float]", condition)
        return {kind: value}

    def _is_compaction_clause_met(self, clause: Mapping[str, float], messages: list[AnyMessage]) -> bool:
        """Check whether a normalized compact eligibility clause is met."""
        lc = self._summarization._lc_helper
        for kind, value in clause.items():
            if kind == "messages" and len(messages) < self._compact_threshold(value):
                return False
            if kind == "tokens" and not lc._should_summarize_based_on_reported_tokens(messages, self._compact_threshold(value)):
                return False
            if kind == "fraction":
                max_input_tokens = lc._get_profile_limits()
                if max_input_tokens is None:
                    return False
                threshold = self._compact_threshold(max_input_tokens * value)
                if not lc._should_summarize_based_on_reported_tokens(messages, threshold):
                    return False
            if kind not in {"messages", "tokens", "fraction"}:
                return False
        return True

    def _is_eligible_for_compaction(self, messages: list[AnyMessage]) -> bool:
        """Check if manual compaction is currently allowed.

        This is an eligibility gate for `compact_conversation` tool calls, not a
        background trigger. The conversation must be at or above about 50% of
        the configured auto-summarization trigger:

        - For `("tokens", N)`, eligibility starts at `0.5 * N`.
        - For `("messages", N)`, eligibility starts at `0.5 * N` messages.
        - For `("fraction", F)`, eligibility starts at `0.5 * F` of model max
            input tokens.
        - For dict clauses, all specified thresholds must be met.

        Uses reported usage metadata when available.
        """
        trigger_conditions = self._summarization._lc_helper._trigger_clauses
        if not trigger_conditions:
            return False
        return any(self._is_compaction_clause_met(self._compact_trigger_clause(condition), messages) for condition in trigger_conditions)

    def _run_compact(self, runtime: ToolRuntime) -> Command:
        """Synchronous compact implementation called by the compact tool.

        Args:
            runtime: The `ToolRuntime` injected by the tool node.

        Returns:
            A `Command` with `_summarization_event` state update, or a
                `Command` with a "nothing to compact" or error `ToolMessage`.
        """
        s = self._summarization
        tool_call_id = runtime.tool_call_id or ""
        messages = runtime.state.get("messages", [])
        event = runtime.state.get(SUMMARIZATION_EVENT_KEY)
        effective = s._apply_event_to_messages(messages, event)

        if not self._is_eligible_for_compaction(effective):
            return self._nothing_to_compact(tool_call_id)

        cutoff = s._determine_cutoff_index(effective)
        if cutoff == 0:
            return self._nothing_to_compact(tool_call_id)

        session_id, create = s._resolve_session_id(runtime.state)
        try:
            to_summarize, _ = s._partition_messages(effective, cutoff)
            summary = s._create_summary(to_summarize)
            file_path = s._offload_to_backend(s._backend, to_summarize, session_id, create=create)
        except Exception as exc:  # tool must return a ToolMessage, not raise
            logger.exception("compact_conversation tool failed")
            return self._compact_error(tool_call_id, exc)

        return self._build_compact_result(runtime, to_summarize, summary, file_path, event, cutoff, session_id)

    async def _arun_compact(self, runtime: ToolRuntime) -> Command:
        """Async variant of `_run_compact`. See that method for details.

        Args:
            runtime: The `ToolRuntime` injected by the tool node.

        Returns:
            A `Command` with `_summarization_event` state update, or a
                `Command` with a "nothing to compact" or error `ToolMessage`.
        """
        s = self._summarization
        tool_call_id = runtime.tool_call_id or ""
        messages = runtime.state.get("messages", [])
        event = runtime.state.get(SUMMARIZATION_EVENT_KEY)
        effective = s._apply_event_to_messages(messages, event)

        if not self._is_eligible_for_compaction(effective):
            return self._nothing_to_compact(tool_call_id)

        cutoff = s._determine_cutoff_index(effective)
        if cutoff == 0:
            return self._nothing_to_compact(tool_call_id)

        session_id, create = s._resolve_session_id(runtime.state)
        try:
            to_summarize, _ = s._partition_messages(effective, cutoff)
            summary = await s._acreate_summary(to_summarize)
            file_path = await s._aoffload_to_backend(s._backend, to_summarize, session_id, create=create)
        except Exception as exc:  # tool must return a ToolMessage, not raise
            logger.exception("compact_conversation tool failed")
            return self._compact_error(tool_call_id, exc)

        return self._build_compact_result(runtime, to_summarize, summary, file_path, event, cutoff, session_id)

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Inject a compact-tool usage nudge into the system prompt.

        This only updates prompt text so the model can decide whether to call
        `compact_conversation` earlier in long sessions. It does not execute the
        tool automatically.

        Args:
            request: The model request to process.
            handler: The handler to call with the modified request.

        Returns:
            The model response from the handler.
        """
        if self.system_prompt is None:
            return handler(request)
        new_system_message = append_to_system_message(request.system_message, self.system_prompt)
        return handler(request.override(system_message=new_system_message))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Inject a compact-tool usage nudge into the system prompt (async).

        This only updates prompt text so the model can decide whether to call
        `compact_conversation` earlier in long sessions. It does not execute the
        tool automatically.

        Args:
            request: The model request to process.
            handler: The handler to call with the modified request.

        Returns:
            The model response from the handler.
        """
        if self.system_prompt is None:
            return await handler(request)
        new_system_message = append_to_system_message(request.system_message, self.system_prompt)
        return await handler(request.override(system_message=new_system_message))
