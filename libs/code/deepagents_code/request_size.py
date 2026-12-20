"""Record the size of what the latest model request sent, for `/context-doctor`."""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Annotated, Any, NotRequired, TypedDict

from langchain.agents.middleware.types import (
    AgentMiddleware,
    AgentState,
    ExtendedModelResponse,
    ModelRequest,
    ModelResponse,
    PrivateStateAttr,
    TracePolicy,
    omit_payload,
)
from langchain_core.tools import BaseTool
from langgraph.types import Command

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

logger = logging.getLogger(__name__)

REQUEST_SIZE_STATE_KEY = "_request_size"
"""Private state channel holding the latest request's `RequestSize`."""

_MCP_METADATA_KEY = "_deepagents_code_mcp"


_HEADING = re.compile(r"^#{1,3} \S.*$", re.MULTILINE)
"""A Markdown heading, levels one to three, that starts a prompt section.

Level three matters: middleware such as the interpreter and `task` prompts
append `###` sections that would otherwise fold into the skills section."""


class PromptSection(TypedDict):
    """One heading-delimited section of the final system prompt."""

    heading: str
    """The heading line, without its `#` marks; empty for text before any heading."""
    chars: int
    """Length of the section, heading included."""
    tokens: NotRequired[int]
    """`chars` in OpenAI tokens; set for OpenAI chat models only."""


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a system prompt at its `#`, `##` and `###` headings.

    Returns:
        `(heading, section text)` pairs in prompt order. Text before the first
        heading gets an empty heading.
    """
    starts = [match.start() for match in _HEADING.finditer(text)]
    bounds = [0, *starts] if not starts or starts[0] else starts
    pieces = []
    for start, end in zip(bounds, [*bounds[1:], len(text)], strict=True):
        chunk = text[start:end]
        if not chunk.strip():
            continue
        first = chunk.split("\n", 1)[0]
        heading = first.lstrip("#").strip() if _HEADING.match(first) else ""
        pieces.append((heading, chunk))
    return pieces


class RequestSize(TypedDict):
    """Size of the latest model request."""

    system_chars: int
    """Length of the final system prompt, after every middleware added to it."""

    tool_chars: int
    """Compact JSON length of the non-MCP tool definitions sent in full."""

    tools: int
    """Number of non-MCP tool definitions sent in full."""

    system_tokens: NotRequired[int]
    """`system_chars` in OpenAI tokens; set for OpenAI chat models only."""

    tool_tokens: NotRequired[int]
    """`tool_chars` in OpenAI tokens; set for OpenAI chat models only."""
    sections: NotRequired[list[PromptSection]]
    """The final system prompt split at its headings, so `/context-doctor` can
    name what middleware added."""


class RequestSizeState(AgentState):
    """Agent state carrying the latest `RequestSize`."""

    _request_size: Annotated[NotRequired[RequestSize], PrivateStateAttr]


def read_request_size(values: Mapping[str, Any]) -> RequestSize | None:
    """Return a well-formed size record from thread state values, if present."""
    raw = values.get(REQUEST_SIZE_STATE_KEY)
    if not isinstance(raw, dict):
        return None
    counts = (raw.get("system_chars"), raw.get("tool_chars"), raw.get("tools"))
    if not all(_is_count(n) for n in counts):
        return None
    size = RequestSize(
        system_chars=raw["system_chars"],
        tool_chars=raw["tool_chars"],
        tools=raw["tools"],
    )
    system_tokens, tool_tokens = raw.get("system_tokens"), raw.get("tool_tokens")
    if _is_count(system_tokens) and _is_count(tool_tokens):
        size["system_tokens"], size["tool_tokens"] = system_tokens, tool_tokens
    sections = _read_sections(raw.get("sections"))
    if sections is not None:
        size["sections"] = sections
    return size


def _read_sections(raw: object) -> list[PromptSection] | None:
    if not isinstance(raw, list):
        return None
    sections: list[PromptSection] = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        heading: object = item.get("heading")
        chars: object = item.get("chars")
        tokens: object = item.get("tokens")
        if not isinstance(heading, str) or type(chars) is not int or chars < 0:
            return None
        section = PromptSection(heading=heading, chars=chars)
        if type(tokens) is int and tokens >= 0:
            section["tokens"] = tokens
        sections.append(section)
    return sections


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _schema_text(tool: BaseTool | dict[str, Any]) -> str:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    schema = tool if isinstance(tool, dict) else convert_to_openai_tool(tool)
    return json.dumps(schema, separators=(",", ":"), sort_keys=True)


def _uses_openai_tokenizer(model: object) -> bool:
    return type(model).__module__.partition(".")[0] == "langchain_openai"


def _respond(
    request: ModelRequest, response: ModelResponse, size: RequestSize | None
) -> ModelResponse | ExtendedModelResponse:
    """Record the size in state unless the thread already holds it.

    Returns:
        The response, wrapped with a state update when the size changed.
    """
    if size is None or read_request_size(request.state or {}) == size:
        return response
    return ExtendedModelResponse(
        model_response=response,
        command=Command(update={REQUEST_SIZE_STATE_KEY: size}),
    )


class RequestSizeMiddleware(AgentMiddleware):
    """Keep the final system prompt and built-in tool sizes in private state.

    Install it innermost among the middleware that edit the prompt or tools, so
    it measures the request the model receives. MCP tools are excluded because
    `/context-doctor` sizes them per server.

    For OpenAI chat models it also counts tokens. The tokenizer loads in the
    background during the model call, and the request is measured after the call
    returns; if it isn't ready by then, or for other models, only characters are
    recorded.
    """

    trace_policy = TracePolicy(process_inputs=omit_payload)
    state_schema = RequestSizeState

    def __init__(self) -> None:
        """Start with empty size caches."""
        # Keyed by identity; the tool is kept so a reused id can't alias it.
        self._schemas: dict[int, tuple[object, str, int | None]] = {}
        self._system: tuple[str, int] | None = None
        self._sections: tuple[str, bool, list[PromptSection]] | None = None

    def _schema(
        self, tool: BaseTool | dict[str, Any], count: Callable[[str], int] | None
    ) -> tuple[int, int | None]:
        cached = self._schemas.get(id(tool))
        if cached is not None and cached[0] is tool:
            _, text, tokens = cached
        else:
            text, tokens = _schema_text(tool), None
        if tokens is None and count is not None:
            tokens = count(text)
        if not isinstance(tool, dict):
            self._schemas[id(tool)] = (tool, text, tokens)
        return len(text), tokens

    def _system_tokens(self, text: str, count: Callable[[str], int]) -> int:
        if self._system is None or self._system[0] != text:
            self._system = (text, count(text))
        return self._system[1]

    def _prompt_sections(
        self, text: str, count: Callable[[str], int] | None
    ) -> list[PromptSection]:
        counted = count is not None
        if self._sections is None or self._sections[:2] != (text, counted):
            sections = []
            for heading, chunk in split_sections(text):
                section = PromptSection(heading=heading, chars=len(chunk))
                if count is not None:
                    section["tokens"] = count(chunk)
                sections.append(section)
            self._sections = (text, counted, sections)
        return self._sections[2]

    @staticmethod
    def _warm(request: ModelRequest) -> None:
        """Start loading the tokenizer so it is ready when the call returns."""
        from deepagents_code.token_count import openai_encoder

        if _uses_openai_tokenizer(request.model):
            openai_encoder(wait=False)

    def _measure(self, request: ModelRequest) -> RequestSize | None:
        from deepagents_code.token_count import openai_encoder, openai_token_counter

        try:
            count = None
            if _uses_openai_tokenizer(request.model):
                encoder = openai_encoder(wait=False)
                count = None if encoder is None else openai_token_counter(encoder)
            system = request.system_message
            text = system.text if system is not None else ""
            tools = [
                tool
                for tool in request.tools
                if not (
                    isinstance(tool, BaseTool)
                    and (tool.metadata or {}).get(_MCP_METADATA_KEY)
                )
            ]
            schemas = [self._schema(tool, count) for tool in tools]
            size = RequestSize(
                system_chars=len(text),
                tool_chars=sum(chars for chars, _ in schemas),
                tools=len(tools),
            )
            if count is not None:
                size["system_tokens"] = self._system_tokens(text, count)
                size["tool_tokens"] = sum(tokens or 0 for _, tokens in schemas)
            size["sections"] = self._prompt_sections(text, count)
        except Exception:
            logger.debug("Could not measure the model request", exc_info=True)
            return None
        return size

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse | ExtendedModelResponse:
        """Record the request's size alongside the response.

        Returns:
            The response, with a state update when the size changed.
        """
        self._warm(request)
        response = handler(request)
        return _respond(request, response, self._measure(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse | ExtendedModelResponse:
        """Record the request's size alongside the async response.

        Returns:
            The response, with a state update when the size changed.
        """
        self._warm(request)
        response = await handler(request)
        return _respond(request, response, self._measure(request))
