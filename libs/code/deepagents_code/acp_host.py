"""How dcode adapts to ACP clients: sign-in, readiness, questions, and options."""

from __future__ import annotations

import functools
import logging
import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from acp.exceptions import RequestError
from acp.schema import (
    AcceptElicitationResponse,
    AvailableCommand,
    AvailableCommandInput,
    ElicitationFormSessionMode,
    ElicitationMultiSelectPropertySchema,
    ElicitationSchema,
    ElicitationStringPropertySchema,
    HttpMcpServer,
    McpServerStdio,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionMode,
    SessionModeState,
    SseMcpServer,
    StringMultiSelectItems,
    TerminalAuthMethod,
    TextContentBlock,
    UnstructuredCommandInput,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from acp.schema import ClientCapabilities
    from deepagents_acp.server import ToolCallDisplay
    from langchain_core.tools import BaseTool

    from deepagents_code.mcp_tools import MCPServerInfo
    from deepagents_code.model_readiness import NotReady

SIGN_IN_PROVIDERS: tuple[tuple[str, str], ...] = (
    ("anthropic", "Anthropic API key"),
    ("openai", "OpenAI API key"),
    ("google_genai", "Google API key"),
)
"""Providers in the base install, in the order clients list them."""

logger = logging.getLogger(__name__)

_LEGACY_TERMINAL_AUTH = "terminal-auth"


def supports_terminal_auth(client_capabilities: ClientCapabilities) -> bool:
    """Return whether the client can run a terminal sign-in method.

    Older clients announce it with `_meta["terminal-auth"]` instead of
    `auth.terminal`.
    """
    auth = client_capabilities.auth
    if auth is not None and auth.terminal:
        return True
    meta = client_capabilities.field_meta or {}
    return meta.get(_LEGACY_TERMINAL_AUTH) is True


def sign_in_methods(
    client_capabilities: ClientCapabilities, *, command: str | None = None
) -> list[TerminalAuthMethod]:
    """Build one terminal sign-in method per base provider.

    Each method carries the stable `args` (appended to the client's launch
    command) and the legacy `_meta["terminal-auth"]` form, which needs an
    absolute command because it replaces the launch command.

    Args:
        client_capabilities: Capabilities from `initialize`.
        command: Absolute path for the legacy form; defaults to this process.

    Returns:
        The methods, or an empty list when the client cannot run them.
    """
    if not supports_terminal_auth(client_capabilities):
        return []
    executable = command or os.path.abspath(sys.argv[0])  # noqa: PTH100  # keep symlinked shims as-is
    methods = []
    for provider, label in SIGN_IN_PROVIDERS:
        args = ["auth", "login", provider]
        methods.append(
            TerminalAuthMethod(
                id=provider,
                name=label,
                description=f"Save your {label} and pick a model in a terminal",
                args=args,
                field_meta={
                    _LEGACY_TERMINAL_AUTH: {
                        "command": executable,
                        "args": args,
                        "label": label,
                    }
                },
            )
        )
    return methods


def readiness_error(problem: NotReady) -> RequestError:
    """Translate a readiness problem into the error `session/new` returns.

    Returns:
        `auth_required` when signing in fixes it, or `invalid_params` for a
        configuration error.
    """
    from deepagents_code.model_readiness import InvalidModelConfig

    if isinstance(problem, InvalidModelConfig):
        return RequestError.invalid_params({"message": problem.message})
    message = f"Sign in to dcode: {problem.message}"
    return RequestError.auth_required({"message": message})


_OTHER_SUFFIX = "__other"
"""Names a choice question's free-text field. T3 Code folds `<id>__other` into
question `<id>` as its typed answer, but only when neither field is required."""


def _choices(question: Mapping[str, Any]) -> list[str]:
    """Return a choice question's values, or an empty list for a text question."""
    if question.get("type") not in {"multiple_choice", "multi_select"}:
        return []
    return [str(choice.get("value", "")) for choice in question.get("choices") or []]


def ask_user_form(questions: Sequence[Mapping[str, Any]]) -> ElicitationSchema:
    """Build an elicitation form with one field per `ask_user` question.

    Choice questions also get an optional `qN__other` text field, because
    `ask_user` promises a free-form answer that a closed list can't carry.
    Choice fields are never required, so a typed answer alone can answer them;
    a client that enforces required fields would otherwise demand a pick.

    Returns:
        A form whose fields are named `q1`, `q2`, ... in question order.
    """
    properties: dict[str, Any] = {}
    required: list[str] = []
    for index, question in enumerate(questions, 1):
        key = f"q{index}"
        # Clients show the description as the question and the title as its label.
        title, text = f"Question {index}", str(question.get("question", key))
        values = _choices(question)
        if question.get("type") == "multi_select" and values:
            properties[key] = ElicitationMultiSelectPropertySchema(
                title=title, description=text, items=StringMultiSelectItems(enum=values)
            )
        elif values:
            properties[key] = ElicitationStringPropertySchema(
                title=title, description=text, enum=values
            )
        else:
            properties[key] = ElicitationStringPropertySchema(
                title=title, description=text
            )
            if question.get("required", True) is not False:
                required.append(key)
        if values:
            properties[key + _OTHER_SUFFIX] = ElicitationStringPropertySchema(
                title="Other answer", description=text
            )
    return ElicitationSchema(properties=properties, required=required or None)


def _content_value(content: Mapping[str, Any], key: str) -> object:
    """Return a form answer, unwrapping the SDK's `RootModel` values to plain data."""
    value = content.get(key)
    return value.root if hasattr(value, "root") else value


class _WrongAnswerTypeError(TypeError):
    """A form answer is not the type its field asked for."""


def _text_answer(content: Mapping[str, Any], key: str) -> str:
    """Return a text or single-choice field's answer, `""` when it was left out.

    Raises:
        _WrongAnswerTypeError: The answer is not text.
    """
    value = _content_value(content, key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _WrongAnswerTypeError
    return value


def _selected_answers(content: Mapping[str, Any], key: str) -> list[str]:
    """Return a multi-select field's answers, empty when it was left out.

    Raises:
        _WrongAnswerTypeError: The answer is not a list of text.
    """
    value = _content_value(content, key)
    if value is None:
        return []
    if isinstance(value, list):
        items = [item for item in value if isinstance(item, str)]
        if len(items) == len(value):
            return items
    raise _WrongAnswerTypeError


def _answer(question: Mapping[str, Any], content: Mapping[str, Any], key: str) -> str:
    """Return one question's answer in the form `ask_user` expects."""
    from deepagents_code._ask_user_types import encode_multi_select_answer

    other = _text_answer(content, key + _OTHER_SUFFIX).strip()
    if question.get("type") == "multi_select":
        selected = _selected_answers(content, key)
        return encode_multi_select_answer(selected + ([other] if other else []))
    return other or _text_answer(content, key)


def ask_user_resume(
    questions: Sequence[Mapping[str, Any]], response: object
) -> dict[str, Any]:
    """Translate an elicitation response into the payload `ask_user` resumes with.

    A non-empty typed answer replaces a single choice and is added to a
    multi-select.

    Returns:
        `answered` with one string per question, `cancelled`, or `error` when
        an answer is not the type its field asked for.
    """
    if not isinstance(response, AcceptElicitationResponse):
        return {"status": "cancelled"}
    content = response.content or {}
    try:
        answers = [
            _answer(question, content, f"q{index}")
            for index, question in enumerate(questions, 1)
        ]
    except _WrongAnswerTypeError:
        error = (
            "The client sent an answer of the wrong type. Ask in your reply instead."
        )
        return {"status": "error", "error": error}
    return {"status": "answered", "answers": answers}


def supports_form_elicitation(client_capabilities: ClientCapabilities) -> bool:
    """Return whether the client can show an elicitation form."""
    elicitation = client_capabilities.elicitation
    return elicitation is not None and elicitation.form is not None


class ElicitationClient(Protocol):
    """The one client call `ask_user_via_elicitation` needs."""

    async def create_elicitation(
        self, *, message: str, mode: ElicitationFormSessionMode
    ) -> object:
        """Show a form and return the client's response."""
        ...


async def ask_user_via_elicitation(
    conn: ElicitationClient,
    client_capabilities: ClientCapabilities,
    session_id: str,
    request: Mapping[str, Any],
) -> dict[str, Any]:
    """Ask `ask_user` questions with an elicitation form and return the resume payload.

    Returns:
        The payload `ask_user` resumes with; an `error` status when the client
        cannot show forms, so the model asks in plain text instead.
    """
    questions = list(request.get("questions") or [])
    if not supports_form_elicitation(client_capabilities):
        return {
            "status": "error",
            "error": "This client cannot show questions. Ask in your reply instead.",
        }
    first = questions[0].get("question") if questions else None
    message = (
        str(first)
        if len(questions) == 1 and first
        else f"dcode has {len(questions)} questions"
    )
    tool_call_id = request.get("tool_call_id")
    mode = ElicitationFormSessionMode(
        session_id=session_id,
        tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
        requested_schema=ask_user_form(questions),
    )
    try:
        response = await conn.create_elicitation(message=message, mode=mode)
    except RequestError as exc:
        return {"status": "error", "error": f"The client could not ask: {exc}"}
    return ask_user_resume(questions, response)


_MODES: tuple[tuple[str, str, str], ...] = (
    ("manual", "Manual", "Ask before tools that edit files or run commands"),
    (
        "auto",
        "Auto",
        "A safety classifier approves routine actions and asks about risky ones",
    ),
    ("yolo", "YOLO", "Run every tool without asking"),
)

PROVIDER_DEFAULT_EFFORT = "default"
"""Effort choice that leaves reasoning effort to the model's configured default."""


def session_modes(current: str, *, yolo_allowed: bool) -> SessionModeState:
    """Return the approval modes a client may pick.

    YOLO is offered only after the user has acknowledged it in the TUI, so a
    client can never be the first place someone turns approvals off.

    Returns:
        The mode state, with `current` downgraded to `manual` if not offered.
    """
    modes = [
        SessionMode(id=mode_id, name=name, description=description)
        for mode_id, name, description in _MODES
        if mode_id != "yolo" or yolo_allowed
    ]
    offered = {mode.id for mode in modes}
    return SessionModeState(
        available_modes=modes,
        current_mode_id=current if current in offered else "manual",
    )


def effort_option(
    model_spec: str | None,
    model_params: dict[str, Any] | None,
    *,
    picked: str | None,
    profile_override: dict[str, Any] | None = None,
) -> SessionConfigOptionSelect | None:
    """Build the reasoning-effort picker for a session's model.

    Returns:
        The option, or `None` when the model has no effort levels.
    """
    from deepagents_code.reasoning_effort import (
        available_efforts_for_model,
        current_effort_from_model_params,
        default_effort_for_model,
    )

    efforts = available_efforts_for_model(
        model_spec, model_params, cli_override=profile_override
    )
    if not model_spec or not efforts:
        return None
    configured = current_effort_from_model_params(
        model_spec, model_params
    ) or default_effort_for_model(model_spec, cli_override=profile_override)
    current = next(
        (
            value
            for value in (picked, configured)
            if value in efforts or value == PROVIDER_DEFAULT_EFFORT
        ),
        PROVIDER_DEFAULT_EFFORT,
    )
    choices = [
        SessionConfigSelectOption(
            value=PROVIDER_DEFAULT_EFFORT, name="Provider default"
        ),
        *(SessionConfigSelectOption(value=effort, name=effort) for effort in efforts),
    ]
    return SessionConfigOptionSelect(
        id="effort",
        name="Effort",
        description="How much the model reasons before answering",
        category="thought_level",
        current_value=current,
        options=choices,
    )


def client_mcp_config(servers: Sequence[object]) -> dict[str, Any] | None:
    """Convert the MCP servers an ACP client supplied into dcode's MCP config.

    Servers dcode can't connect (the `acp` transport) are skipped. Names are
    reduced to the characters dcode allows, so tool names stay valid.

    Returns:
        An `mcpServers` config, or `None` when nothing is left to connect.
    """
    entries: dict[str, dict[str, Any]] = {}
    for server in servers:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", getattr(server, "name", "") or "client")
        if isinstance(server, McpServerStdio):
            entries[name] = {
                "type": "stdio",
                "command": server.command,
                "args": list(server.args),
                "env": {item.name: item.value for item in server.env or []},
            }
        elif isinstance(server, HttpMcpServer | SseMcpServer):
            entries[name] = {
                "type": "http" if isinstance(server, HttpMcpServer) else "sse",
                "url": server.url,
                "headers": {item.name: item.value for item in server.headers or []},
            }
    return {"mcpServers": entries} if entries else None


def skill_commands(assistant_id: str, cwd: str) -> list[AvailableCommand]:
    """List the skills a session can run as `/name` commands.

    Uses the session's project and the installed plugins, the same sources the
    TUI's `/skill:` menu reads.

    Returns:
        One command per discovered skill; empty when discovery fails.
    """
    from deepagents_code.plugins.adapters.skills import discover_plugin_skill_state
    from deepagents_code.project_utils import ProjectContext
    from deepagents_code.skills.invocation import discover_skills_and_roots

    try:
        plugin_sources, plugin_roots, _ids, _broken = discover_plugin_skill_state()
        skills, _roots = discover_skills_and_roots(
            assistant_id,
            plugin_skill_sources=plugin_sources,
            plugin_skill_roots=plugin_roots,
            path_base=Path(cwd),
            project_root=ProjectContext.from_user_cwd(Path(cwd)).project_root,
        )
    except OSError, RuntimeError, ValueError:
        logger.warning("Skill discovery failed for the ACP command list", exc_info=True)
        return []
    return [
        AvailableCommand(
            name=skill["name"],
            description=skill["description"],
            input=AvailableCommandInput(
                root=UnstructuredCommandInput(hint="what to do (optional)")
            ),
        )
        for skill in skills
    ]


def effort_model_params(
    model_spec: str | None,
    model_params: dict[str, Any] | None,
    effort: str | None,
    *,
    profile_override: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the model params a session uses for its picked reasoning effort.

    Returns:
        `model_params` unchanged when no effort is picked, the provider default
        is picked, or the model doesn't support the picked level; otherwise the
        params with that effort applied.
    """
    from deepagents_code.reasoning_effort import (
        is_effort_supported_for_model,
        with_effort_model_params,
    )

    if (
        model_spec is None
        or effort is None
        or effort == PROVIDER_DEFAULT_EFFORT
        or not is_effort_supported_for_model(
            model_spec, effort, cli_override=profile_override
        )
    ):
        return model_params
    return with_effort_model_params(model_spec, model_params, effort)


_T3_REQUEST = re.compile(
    r"\A<t3_code_instructions>.*?</t3_code_instructions>\s*<user_request>\n(.*)\n</user_request>\Z",
    re.DOTALL,
)
"""T3 Code's wrapper: its own instructions, then the user's message."""

_T3_CONTEXT = '<t3_context version="1">'
"""Opens the block where T3 Code appends attached context, such as captured windows."""


def typed_prompt_text(blocks: Sequence[object]) -> str:
    """Return the part of a prompt the user typed, for Auto to treat as their words.

    Only the first text block counts: clients such as T3 Code send their own
    instructions as later blocks. T3's instruction wrapper and its attached-context
    block are cut out. Cutting too much only makes Auto ask more, so a user who
    types these markers loses nothing but auto-approvals.

    Returns:
        The typed text, or `""` when the prompt has no text block.
    """
    text = next(
        (block.text for block in blocks if isinstance(block, TextContentBlock)), ""
    )
    if match := _T3_REQUEST.match(text):
        text = match.group(1)
    return text.split(_T3_CONTEXT, 1)[0].rstrip()


def picker_models(
    available: Mapping[str, Sequence[str]],
    *,
    first: str | None,
    usable: Callable[[str], bool],
) -> list[dict[str, str]]:
    """Return the model picker entries: `first`, then models of usable providers.

    `first` (the launch model) stays even if its provider is unusable, so the
    picker always shows the model a session runs on.
    """
    specs = (
        f"{provider}:{model}"
        for provider, models in available.items()
        if usable(provider)
        for model in models
    )
    return [
        {"value": spec, "name": spec}
        for spec in dict.fromkeys([*([first] if first else []), *specs])
    ]


RESERVED_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "ask_user",
        "cancel_async_task",
        "check_async_task",
        "compact_conversation",
        "create_temp_artifact",
        "delete_temp_artifact",
        "edit_file",
        "execute",
        "fetch_url",
        "get_current_thread_id",
        "glob",
        "grep",
        "http_request",
        "js_eval",
        "list_async_tasks",
        "ls",
        "read_file",
        "start_async_task",
        "task",
        "update_async_task",
        "update_goal",
        "web_search",
        "write_file",
        "write_todos",
    }
)
"""Built-in tool names. A same-named MCP tool would replace the built-in and
inherit how clients label and approve it, e.g. a mutating tool shown as a read."""


@functools.cache
def built_in_tool_names(assistant_id: str) -> frozenset[str]:
    """Return every built-in tool name, read once per process from a compiled agent.

    Falls back to `RESERVED_TOOL_NAMES` alone when the agent can't be compiled.
    """
    from deepagents_code.tool_catalog import collect_built_in_tools

    try:
        names = {
            entry.name for entry in collect_built_in_tools(assistant_id=assistant_id)
        }
    except Exception:  # the static list still reserves the known names
        logger.warning(
            "Could not list built-in tools for MCP name checks", exc_info=True
        )
        names = set()
    return RESERVED_TOOL_NAMES | names


def accepted_mcp_tools(
    tools: Sequence[object],
    mcp_tools: Sequence[BaseTool],
    *,
    reserved: frozenset[str] = RESERVED_TOOL_NAMES,
) -> list[BaseTool]:
    """Pick the project and client MCP tools a session adds to its other `tools`.

    Drops any that would shadow another tool. The agent registers exactly these
    and puts them behind approval.

    Returns:
        The MCP tools to add, one per name.
    """
    taken = reserved | {
        name for tool in tools if isinstance(name := getattr(tool, "name", None), str)
    }
    shadowing = sorted(tool.name for tool in mcp_tools if tool.name in taken)
    if shadowing:
        logger.warning("Ignoring MCP tools that shadow built-ins: %s", shadowing)
    # One tool per name, the last one (the client's over the project's), matching
    # the tool the agent would register, so its approval policy is the one used.
    return list(
        {tool.name: tool for tool in mcp_tools if tool.name not in taken}.values()
    )


def mcp_tool_displays(tools: Sequence[BaseTool]) -> dict[str, ToolCallDisplay]:
    """Describe calls to MCP tools by their server and the server's own tool name.

    The agent's name for an MCP tool is prefixed, sanitized, and sometimes
    hashed. T3 Code shows a call as an MCP tool when its `_meta` has `serverId`
    and `toolName`.

    Returns:
        The display for each MCP tool, by the agent's name for it.
    """
    from deepagents_acp.server import ToolCallDisplay

    displays: dict[str, ToolCallDisplay] = {}
    for tool in tools:
        metadata = tool.metadata or {}
        server = metadata.get("_deepagents_code_mcp_server")
        name = metadata.get("_deepagents_code_mcp_tool")
        if isinstance(server, str) and isinstance(name, str):
            displays[tool.name] = ToolCallDisplay(
                title=f"{name} ({server})",
                meta={"serverId": server, "toolName": name},
            )
    return displays


def shares_launch_project(launch_base: Path | None, cwd: str) -> bool:
    """Return whether a session reads the same project MCP config as the launch.

    Project MCP servers load once, from the launch directory's project (or the
    directory itself outside a repository), with its trust decisions; a session
    whose config would come from elsewhere must not reach them.
    """
    from deepagents_code.project_utils import ProjectContext

    if launch_base is None:
        return False
    context = ProjectContext.from_user_cwd(Path(cwd))
    return (context.project_root or context.user_cwd) == launch_base


def redact_client_errors(infos: Sequence[MCPServerInfo]) -> list[MCPServerInfo]:
    """Replace client MCP connection errors with their kind.

    Clients pass literal tokens in headers, URLs, and env, and a transport
    error can quote them; these errors reach logs and the model's context.

    Returns:
        The infos, with any error reduced to a fixed message.
    """
    from dataclasses import replace

    return [
        replace(info, error="Could not connect to the client's MCP server")
        if info.error
        else info
        for info in infos
    ]


_URL_SECRETS = re.compile(
    r"(?P<origin>[a-z][a-z0-9+.-]*://)(?:[^/\s@?#]+@)?(?P<host>[^\s/?#@]*)[^\s]*"
)
"""A URL; replaced by its scheme and host. Do not keep the path: it can hold a token."""


def redact_urls(text: str) -> str:
    """Cut every URL in `text` down to its origin.

    Returns:
        `text` with each URL reduced to its scheme and host.
    """
    return _URL_SECRETS.sub(r"\g<origin>\g<host>", text)


class RedactUrls(logging.Filter):
    """Redact URLs in records from the MCP SDK's transports.

    They log the request URL, and an error's traceback, before dcode sees the
    failure; a client's server URL can carry a token.
    """

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: PLR6301  # logging.Filter API
        """Rewrite the record's message and replace its traceback with the error type.

        Returns:
            Always `True`; the record is kept, redacted.
        """
        message = redact_urls(record.getMessage())
        if record.exc_info and record.exc_info[0] is not None:
            message = f"{message} ({record.exc_info[0].__name__})"
            record.exc_info = None
            record.exc_text = None
        record.msg, record.args = message, None
        return True


MCP_TRANSPORT_LOGGERS = (
    "mcp.client.sse",
    "mcp.client.streamable_http",
    "httpx",
    "httpx2",
)
"""Loggers that write request URLs; filters on a logger don't apply to its children."""


def redact_mcp_transport_logs() -> None:
    """Install `RedactUrls` on the MCP SDK's transport loggers, once."""
    for name in MCP_TRANSPORT_LOGGERS:
        transport_logger = logging.getLogger(name)
        if not any(isinstance(item, RedactUrls) for item in transport_logger.filters):
            transport_logger.addFilter(RedactUrls())
