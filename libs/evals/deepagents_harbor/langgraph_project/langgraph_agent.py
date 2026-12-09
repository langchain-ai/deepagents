"""LangGraph entrypoint for running Deep Agents under Harbor."""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
import re
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import LocalShellBackend
from deepagents.middleware.filesystem import EXECUTE_TOOL_DESCRIPTION
from deepagents_code._glm_5p2_profile import _GLM_5P2_MODEL_SPECS
from deepagents_code.agent import create_cli_agent
from deepagents_code.config import detect_provider, runtime_state
from deepagents_code.model_config import ModelSpec
from langchain.chat_models import init_chat_model
from langchain.mcp import MCPAdapter
from langchain_quickjs import CodeInterpreterMiddleware

if TYPE_CHECKING:
    from collections.abc import Iterator

    from langchain_core.language_models import BaseChatModel
    from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)

_MAX_ASSISTANT_ID_LENGTH = 64
_ASSISTANT_ID_HASH_LENGTH = 12
_INVALID_ASSISTANT_ID_RUN = re.compile(r"[^A-Za-z0-9_-]+")
# Single source of truth for which specs are GLM-5.2: reuse dcode's exact,
# case-sensitive spec set so this eval default and dcode's prompt profile apply
# to precisely the same specs. Matching case-insensitively here would re-bump
# reasoning for a spec dcode does not classify as GLM — the divergence we avoid.
_GLM_5_2_MODEL_SPECS = frozenset(_GLM_5P2_MODEL_SPECS)

# Streaming makes the read timeout an idle timeout rather than a cap on the
# whole generation; seconds are (connect, read).
_FIREWORKS_DEFAULTS: dict[str, Any] = {
    "streaming": True,
    "timeout": (10, 300),
    "max_retries": 6,
}

_MODEL_PROFILE_OVERRIDES: dict[str, dict[str, Any]] = {
    "accounts/fireworks/models/kimi-k3p1-pro": {"max_input_tokens": 1_048_576},
}
"""Profile fields for eval models LangChain ships no profile for, keyed by model name.

Without `max_input_tokens`, summarization falls back to a fixed 170K-token
trigger, far below these models' context windows.
"""

CodeModeRouting = Literal["mixed", "routed", "code_only", "fs_only", "fs_mixed", "ptc_only"]
"""How a code mode graph splits tools between the model and scripts."""

# Built-in file tools. Scripts in every code mode graph do file work through `fs`.
_FILE_TOOLS = frozenset({"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep"})

# The default `execute` description ends by telling the model to use `read_file`,
# `grep`, and `glob` instead of the shell. Graphs that hide those tools use this
# copy of the default without that bullet.
_CODE_MODE_EXECUTE_DESCRIPTION = """Executes a shell command in an isolated sandbox and returns combined stdout/stderr with the exit code (truncated if very large).

Usage:
- Quote paths containing spaces (e.g. cd "/path/with spaces").
- Chain commands with ';' or '&&' (use '&&' when a command depends on the previous); do not use newlines except inside quoted strings.
- Use absolute paths and avoid `cd` so the working directory stays stable; use the optional timeout to override the default."""

# The default `execute` description with only its `read_file` sentence removed,
# for measuring what that sentence costs in turns.
_NO_CAT_HINT_EXECUTE_DESCRIPTION = EXECUTE_TOOL_DESCRIPTION.replace(
    "Use read_file rather than cat/head/tail.", ""
)

# Above the 4,000-character default, so one test or build log fits in an eval result.
_CODE_MODE_MAX_RESULT_CHARS = 20_000

# Bounds on the gated `web_search` tool (see `_web_search_tool`).
_WEB_SEARCH_MAX_RESULTS = 10
_WEB_SEARCH_MAX_CHARS = 20_000

_SHELL_ENV_DENYLIST = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "BASETEN_API_KEY",
        "FIREWORKS_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_ENDPOINT",
        "LANGCHAIN_PROJECT",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_API_KEY",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_PROJECT",
        "LANGSMITH_TRACING",
        "NVIDIA_API_KEY",
        "OLLAMA_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "XAI_API_KEY",
    }
)

_SYSTEM_PROMPT = """You are running in a Harbor benchmark sandbox.

Complete the task autonomously. There is no human operator available to answer
follow-up questions, so make reasonable assumptions and keep working until the
task is complete.

Use the sandbox working directory for all file and shell operations. In Terminal
Bench-style tasks this is usually `/app`; use `pwd` if you need to confirm the
current directory.

Prefer non-interactive command variants. Do not run commands that wait for
human input.
"""


@contextmanager
def _scrub_shell_env() -> Iterator[None]:
    saved = {name: os.environ.pop(name, None) for name in _SHELL_ENV_DENYLIST}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _configurable(config: dict[str, object] | None) -> dict[str, object]:
    if config is None:
        return {}
    value = config.get("configurable")
    if value is None:
        return {}
    if not isinstance(value, dict):
        msg = "`configurable` must be a dictionary"
        raise TypeError(msg)
    return {str(key): item for key, item in value.items()}


def _model_kwargs(configurable: dict[str, object]) -> dict[str, Any]:
    value = configurable.get("model_kwargs")
    if value is None:
        return {}
    if not isinstance(value, dict):
        msg = "`configurable.model_kwargs` must be a dictionary"
        raise TypeError(msg)
    return {str(key): item for key, item in value.items()}


def _model_name(configurable: dict[str, object]) -> str:
    value = configurable.get("model") or os.environ.get("HARBOR_MODEL")
    if not isinstance(value, str) or not value.strip():
        msg = "`configurable.model` or `HARBOR_MODEL` must provide a model name"
        raise ValueError(msg)
    return value


def _apply_glm_5_2_reasoning_default(model_spec: str, model_kwargs: dict[str, Any]) -> None:
    """Default GLM-5.2's reasoning effort to `"high"` for the eval when unset.

    Experiment (for now). Fireworks GLM takes this as a nested
    `model_kwargs={"reasoning_effort": ...}` on the model constructor (see
    dcode `reasoning_effort._fireworks_model_params`). Gated case-sensitively
    to dcode's exact GLM-5.2 profile specs so the shared harness is unaffected
    for other models and this default fires on precisely the specs dcode also
    guards; an explicit provider-native `reasoning`/`reasoning_effort` still
    wins.
    """
    if model_spec not in _GLM_5_2_MODEL_SPECS:
        return
    if "reasoning_effort" in model_kwargs or "reasoning" in model_kwargs:
        return

    nested = model_kwargs.get("model_kwargs")
    if nested is None and "model_kwargs" not in model_kwargs:
        nested = {}
        model_kwargs["model_kwargs"] = nested
    if not isinstance(nested, dict):
        return
    if "reasoning_effort" in nested or "reasoning" in nested:
        return
    nested["reasoning_effort"] = "high"


def _apply_fireworks_defaults(model_spec: str, model_kwargs: dict[str, Any]) -> None:
    """Bound Fireworks requests so a stalled response retries instead of hanging."""
    if not model_spec.startswith("fireworks:"):
        return
    for key, value in _FIREWORKS_DEFAULTS.items():
        model_kwargs.setdefault(key, value)
    if "request_timeout" in model_kwargs:
        model_kwargs.pop("timeout")


def _build_model(configurable: dict[str, object]) -> BaseChatModel:
    """Build the chat model, applying provider-specific eval defaults.

    OpenAI gates `reasoning_effort` + function tools to `/v1/responses` for
    gpt-5.x, and its model profile defaults `reasoning_effort`. The model is
    built here directly via `init_chat_model`, which bypasses the Deep Agents
    OpenAI provider profile that would set `use_responses_api=True`, so set it
    explicitly for `openai:` models.

    The GLM-5.2 eval profiles additionally default `reasoning_effort` to
    `"high"` via `_apply_glm_5_2_reasoning_default`, and `fireworks:` models
    get streaming, timeouts, and retries via `_apply_fireworks_defaults`. A
    caller-supplied `model_kwargs` value still wins in each case.
    """
    name = _model_name(configurable)
    kwargs = _model_kwargs(configurable)
    if name.startswith("openai:") and "use_responses_api" not in kwargs:
        kwargs["use_responses_api"] = True
    _apply_glm_5_2_reasoning_default(name, kwargs)
    _apply_fireworks_defaults(name, kwargs)
    return _apply_profile_overrides(init_chat_model(name, **kwargs))


def _apply_profile_overrides(model: BaseChatModel) -> BaseChatModel:
    """Merge `_MODEL_PROFILE_OVERRIDES` into the model's profile, if it has an entry."""
    override = _MODEL_PROFILE_OVERRIDES.get(getattr(model, "model", ""))
    if override:
        model.profile = {**(model.profile or {}), **override}
    return model


def _skills(configurable: dict[str, object]) -> list[str] | None:
    """Return the task's skills source, forwarded by Harbor's `langgraph` agent.

    Raises:
        ValueError: If `skills_dir` is not an absolute path without `..`.
    """
    value = configurable.get("skills_dir")
    if value is None:
        return None
    path = Path(value) if isinstance(value, str) else None
    if path is None or not path.is_absolute() or ".." in path.parts:
        msg = "`configurable.skills_dir` must be an absolute path without `..`"
        raise ValueError(msg)
    return [path.as_posix()]


def _workdir(configurable: dict[str, object]) -> Path:
    value = configurable.get("cwd")
    if value is None:
        return Path.cwd()
    if not isinstance(value, str | Path):
        msg = "`configurable.cwd` must be a string path"
        raise TypeError(msg)
    return Path(value)


def _harbor_assistant_id(session_id: str | None) -> str:
    """Normalize Harbor's session ID for dcode's filesystem-backed agent ID."""
    if not session_id:
        return f"harbor-{uuid.uuid4()}"

    assistant_id = _INVALID_ASSISTANT_ID_RUN.sub("-", session_id)
    if _INVALID_ASSISTANT_ID_RUN.match(session_id):
        assistant_id = assistant_id.removeprefix("-")
    if _INVALID_ASSISTANT_ID_RUN.fullmatch(session_id[-1]):
        assistant_id = assistant_id.removesuffix("-")
    if not assistant_id:
        return f"harbor-{uuid.uuid4()}"
    if assistant_id == session_id and len(assistant_id) <= _MAX_ASSISTANT_ID_LENGTH:
        return assistant_id

    digest = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:_ASSISTANT_ID_HASH_LENGTH]
    prefix_length = _MAX_ASSISTANT_ID_LENGTH - _ASSISTANT_ID_HASH_LENGTH - 1
    return f"{assistant_id[:prefix_length]}-{digest}"


def _apply_model_identity(model_spec: str, model: object) -> None:
    """Populate dcode runtime model identity from the selected model.

    `create_cli_agent` -> `get_system_prompt` builds the prompt's
    `### Model Identity` section from the global dcode `runtime_state` singleton
    (`model_name`, `model_provider`, `model_context_limit`,
    `model_unsupported_modalities`). Harbor builds the model itself via
    `init_chat_model` and never populates that state, so without this the
    identity section renders empty and the eval agent never learns which model
    it is. We set them here from Harbor's `configurable.model` spec plus the
    model's resolved profile, mirroring the extraction
    `deepagents_code.config.create_model` performs for the real CLI.

    This mutates a process-level singleton; tests must snapshot/restore it (see
    the autouse fixture in the unit tests).

    Args:
        model_spec: The model spec from `configurable.model` / `HARBOR_MODEL`,
            e.g. `"anthropic:claude-sonnet-4-5"` or a bare `"claude-sonnet-4-5"`.
        model: The instantiated chat model (read for its `.profile`).
    """
    parsed = ModelSpec.try_parse(model_spec)
    if parsed is not None:
        provider, name = parsed.provider, parsed.model
    else:
        name = model_spec.lstrip(":")
        provider = detect_provider(name) or ""

    runtime_state.model_name = name
    runtime_state.model_provider = provider
    runtime_state.model_context_limit = None
    runtime_state.model_unsupported_modalities = frozenset()

    # Mirror create_model: pull context window + unsupported input modalities
    # from the model profile when the provider exposes one.
    profile = getattr(model, "profile", None)
    if not isinstance(profile, dict):
        # No usable profile: the identity section renders with no context window
        # and no modality restrictions. Warn (not debug) so an eval running with
        # a degraded identity is attributable — harbor configures no logging, so
        # a debug record would be dropped at the default root level and the
        # intended attribution would never reach the operator.
        logger.warning(
            "Model %r exposes no profile dict; Model Identity will omit the "
            "context limit and unsupported modalities",
            name,
        )
        return

    max_input = profile.get("max_input_tokens")
    if isinstance(max_input, int):
        runtime_state.model_context_limit = max_input
    else:
        # A profile that is present but lacks a usable context window is an
        # unexpected shape (e.g. a renamed key); surface it rather than silently
        # coercing to None with no signal.
        logger.warning(
            "Model %r profile has no usable 'max_input_tokens' (%r); Model "
            "Identity will omit the context limit",
            name,
            max_input,
        )
    modality_keys = {
        "image_inputs": "image",
        "audio_inputs": "audio",
        "video_inputs": "video",
        "pdf_inputs": "pdf",
    }
    runtime_state.model_unsupported_modalities = frozenset(
        label for key, label in modality_keys.items() if profile.get(key) is False
    )


def make_graph(config: dict[str, object] | None = None) -> object:
    """Create the Deep Agents Code CLI harness graph Harbor should run.

    Harbor's installed `langgraph` agent loads this factory from
    `langgraph.json` inside each benchmark sandbox. The returned value is the
    LangGraph graph produced by Deep Agents Code's headless constructor.

    Args:
        config: LangGraph runtime config. Harbor passes the selected model in
            `configurable.model` and optional provider kwargs in
            `configurable.model_kwargs`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.

    Raises:
        TypeError: If configurable values have unexpected types.
        ValueError: If no model name is provided.
    """
    configurable = _configurable(config)
    model = _build_model(configurable)
    # Feed the selected model into dcode's system-prompt `### Model Identity`
    # section (create_cli_agent -> get_system_prompt reads it from `runtime_state`).
    _apply_model_identity(_model_name(configurable), model)
    assistant_id = _harbor_assistant_id(os.environ.get("HARBOR_SESSION_ID"))
    with _scrub_shell_env():
        # Do not pass `system_prompt`: leaving it unset makes `create_cli_agent`
        # build the real Deep Agents Code (dcode) production system prompt via
        # `get_system_prompt(interactive=False, cwd=...)`. Overriding it would mean
        # the CLI-harness eval never exercises the dcode system prompt we ship. The
        # sandbox/headless/workdir guidance the old override hand-rolled is already
        # covered by the generated headless prompt.
        #
        # Do not pass `sandbox_type` either. We run locally (`sandbox=None`) on a
        # shell backend rooted at Harbor's `cwd`, so the local-mode prompt (rooted
        # at `cwd`) is the accurate description. A non-None `sandbox_type` would
        # route `get_system_prompt` through `get_default_working_dir(sandbox_type)`,
        # which raises `ValueError` for any provider not in dcode's sandbox registry
        # (e.g. "harbor", which is not a registered provider).
        # `web_search` on the same terms as the bare graph. Without it the deep-research
        # tasks are unwinnable as written: every DRBench prompt tells the agent to research
        # the open web, and part of each task's ground truth exists only there. The
        # research preflight hard-fails on a missing TAVILY_API_KEY for exactly this
        # reason, which would have been defeated by handing dcode the key and not the tool.
        search_tool = _web_search_tool()
        graph, _backend = create_cli_agent(
            model=model,
            assistant_id=assistant_id,
            tools=[search_tool] if search_tool is not None else None,
            sandbox=None,
            interactive=False,
            auto_approve=True,
            enable_ask_user=False,
            enable_memory=False,
            enable_skills=False,
            enable_shell=True,
            cwd=_workdir(configurable),
        )
    return graph


def _tavily_search(query: str, max_results: int) -> dict[str, Any]:
    """Run one Tavily search and return its raw response.

    The single point where this module touches the network, so tests substitute this
    rather than the `tavily` module.

    Args:
        query: Search query.
        max_results: Number of results to request.

    Returns:
        Tavily's response payload.
    """
    # Imported lazily, not at module scope: this module is imported for every category,
    # and only the deep-research tasks need tavily. A top-level import would make the
    # whole graph module fail to load without it.
    from tavily import TavilyClient  # noqa: PLC0415

    # The key is read from the environment per call and never returned to the model.
    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    return client.search(query, max_results=max_results)


def _web_search_tool() -> BaseTool | None:
    """Return a Tavily-backed `web_search` tool, or `None` when it is unavailable.

    Gated on `TAVILY_API_KEY` so the bare agent's tool list is unchanged for tasks
    whose environment does not forward the key. Only the deep-research dataset
    needs open-web search — its ground truth includes external facts that exist
    nowhere in the task corpus — and those tasks are the only ones the eval
    workflow grants the key to.

    Returns:
        A LangChain tool, or `None` if the key is unset or `tavily-python` is absent.
    """
    if not os.environ.get("TAVILY_API_KEY"):
        return None
    if importlib.util.find_spec("tavily") is None:
        logger.warning("TAVILY_API_KEY is set but tavily-python is unavailable")
        return None
    from langchain_core.tools import tool  # noqa: PLC0415

    @tool
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the web for current or public information.

        Args:
            query: The search query. Be specific.
            max_results: Number of results to return, capped at 10.

        Returns:
            Ranked results as title, URL, and extract.
        """
        capped = max(1, min(int(max_results), _WEB_SEARCH_MAX_RESULTS))
        try:
            response = _tavily_search(query, capped)
        except Exception as exc:  # noqa: BLE001 - a failed search must not end the run
            return f"web_search failed: {type(exc).__name__}: {exc}"

        blocks = [
            f"## {hit.get('title', '')}\n{hit.get('url', '')}\n\n{hit.get('content', '')}"
            for hit in response.get("results", [])
        ]
        if not blocks:
            return f"No results for {query!r}."
        rendered = "\n\n".join(blocks)
        # Bound the payload so one search cannot crowd out the agent's context.
        if len(rendered) > _WEB_SEARCH_MAX_CHARS:
            rendered = (
                rendered[:_WEB_SEARCH_MAX_CHARS]
                + f"\n\n[truncated at {_WEB_SEARCH_MAX_CHARS} characters]"
            )
        return rendered

    return web_search


async def make_bare_graph(config: dict[str, object] | None = None) -> object:
    """Create a Deep Agents SDK graph Harbor should run directly.

    This path avoids the Deep Agents Code CLI harness while still attaching a
    local shell backend rooted at Harbor's sandbox workdir so terminal-bench
    tasks can use filesystem and command execution tools.

    Args:
        config: LangGraph runtime config. Harbor passes the selected model in
            `configurable.model` and optional provider kwargs in
            `configurable.model_kwargs`, plus the task's `skills_dir` and
            `mcp_servers`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.

    Raises:
        TypeError: If configurable values have unexpected types.
        ValueError: If no model name is provided, `skills_dir` is invalid, or an
            MCP server is invalid.
    """
    configurable = _configurable(config)
    model = _build_model(configurable)
    tools = await _task_tools(configurable)
    # No `system_prompt`: keep the bare agent on `create_deep_agent`'s
    # prompt-free default. The sandbox workdir is already enforced by the shell
    # backend's `root_dir`.
    return create_deep_agent(
        model=model,
        backend=_bare_backend(configurable),
        tools=tools or None,
        skills=_skills(configurable),
    )


def _bare_backend(configurable: dict[str, object]) -> LocalShellBackend:
    """Build the shell backend the bare graphs run on, rooted at Harbor's workdir."""
    # Harbor runs each task in its own isolated container rooted at the workdir,
    # and tasks operate on the real sandbox paths, so path virtualization is
    # unnecessary here (isolation is the container's job). Pin virtual_mode=False
    # so the bare agent uses paths as-is rather than resolving against a virtual root.
    return LocalShellBackend(
        root_dir=_workdir(configurable),
        inherit_env=False,
        env={name: os.environ[name] for name in ("PATH", "HOME") if name in os.environ},
        virtual_mode=False,
    )


async def _task_tools(configurable: dict[str, object]) -> list[BaseTool]:
    """Return the task's MCP tools, plus `web_search` when its key is set."""
    tools = await _mcp_tools(configurable)
    search_tool = _web_search_tool()
    if search_tool is not None:
        tools.append(search_tool)
    return tools


class _Routes(NamedTuple):
    """Which tools one code mode variant gives the model and which it gives scripts."""

    hidden: frozenset[str]
    """Tool names the model cannot call directly."""

    script_tools: list[str | BaseTool] | None
    """Tool names scripts call as `tools.*`; `None` gives scripts none."""


def _code_mode_routes(routing: CodeModeRouting, task_tools: list[str]) -> _Routes:
    """Route the bare agent's tools for one code mode variant.

    Every variant but `ptc_only` gives scripts the Node-style `fs` for file work.

    - `mixed`: the model keeps every tool, and scripts get them too.
    - `routed`: each tool goes one way. File tools move into `fs`; `execute`
      and the task's tools stay direct only.
    - `code_only`: the model sees only `eval`, and scripts get every tool.
    - `fs_only`: no shell at all. The model sees `eval` and the task's tools,
      and scripts get `fs` and the task's tools.
    - `fs_mixed`: `fs_only` with the file tools also direct, so the model
      chooses between them and `eval`.
    - `ptc_only`: `fs_only` with the file tools in place of `fs`. Scripts call
      them as `tools.*` and get no `fs`.
    """
    if routing == "fs_only":
        return _Routes(_FILE_TOOLS | {"execute"}, [*task_tools] or None)
    if routing == "fs_mixed":
        return _Routes(frozenset({"execute"}), [*task_tools] or None)
    if routing == "ptc_only":
        return _Routes(_FILE_TOOLS | {"execute"}, [*sorted(_FILE_TOOLS), *task_tools])
    script_tools = ["execute", *task_tools]
    if routing == "mixed":
        return _Routes(frozenset(), [*script_tools])
    if routing == "routed":
        return _Routes(_FILE_TOOLS, None)
    return _Routes(_FILE_TOOLS | set(script_tools), [*script_tools])


def _register_no_task_profile(
    configurable: dict[str, object],
    hidden: frozenset[str],
    execute_description: str | None = None,
) -> None:
    """Drop the `task` subagent and hide `hidden` from the model, for this graph's model.

    `execute_description` replaces the default `execute` description when given.

    No code mode graph has `task`: hiding tools through a profile also hides them
    from the subagent, which never gets `eval`, and `task()` in scripts turns a
    run into subagent fan-out. `bare-no-task` is the baseline to compare against.
    A harness profile is process-wide and keyed by model; Harbor's runner builds
    only the selected graph, so one graph's profile never reaches another's run.
    """
    register_harness_profile(
        _model_name(configurable),
        HarnessProfile(
            excluded_tools=hidden,
            tool_description_overrides={"execute": execute_description}
            if execute_description
            else {},
            general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
        ),
    )


async def _make_code_mode_graph(
    config: dict[str, object] | None, routing: CodeModeRouting, *, freeform_input: bool = False
) -> object:
    """Build the bare graph with `eval`, routing tools as `routing` names.

    With `freeform_input`, an OpenAI Responses model sends the script as raw text.
    """
    configurable = _configurable(config)
    model = _build_model(configurable)
    tools = await _task_tools(configurable)
    routes = _code_mode_routes(routing, [tool.name for tool in tools])
    _register_no_task_profile(
        configurable, routes.hidden, _CODE_MODE_EXECUTE_DESCRIPTION if routes.hidden else None
    )
    interpreter = CodeInterpreterMiddleware(
        fs=routing != "ptc_only",
        ptc=routes.script_tools,
        max_result_chars=_CODE_MODE_MAX_RESULT_CHARS,
        freeform_input=freeform_input,
    )
    return create_deep_agent(
        model=model,
        backend=_bare_backend(configurable),
        tools=tools or None,
        skills=_skills(configurable),
        middleware=[interpreter],
    )


async def make_bare_no_task_graph(config: dict[str, object] | None = None) -> object:
    """Create the bare graph without the `task` tool, the code mode graphs' baseline.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    _register_no_task_profile(_configurable(config), frozenset())
    return await make_bare_graph(config)


_CHECKING_PROMPT = """Work like a careful engineer finishing a task for someone who is not watching.

- Before you change something the task says to keep the same, record how it is now, so you can compare afterward.
- Before an action you cannot undo, such as a final submission, a commit, or restarting a live service, gather every input it needs and confirm the new state will work first, for example by starting new code on a spare port.
- Before you finish, check each deliverable against each requirement in the task. Use a script or test where you can, not a reread of your own work. If a check fails, fix it and check again."""


async def make_bare_no_task_checks_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-no-task` with a short prompt about checking work before acting and finishing.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    configurable = _configurable(config)
    _register_no_task_profile(configurable, frozenset())
    tools = await _task_tools(configurable)
    return create_deep_agent(
        model=_build_model(configurable),
        backend=_bare_backend(configurable),
        tools=tools or None,
        skills=_skills(configurable),
        system_prompt=_CHECKING_PROMPT,
    )


_CODEX_TOOLS_NOTE = """

# Tools in this environment

The tools here differ from the ones named above. Run shell commands with `execute`, and read and change files with `read_file`, `write_file`, and `edit_file`. A tool named above that is not in your tool list is not available."""


def _codex_instructions() -> str:
    """Return Codex's gpt-6.2-sol system prompt from `codex_instructions.py` beside this file."""
    path = Path(__file__).with_name("codex_instructions.py")
    spec = importlib.util.spec_from_file_location("codex_instructions", path)
    if spec is None or spec.loader is None:
        msg = f"cannot load {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CODEX_GPT_6_2_SOL_INSTRUCTIONS


async def make_bare_no_task_codex_prompt_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-no-task` with Codex's gpt-6.2-sol system prompt and a note mapping its tool names.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    configurable = _configurable(config)
    _register_no_task_profile(configurable, frozenset())
    tools = await _task_tools(configurable)
    return create_deep_agent(
        model=_build_model(configurable),
        backend=_bare_backend(configurable),
        tools=tools or None,
        skills=_skills(configurable),
        system_prompt=_codex_instructions() + _CODEX_TOOLS_NOTE,
    )


async def make_bare_no_cat_hint_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-no-task` without the sentence preferring `read_file` over `cat`.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    _register_no_task_profile(_configurable(config), frozenset(), _NO_CAT_HINT_EXECUTE_DESCRIPTION)
    return await make_bare_graph(config)


async def make_bare_no_shell_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-no-task` without `execute`, so file tools are the only way in.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    _register_no_task_profile(_configurable(config), frozenset({"execute"}))
    return await make_bare_graph(config)


async def make_code_mixed_graph(config: dict[str, object] | None = None) -> object:
    """Create the bare graph plus `eval`, with every tool both direct and in code.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "mixed")


async def make_code_routed_graph(config: dict[str, object] | None = None) -> object:
    """Create the bare graph plus `eval`, with file work in code and the rest direct.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "routed")


async def make_code_fs_graph(config: dict[str, object] | None = None) -> object:
    """Create the bare graph with `eval` and `fs` and no shell, direct or in code.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "fs_only")


async def make_code_fs_freeform_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-code-fs` with the script sent as raw text on OpenAI Responses models.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "fs_only", freeform_input=True)


async def make_code_fs_mixed_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-code-fs` with the file tools also direct, beside `eval`.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "fs_mixed")


async def make_code_ptc_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-code-fs` with the file tools as `tools.*` in place of `fs`.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "ptc_only")


async def make_code_only_graph(config: dict[str, object] | None = None) -> object:
    """Create the bare graph with `eval` as the model's only tool.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "code_only")


async def make_code_only_freeform_graph(config: dict[str, object] | None = None) -> object:
    """Create `bare-code-only` with the script sent as raw text on OpenAI Responses models.

    Args:
        config: LangGraph runtime config, as for `make_bare_graph`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.
    """
    return await _make_code_mode_graph(config, "code_only", freeform_input=True)


def _mcp_connections(configurable: dict[str, object]) -> dict[str, Any]:
    """Build FastMCP connections from Harbor-forwarded servers.

    Harbor's LangGraph agent forwards the task environment's declared MCP servers
    via `configurable["mcp_servers"]` (a list of dicts shaped like Harbor's
    `MCPServerConfig`: `name`/`transport`/`url`/`command`/`args`). We
    connect only to those environment-declared servers, and only over remote
    transports.

    `stdio` servers are rejected on purpose: they carry a local `command`/
    `args` that `MCPAdapter` would execute inside the agent sandbox.
    Since the dataset (selectable via the workflow's `dataset_override`) controls
    this config, honoring `stdio` would let an untrusted dataset run arbitrary
    commands in CI. tau3-runtime is a remote `streamable-http` server, so only
    `streamable-http`/`sse` (URL-based) transports are allowed.

    Args:
        configurable: The graph's `configurable` mapping.

    Returns:
        A mapping of server name to a FastMCP connection dict, empty when no
        servers were forwarded.

    Raises:
        ValueError: If a server uses an unsupported (e.g. `stdio`) transport or
            lacks a URL.
        TypeError: If `mcp_servers` is not a list of mappings.
    """
    servers = configurable.get("mcp_servers")
    if not servers:
        return {}
    if not isinstance(servers, list):
        msg = "`configurable.mcp_servers` must be a list"
        raise TypeError(msg)

    connections: dict[str, Any] = {}
    for raw in servers:
        if not isinstance(raw, dict):
            msg = "Each entry in `configurable.mcp_servers` must be a mapping"
            raise TypeError(msg)
        server = cast("dict[str, Any]", raw)
        name = str(server["name"])
        transport = server.get("transport", "sse")
        if transport in ("streamable-http", "streamable_http"):
            transport = "http"
        if transport not in ("http", "sse"):
            msg = (
                f"MCP server {name!r} uses unsupported transport {transport!r}; "
                "only remote transports (streamable-http, sse) are allowed. "
                "stdio servers are rejected to avoid executing dataset-provided "
                "commands in the agent sandbox."
            )
            raise ValueError(msg)
        url = server.get("url")
        if not url:
            msg = f"MCP server {name!r} must declare a 'url' for transport {transport!r}"
            raise ValueError(msg)
        connections[name] = {"transport": transport, "url": url}
    return connections


async def _mcp_tools(configurable: dict[str, object]) -> list[BaseTool]:
    """Load tools from each MCP server Harbor forwarded for the task.

    Args:
        configurable: The graph's `configurable` mapping.

    Returns:
        The servers' tools, empty when no servers were forwarded.
    """
    tools: list[BaseTool] = []
    for name, connection in _mcp_connections(configurable).items():
        adapter = MCPAdapter({"mcpServers": {name: connection}})
        tools.extend(await adapter.list_tools())
    return tools


async def make_tau3_graph(config: dict[str, object] | None = None) -> object:
    """Create a conversational Deep Agents graph for tau3-bench (and tau2) tasks.

    Unlike the terminal-bench graphs, this attaches the task environment's
    `tau3-runtime` MCP tools (`start_conversation`, `send_message_to_user`,
    domain tools, ...) so the agent can converse with the simulated user. The MCP
    server connection comes from Harbor's forwarded `configurable["mcp_servers"]`;
    no URL is hardcoded.

    Args:
        config: LangGraph runtime config. Harbor passes the selected model in
            `configurable.model` and the task's MCP servers in
            `configurable.mcp_servers`.

    Returns:
        A compiled LangGraph graph invokable by Harbor's LangGraph runner.

    Raises:
        TypeError: If configurable values have unexpected types.
        ValueError: If no model name or MCP servers are provided.
    """
    configurable = _configurable(config)
    model = _build_model(configurable)
    tools = await _mcp_tools(configurable)
    if not tools:
        msg = (
            "tau3 graph requires MCP servers forwarded via "
            "`configurable['mcp_servers']`. Harbor's LangGraph agent must forward "
            "the task environment's MCP servers into the graph configurable; the "
            "pinned Harbor release does not yet do this, so run tau3 with a "
            "`harbor_package_override` that includes MCP-server forwarding until it "
            "ships in a release."
        )
        raise ValueError(msg)
    # No `system_prompt`: the tau3-runtime conversation protocol comes from the
    # MCP tools' server-advertised descriptions, without adding an authored base
    # prompt.
    return create_deep_agent(
        model=model,
        tools=tools,
    )
