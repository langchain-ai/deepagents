"""Permission rules for every tool, keyed by tool name and argument values.

`FilesystemPermission` rules are enforced inside `FilesystemMiddleware` against
file paths. `ToolPermission` rules live in the same `permissions` list and are
enforced for any tool call:

- `deny` returns an error to the model before the tool runs.
- `interrupt` pauses the call for approval through the agent's
  `HumanInTheLoopMiddleware`.
- `allow` lets the call proceed and stops rule evaluation.

Rules of each kind resolve in declaration order and the first match wins.
The two kinds are evaluated independently: a tool `allow` cannot bypass a
filesystem `deny` enforced inside the file tool, and a call gated by an
interrupt rule of either kind pauses.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NotRequired, TypedDict, TypeGuard

from langchain.agents.middleware import InterruptOnConfig
from langchain.agents.middleware.types import AgentMiddleware
from langchain_core.messages import ToolMessage

from deepagents._tools import _tool_name
from deepagents.middleware._fs_interrupt import _build_interrupt_on_from_permissions
from deepagents.middleware.filesystem import FilesystemPermission

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from langchain.tools.tool_node import ToolCallRequest
    from langchain_core.tools import BaseTool
    from langgraph.types import Command

    from deepagents.backends.protocol import BackendProtocol

_Mode = Literal["allow", "deny", "interrupt"]
_MODES: tuple[_Mode, ...] = ("allow", "deny", "interrupt")
_APPROVAL_DECISIONS: tuple[Literal["approve", "edit", "reject", "respond"], ...] = ("approve", "edit", "reject", "respond")
"""Decisions offered on an interrupt, matching the filesystem-permission builder."""

_RULE_FIELDS = frozenset({"tool", "args", "mode"})


def _is_mode(value: object) -> TypeGuard[_Mode]:
    """Whether `value` is a supported permission mode."""
    return value in _MODES


class ToolPermission(TypedDict):
    """A permission rule for any tool call, matched by tool name and arguments.

    Rules are checked in declaration order and the first matching rule wins.
    A rule matches when `tool` equals the call's tool name (or is `*`) and every
    entry in `args` matches the corresponding argument's literal value.

    Matching is whole-value and literal: `*` matches zero or more characters,
    including `/`, and `?` matches exactly one character. Values are not parsed,
    normalized, or resolved, and an argument whose value is not a string never
    matches. A `deny` rule on a shell command therefore matches only the exact
    command string: `cd sub && git push` does not match a rule for `git push`.
    These rules are not a security boundary for compound shell commands.

    An `interrupt` rule with `tool="*"` covers the tools known when the agent is
    built (built-in tools, `tools=`, and tools declared by middleware). A tool
    exposed later at runtime needs a rule naming it exactly.
    """

    tool: str
    """Exact tool name, or `*` for every tool."""

    args: NotRequired[dict[str, str]]
    """Patterns on named tool arguments. All must match for the rule to apply."""

    mode: Literal["allow", "deny", "interrupt"]
    """Effect when a call matches:

    - `"allow"`: the call proceeds and later rules are skipped.
    - `"deny"`: the tool returns a permission-denied error without running.
    - `"interrupt"`: the call pauses for human approval via
        [`HumanInTheLoopMiddleware`][langchain.agents.middleware.HumanInTheLoopMiddleware].
    """


def _validate_tool_permission(rule: object) -> ToolPermission:
    """Validate one rule and return a normalized copy."""
    if not isinstance(rule, Mapping):
        msg = f"Tool permission rules must be mappings, got {type(rule).__name__}"
        raise TypeError(msg)
    if unknown := set(rule) - _RULE_FIELDS:
        expected = ", ".join(sorted(_RULE_FIELDS))
        msg = f"Tool permission has unknown field(s): {', '.join(sorted(map(str, unknown)))}; expected {expected}"
        raise ValueError(msg)
    tool = rule.get("tool")
    if not isinstance(tool, str) or not tool:
        msg = f"Tool permission 'tool' must be a non-empty string: {tool!r}"
        raise ValueError(msg)
    mode = rule.get("mode")
    if not _is_mode(mode):
        msg = f"Tool permission 'mode' must be 'allow', 'deny', or 'interrupt': {mode!r}"
        raise ValueError(msg)
    args: dict[str, str] = {}
    raw_args = rule.get("args")
    if raw_args is None:
        return ToolPermission(tool=tool, mode=mode)
    if not isinstance(raw_args, Mapping):
        msg = f"Tool permission 'args' must be a mapping of argument names to patterns: {raw_args!r}"
        raise TypeError(msg)
    for key, pattern in raw_args.items():
        if not isinstance(key, str) or not key:
            msg = f"Tool permission 'args' keys must be non-empty strings: {key!r}"
            raise ValueError(msg)
        if not isinstance(pattern, str):
            msg = f"Tool permission pattern for argument {key!r} must be a string: {pattern!r}"
            raise TypeError(msg)
        args[key] = pattern
    return ToolPermission(tool=tool, args=args, mode=mode)


def _wildcard_matches(pattern: str, value: str) -> bool:
    """Match a whole-value pattern where `*` and `?` are special.

    Every other character matches itself. The two-pointer walk backtracks only
    to the last `*`, so a pathological pattern cannot trigger regex
    backtracking.
    """
    pattern_index = value_index = 0
    star = -1
    resume = 0
    while value_index < len(value):
        char = pattern[pattern_index] if pattern_index < len(pattern) else ""
        if char == "?" or (char and char == value[value_index]):
            pattern_index += 1
            value_index += 1
        elif char == "*":
            star = pattern_index
            resume = value_index
            pattern_index += 1
        elif star != -1:
            pattern_index = star + 1
            resume += 1
            value_index = resume
        else:
            return False
    return all(char == "*" for char in pattern[pattern_index:])


@dataclass(frozen=True)
class _CompiledRule:
    """One tool permission rule prepared for repeated matching."""

    tool: str
    mode: _Mode
    args: tuple[tuple[str, str], ...]

    def matches(self, tool_name: str, args: Mapping[str, object]) -> bool:
        """Whether this rule applies to a call with these arguments."""
        if self.tool not in ("*", tool_name):
            return False
        for key, pattern in self.args:
            value = args.get(key)
            if not isinstance(value, str) or not _wildcard_matches(pattern, value):
                return False
        return True


def _compile_rule(rule: ToolPermission) -> _CompiledRule:
    return _CompiledRule(tool=rule["tool"], mode=rule["mode"], args=tuple(rule.get("args", {}).items()))


class _ToolRules:
    """Compiled tool permission rules with first-match resolution."""

    __slots__ = ("_rules",)

    def __init__(self, rules: Sequence[ToolPermission]) -> None:
        self._rules = tuple(_compile_rule(rule) for rule in rules)

    def decision(self, tool_name: str, args: Mapping[str, object]) -> _Mode:
        """Resolve the first matching rule; `allow` when none matches."""
        for rule in self._rules:
            if rule.matches(tool_name, args):
                return rule.mode
        return "allow"

    def interrupt_names(self, known_names: Collection[str]) -> set[str]:
        """Tool names that need an `interrupt_on` entry for these rules."""
        names = {rule.tool for rule in self._rules if rule.mode == "interrupt" and rule.tool != "*"}
        if any(rule.mode == "interrupt" and rule.tool == "*" for rule in self._rules):
            names.update(known_names)
        return names


def _split_permissions(
    permissions: Sequence[FilesystemPermission | ToolPermission] | None,
) -> tuple[list[FilesystemPermission], list[ToolPermission]]:
    """Split one declaration-ordered list into filesystem and tool rules."""
    filesystem: list[FilesystemPermission] = []
    tools: list[ToolPermission] = []
    for rule in permissions or ():
        if isinstance(rule, FilesystemPermission):
            filesystem.append(rule)
        else:
            tools.append(_validate_tool_permission(rule))
    return filesystem, tools


def _known_tool_names(
    tools: Sequence[BaseTool | Callable[..., object] | dict[str, Any]] | None = None,
    middleware: Iterable[AgentMiddleware[Any, Any, Any]] = (),
) -> set[str]:
    """Collect tool names exposed when the agent is built."""
    names = {name for tool in tools or () if (name := _tool_name(tool)) is not None}
    for entry in middleware:
        for tool in getattr(entry, "tools", ()) or ():
            name = _tool_name(tool)
            if name is not None:
                names.add(name)
    return names


class _ToolPermissionMiddleware(AgentMiddleware[Any, Any, Any]):
    """Deny matching tool calls before their handler runs.

    `interrupt` rules are enforced by `HumanInTheLoopMiddleware`; this
    middleware only applies the pre-execution `deny` decision.

    Args:
        rules: Validated tool permission rules.
    """

    def __init__(self, *, rules: Sequence[ToolPermission]) -> None:
        self._rules = _ToolRules(rules)

    def _rejection(self, request: ToolCallRequest) -> ToolMessage | None:
        """Build the error result for a call a deny rule matches."""
        raw_args = request.tool_call.get("args")
        args = raw_args if isinstance(raw_args, Mapping) else {}
        name = request.tool_call["name"]
        if self._rules.decision(name, args) != "deny":
            return None
        return ToolMessage(
            content=f"Error: permission denied for tool '{name}'",
            tool_call_id=request.tool_call["id"] or "",
            name=name,
            status="error",
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        """Reject denied calls instead of executing them."""
        return self._rejection(request) or handler(request)

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Async variant of `wrap_tool_call`."""
        return self._rejection(request) or await handler(request)


def _tool_when_predicate(rules: _ToolRules) -> Callable[[ToolCallRequest], bool]:
    """Build a `when` predicate that fires when the first matching rule interrupts."""

    def when(request: ToolCallRequest) -> bool:
        raw_args = request.tool_call.get("args")
        args = raw_args if isinstance(raw_args, Mapping) else {}
        return rules.decision(request.tool_call["name"], args) == "interrupt"

    return when


def _build_interrupt_on_from_tool_permissions(
    rules: Sequence[ToolPermission],
    tool_names: Collection[str],
) -> dict[str, InterruptOnConfig]:
    """Generate `interrupt_on` entries for interrupt-mode tool rules.

    The `when` predicate resolves the full rule list per call, so it skips a
    call the first matching rule allows or denies and no other rule can
    re-enable the interrupt.
    """
    compiled = _ToolRules(rules)
    names = compiled.interrupt_names(tool_names)
    if not names:
        return {}
    when = _tool_when_predicate(compiled)
    return {name: InterruptOnConfig(allowed_decisions=list(_APPROVAL_DECISIONS), when=when) for name in sorted(names)}


def _either_predicate(
    left: Callable[[ToolCallRequest], bool] | None,
    right: Callable[[ToolCallRequest], bool] | None,
) -> Callable[[ToolCallRequest], bool]:
    """OR two `when` predicates; a missing predicate means "always"."""
    if left is None or right is None:
        return lambda _request: True
    return lambda request: left(request) or right(request)


def _build_interrupt_on(
    filesystem_rules: Sequence[FilesystemPermission],
    tool_rules: Sequence[ToolPermission],
    tool_names: Collection[str],
    backend: BackendProtocol | None = None,
) -> dict[str, InterruptOnConfig]:
    """Build one `interrupt_on` mapping from filesystem and tool rules.

    A tool gated by both kinds of rule interrupts when either rule fires; the
    filesystem decision itself stays inside `FilesystemMiddleware`, so its
    `deny` remains authoritative.
    """
    filesystem = _build_interrupt_on_from_permissions(list(filesystem_rules), backend)
    tools = _build_interrupt_on_from_tool_permissions(tool_rules, tool_names)
    if not filesystem or not tools:
        return filesystem or tools
    merged = dict(filesystem)
    for name, config in tools.items():
        existing = merged.get(name)
        merged[name] = (
            config
            if existing is None
            else InterruptOnConfig(
                allowed_decisions=config["allowed_decisions"],
                when=_either_predicate(existing.get("when"), config.get("when")),
            )
        )
    return merged


def load_tool_permissions(path: str | Path) -> list[ToolPermission]:
    """Load `ToolPermission` rules from a JSON file.

    The file holds either a JSON array of rules or an object whose
    `permissions` field is that array. Rules keep their file order, which is
    their evaluation order.

    Args:
        path: File to read.

    Returns:
        The validated rules, in declaration order.

    Raises:
        ValueError: If the file does not contain valid JSON or holds an
            invalid rule.
        TypeError: If the file's shape or a rule field has the wrong type.
        OSError: If the file cannot be read.
    """
    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        msg = f"{source} is not valid JSON: {error}"
        raise ValueError(msg) from error
    entries = data.get("permissions") if isinstance(data, Mapping) else data
    if not isinstance(entries, list):
        msg = f"{source} must hold a JSON array of rules or an object with a 'permissions' array"
        raise TypeError(msg)
    rules: list[ToolPermission] = []
    for index, entry in enumerate(entries):
        try:
            rules.append(_validate_tool_permission(entry))
        except ValueError as error:
            msg = f"{source}: invalid rule at index {index}: {error}"
            raise ValueError(msg) from error
        except TypeError as error:
            msg = f"{source}: invalid rule at index {index}: {error}"
            raise TypeError(msg) from error
    return rules
