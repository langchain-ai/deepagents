"""Opt-in tools for investigating previously recorded agent trajectories."""

import json
from collections.abc import Mapping
from http import HTTPStatus
from http.client import HTTPException, HTTPSConnection
from typing import TypeAlias

from langchain_core.tools import BaseTool, ToolException, tool

JsonValue: TypeAlias = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"

_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_QUESTIONS = 10


def _judge(api_key: str, workspace_id: str, trajectory: JsonValue, questions: dict[str, str]) -> dict[str, JsonValue]:
    body = json.dumps(
        {
            "model": "raven-1",
            "state": trajectory,
            "questions": {name: {"type": "noul", "instructions": text} for name, text in questions.items()},
        }
    )
    conn = HTTPSConnection("gateway.smith.langchain.com", timeout=90)
    try:
        conn.request(
            "POST", "/v1/systemone", body, {"Authorization": f"Bearer {api_key}", "X-Tenant-Id": workspace_id, "Content-Type": "application/json"}
        )
        response = conn.getresponse()
        if response.status != HTTPStatus.OK:
            msg = f"Raven request failed (HTTP {response.status})."
            raise ToolException(msg)
        raw = response.read(_MAX_RESPONSE_BYTES + 1)
    except (OSError, HTTPException) as exc:
        msg = "Raven request failed before a complete response was received."
        raise ToolException(msg) from exc
    finally:
        conn.close()
    return _parse_judgment(raw, questions)


def _parse_judgment(raw: bytes, questions: dict[str, str]) -> dict[str, JsonValue]:
    if len(raw) > _MAX_RESPONSE_BYTES:
        msg = "Raven response exceeded the tool limit."
        raise ToolException(msg)
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        msg = "Raven returned an invalid JSON response."
        raise ToolException(msg) from exc
    answers = result.get("answers") if isinstance(result, dict) else None
    if not isinstance(answers, dict) or answers.keys() != questions.keys():
        msg = "Raven did not return the requested judgments."
        raise ToolException(msg)
    return {"answers": answers, "usage": result.get("usage")}


def create_raven_trace_tool(*, trajectories: Mapping[str, JsonValue], api_key: str, workspace_id: str) -> BaseTool:
    """Create an on-demand Raven tool restricted to caller-supplied trajectories.

    !!! warning "Experimental"
        The tool sends the selected trajectory and questions to the US LangSmith LLM Gateway.

    Args:
        trajectories: Authorized snapshots in a Raven-supported format, by local label.
        api_key: Key for a LangSmith workspace with access to `raven-1`.
        workspace_id: LangSmith workspace ID to use for the request.

    Returns:
        A tool that can be supplied to `create_deep_agent(tools=...)`.
    """
    snapshots = dict(trajectories)

    @tool
    def judge_trajectory(trace: str, questions: dict[str, str]) -> dict[str, JsonValue]:
        """Ask one to ten named yes/no questions about an available trace and get evidence."""
        if trace not in snapshots:
            msg = "Trace is not in the authorized snapshot set."
            raise ToolException(msg)
        if not 1 <= len(questions) <= _MAX_QUESTIONS or any(not name.strip() or not text.strip() for name, text in questions.items()):
            msg = "Provide one to ten non-empty named questions."
            raise ToolException(msg)
        return _judge(api_key, workspace_id, snapshots[trace], questions)

    judge_trajectory.handle_tool_error = True
    return judge_trajectory
