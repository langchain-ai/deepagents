"""Tests for replaying ATIF trajectories as LangSmith runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from harbor.models.job.config import RetryConfig
from harbor.trial.hooks import TrialEvent
from harbor_langsmith.plugin import LangSmithPlugin as BaseLangSmithPlugin

from deepagents_harbor.atif_runs import Parent, batches, build_runs, load_trial_logs
from deepagents_harbor.langsmith_plugin import LangSmithPlugin

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

START = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
PARENT = Parent(
    "agent", "root", "session", "20261130T120000000000Zroot.20261130T120000000000Zagent", START
)


def agent_step(
    step_id: int, ts: str, call_id: str, **extra: Any
) -> dict[str, Any]:  # step extras are free-form JSON
    return {
        "step_id": step_id,
        "source": "agent",
        "timestamp": ts,
        "message": "",
        "tool_calls": [
            {"tool_call_id": call_id, "function_name": "bash", "arguments": {"cmd": "ls"}}
        ],
        "observation": {"results": [{"source_call_id": call_id, "content": "ok"}]},
        "metrics": {
            "prompt_tokens": 100,
            "completion_tokens": 10,
            "cached_tokens": 60,
            "extra": {
                "cache_creation_input_tokens": 30,
                "cache_creation": {"ephemeral_5m_input_tokens": 30},
            },
        },
        "extra": extra,
    }


def write_trial(trial_dir: Path) -> None:
    steps = [
        {"step_id": 1, "source": "user", "timestamp": "2026-11-30T12:00:01Z", "message": "task"},
        agent_step(2, "2026-11-30T12:00:05Z", "main-call"),
        agent_step(3, "2026-11-30T12:00:20Z", "sub-call", is_sidechain=True, agent_id="a1"),
    ]
    agent = trial_dir / "agent"
    sessions = agent / "sessions" / "projects" / "-workspace"
    sessions.mkdir(parents=True)
    (agent / "trajectory.json").write_text(json.dumps({"steps": steps}))
    result = {
        "type": "user",
        "timestamp": "2026-11-30T12:00:09Z",
        "message": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "main-call"}],
        },
    }
    (sessions / "session.jsonl").write_text(json.dumps(result) + "\n")


def test_build_runs_carries_per_call_usage_and_groups_subagents(tmp_path: Path) -> None:
    write_trial(tmp_path)
    logs = load_trial_logs(tmp_path, "anthropic/claude-opus-5")
    assert logs is not None

    runs = build_runs(logs, PARENT)

    llm = next(r for r in runs if r["run_type"] == "llm")
    metadata = llm["extra"]["metadata"]
    assert metadata["ls_provider"] == "anthropic"
    assert metadata["ls_model_name"] == "claude-opus-5"
    assert metadata["usage_metadata"]["input_token_details"] == {
        "cache_read": 60,
        "cache_creation": 30,
        "ephemeral_5m_input_tokens": 30,
    }
    assert llm["inputs"]["messages"] == [{"role": "user", "content": "task"}]
    assert llm["start_time"] == "2026-11-30T12:00:01.000000Z"
    assert llm["parent_run_id"] == "agent"
    subagent = next(r for r in runs if r["name"] == "subagent")
    assert subagent["parent_run_id"] == "agent"
    sub_runs = [r for r in runs if r["parent_run_id"] == subagent["id"]]
    assert {r["run_type"] for r in sub_runs} == {"llm", "tool"}
    assert all(r["dotted_order"].startswith(subagent["dotted_order"] + ".") for r in sub_runs)


def test_llm_runs_use_the_step_model(tmp_path: Path) -> None:
    write_trial(tmp_path)
    trajectory = tmp_path / "agent" / "trajectory.json"
    data = json.loads(trajectory.read_text())
    data["steps"][2]["model_name"] = "claude-haiku-4-5"
    trajectory.write_text(json.dumps(data))
    logs = load_trial_logs(tmp_path, "anthropic/claude-opus-5")
    assert logs is not None

    runs = build_runs(logs, PARENT)

    models = {
        r["extra"]["metadata"]["atif_step_id"]: r["extra"]["metadata"]
        for r in runs
        if r["run_type"] == "llm"
    }
    assert models[2]["ls_model_name"] == "claude-opus-5"
    assert models[3]["ls_model_name"] == "claude-haiku-4-5"
    assert models[3]["ls_provider"] == "anthropic"


def test_tool_end_comes_from_session_log(tmp_path: Path) -> None:
    write_trial(tmp_path)
    logs = load_trial_logs(tmp_path, "claude-opus-5")
    assert logs is not None

    runs = build_runs(logs, PARENT)

    tool = next(r for r in runs if r["extra"]["metadata"].get("tool_call_id") == "main-call")
    assert tool["end_time"] == "2026-11-30T12:00:09.000000Z"
    # the subagent's first call starts after the main agent's tool finished
    sub_llm = next(r for r in runs if r["extra"]["metadata"].get("atif_step_id") == 3)
    assert sub_llm["start_time"] == "2026-11-30T12:00:09.000000Z"


def test_batches_split_by_size_and_keep_order() -> None:
    runs = [{"id": str(i), "pad": "x" * 50} for i in range(5)]

    chunks = list(batches(runs, limit=150))

    assert [r["id"] for chunk in chunks for r in chunk] == ["0", "1", "2", "3", "4"]
    assert all(len(chunk) <= 2 for chunk in chunks)


def plugin_event(
    trials_dir: Path,
    agent: str,
    kind: TrialEvent = TrialEvent.END,
    *errors: str,
    attempt_id: str = "a0",
) -> SimpleNamespace:
    config = SimpleNamespace(
        job_id="job",
        trial_name="t1",
        trials_dir=trials_dir,
        agent=SimpleNamespace(name=agent, model_name="anthropic/claude-opus-5"),
    )
    exceptions = [SimpleNamespace(exception_type=e) for e in errors]
    result = SimpleNamespace(recorded_exceptions=lambda: exceptions)
    return SimpleNamespace(
        event=kind,
        config=config,
        trial_name="t1",
        trial_id=attempt_id,
        task_name="tasks/t",
        result=result,
    )


def make_plugin(monkeypatch: pytest.MonkeyPatch) -> tuple[LangSmithPlugin, list[str]]:
    """A plugin whose base `_finish_trial` emits the usage run and closes the root."""
    plugin = LangSmithPlugin(dataset_name="d", experiment_name="e")
    plugin._experiment_id = "session"
    plugin._example_ids["t"] = "example"
    plugin._run_ids["t1"] = "root"
    plugin._run_started_at["t1"] = START
    plugin._phase_run_ids[("t1", TrialEvent.AGENT_START)] = "agent"
    plugin._phase_started_at[("t1", TrialEvent.AGENT_START)] = START
    calls: list[str] = []

    def request(_: object, method: str, path: str, json: dict[str, Any], **__: object) -> None:
        link = f" -> {json['reference_example_id']}" if "reference_example_id" in json else ""
        calls.append(f"{method} {path}{link}")

    def finish(self: LangSmithPlugin, event: object) -> None:
        self._emit_usage_run(event, "root", {})  # ty: ignore[invalid-argument-type]
        self._request("PATCH", "/runs/root", json={"outputs": {}}, ok_statuses={200})

    monkeypatch.setattr(BaseLangSmithPlugin, "_request", request)
    monkeypatch.setattr(BaseLangSmithPlugin, "_handle_event_sync", lambda *_: None)
    monkeypatch.setattr(BaseLangSmithPlugin, "_finish_trial", finish)
    monkeypatch.setattr(
        BaseLangSmithPlugin, "_emit_usage_run", lambda *_: calls.append("usage run")
    )
    return plugin, calls


def test_plugin_uploads_calls_and_skips_usage_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_trial(tmp_path / "t1")
    plugin, calls = make_plugin(monkeypatch)

    plugin._finish_trial(plugin_event(tmp_path, "claude-code"))  # ty: ignore[invalid-argument-type]

    assert calls == ["POST /runs/batch", "PATCH /runs/root -> example"]


def test_plugin_keeps_usage_run_without_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin, calls = make_plugin(monkeypatch)

    plugin._finish_trial(plugin_event(tmp_path, "codex"))  # ty: ignore[invalid-argument-type]

    assert calls == ["usage run", "PATCH /runs/root -> example"]


def test_plugin_leaves_self_traced_agents_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_trial(tmp_path / "t1")
    plugin, calls = make_plugin(monkeypatch)

    plugin._finish_trial(plugin_event(tmp_path, "langgraph"))  # ty: ignore[invalid-argument-type]

    assert calls == ["PATCH /runs/root -> example"]


def test_retried_attempt_gets_own_runs_and_only_kept_attempt_is_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin, calls = make_plugin(monkeypatch)
    plugin._retry = RetryConfig(max_retries=1, exclude_exceptions=set())
    start = plugin_event(tmp_path, "langgraph", TrialEvent.START)
    failed = plugin_event(tmp_path, "langgraph", TrialEvent.END, "EnvironmentStartTimeoutError")

    plugin._handle_event_sync(start)  # ty: ignore[invalid-argument-type]
    first_id = plugin._stable_uuid("job", "trial", "t1")
    plugin._finish_trial(failed)  # ty: ignore[invalid-argument-type]
    assert calls == ["PATCH /runs/root"]

    plugin._handle_event_sync(start)  # ty: ignore[invalid-argument-type]
    assert plugin._stable_uuid("job", "trial", "t1") != first_id
    plugin._finish_trial(failed)  # ty: ignore[invalid-argument-type]
    assert calls == ["PATCH /runs/root", "PATCH /runs/root -> example"]


async def test_job_end_warns_when_harbor_kept_an_attempt_predicted_to_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plugin, _ = make_plugin(monkeypatch)
    plugin._retry = RetryConfig(max_retries=1, exclude_exceptions=set())

    async def job_end(*_: object) -> None:
        pass

    monkeypatch.setattr(BaseLangSmithPlugin, "on_job_end", job_end)
    start = plugin_event(tmp_path, "langgraph", TrialEvent.START)
    failed = plugin_event(tmp_path, "langgraph", TrialEvent.END, "EnvironmentStartTimeoutError")
    plugin._handle_event_sync(start)  # ty: ignore[invalid-argument-type]
    plugin._finish_trial(failed)  # ty: ignore[invalid-argument-type]

    kept = SimpleNamespace(trial_name="t1", id="a0")
    await plugin.on_job_end(SimpleNamespace(trial_results=[kept]))  # ty: ignore[invalid-argument-type]

    assert "differ from Harbor's kept attempts for t1" in caplog.text


async def test_job_end_is_quiet_when_links_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    plugin, _ = make_plugin(monkeypatch)

    async def job_end(*_: object) -> None:
        pass

    monkeypatch.setattr(BaseLangSmithPlugin, "on_job_end", job_end)
    plugin._finish_trial(plugin_event(tmp_path, "langgraph"))  # ty: ignore[invalid-argument-type]

    kept = SimpleNamespace(trial_name="t1", id="a0")
    await plugin.on_job_end(SimpleNamespace(trial_results=[kept]))  # ty: ignore[invalid-argument-type]

    assert "differ" not in caplog.text
