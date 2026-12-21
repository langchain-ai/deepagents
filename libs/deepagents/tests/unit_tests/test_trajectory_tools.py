import json
from unittest.mock import MagicMock

from deepagents.trajectory_tools import create_raven_trace_tool


class TestRavenTraceTool:
    def test_returns_evidence_for_allowlisted_trace(self, monkeypatch):
        conn = MagicMock()
        response = conn.getresponse.return_value
        response.status = 200
        answer = {"noul": 0.98, "evidence": [{"text": "Done", "sources": [{"message": 0}]}]}
        response.read.return_value = json.dumps({"answers": {"complete": answer}, "usage": {"input_tokens": 80}}).encode()
        monkeypatch.setattr("deepagents.trajectory_tools.HTTPSConnection", MagicMock(return_value=conn))
        snapshot = [{"role": "ai", "content": "Done"}]
        tool = create_raven_trace_tool(trajectories={"A": snapshot}, api_key="test-key", workspace_id="test-workspace")

        assert tool.invoke({"trace": "A", "questions": {"complete": "Did the agent finish?"}}) == {
            "answers": {"complete": answer},
            "usage": {"input_tokens": 80},
        }
        method, path, body, headers = conn.request.call_args.args
        assert (method, path) == ("POST", "/v1/systemone")
        assert headers["Authorization"] == "Bearer test-key"
        assert headers["X-Tenant-Id"] == "test-workspace"
        assert json.loads(body) == {
            "model": "raven-1",
            "state": snapshot,
            "questions": {"complete": {"type": "noul", "instructions": "Did the agent finish?"}},
        }

    def test_rejects_unknown_trace_without_a_request(self, monkeypatch):
        connection = MagicMock()
        monkeypatch.setattr("deepagents.trajectory_tools.HTTPSConnection", connection)
        tool = create_raven_trace_tool(trajectories={}, api_key="test-key", workspace_id="test-workspace")

        assert tool.invoke({"trace": "unknown", "questions": {"complete": "Did the agent finish?"}}) == (
            "Trace is not in the authorized snapshot set."
        )
        connection.assert_not_called()

    def test_returns_safe_error_for_gateway_failure(self, monkeypatch):
        conn = MagicMock()
        response = conn.getresponse.return_value
        response.status = 403
        monkeypatch.setattr("deepagents.trajectory_tools.HTTPSConnection", MagicMock(return_value=conn))
        tool = create_raven_trace_tool(trajectories={"A": []}, api_key="test-key", workspace_id="test-workspace")

        assert tool.invoke({"trace": "A", "questions": {"complete": "Did the agent finish?"}}) == "Raven request failed (HTTP 403)."
        response.read.assert_not_called()
        conn.close.assert_called_once()
