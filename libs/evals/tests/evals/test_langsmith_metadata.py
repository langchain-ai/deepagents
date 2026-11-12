from __future__ import annotations

import pytest


@pytest.mark.langsmith
def test_langsmith_metadata_includes_agent_factory(request: pytest.FixtureRequest) -> None:
    metadata = request.getfixturevalue("langsmith_experiment_metadata")
    assert metadata["agent_factory"] == request.config.getoption(
        "--agent-factory")
