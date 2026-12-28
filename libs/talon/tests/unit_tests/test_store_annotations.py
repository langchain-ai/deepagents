"""Runtime annotation compatibility for Talon stores."""

from pathlib import Path
from typing import get_type_hints

import pytest

from deepagents_talon import CronJobStore
from deepagents_talon.pairing import PairingStore
from deepagents_talon.tool_approvals import ToolApprovalStore


@pytest.mark.parametrize(
    ("store", "parameter"),
    [(CronJobStore, "cron_dir"), (PairingStore, "path"), (ToolApprovalStore, "path")],
)
def test_store_constructor_path_annotation(store: type, parameter: str) -> None:
    assert get_type_hints(store.__init__)[parameter] is Path
