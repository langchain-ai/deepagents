"""Microsoft's Freehand harness, as the evals workflow runs it through Harbor.

Freehand ships its own Harbor adapter, which the workflow installs from a pinned
commit. The adapter reads `reasoning_effort` as an agent kwarg but does not
declare it in its capabilities, so Harbor rejects the kwarg before the run
starts. This subclass declares it so runs can match the other harnesses' effort.
It also drops the adapter's flat placeholder prices unless a run passes its own.
"""

from typing import Any

from freehand.integrations.harbor import (  # ty: ignore[unresolved-import]
    FreehandAgent as _FreehandAgent,
)
from harbor.agents.capabilities import AgentCapabilities


class FreehandAgent(_FreehandAgent):
    """Freehand's adapter with `reasoning_effort` declared."""

    capabilities = AgentCapabilities(reasoning_effort=True)

    def _config(self) -> dict[str, Any]:
        """Leave cost unpriced rather than at the adapter's flat $10/$1/$50 per M tokens."""
        config = super()._config()
        if "pricing_per_token" not in self.overrides:
            config["pricing_per_token"] = None
        return config
