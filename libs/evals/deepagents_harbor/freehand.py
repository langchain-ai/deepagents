"""Microsoft's Freehand harness, as the evals workflow runs it through Harbor.

Freehand ships its own Harbor adapter, which the workflow installs from a pinned
commit. This subclass changes three things:

- The adapter reads `reasoning_effort` as an agent kwarg but does not declare it
  in its capabilities, so Harbor rejects the kwarg before the run starts.
- The adapter prices every model at a flat $10/$1/$50 per M tokens; cost is left
  unpriced instead unless a run passes `pricing_per_token`.
- Freehand's Anthropic provider, the one that marks prompt-cache breakpoints,
  imports the `anthropic` SDK inside the task container, where it is not
  installed. With `provider=anthropic`, setup installs it next to Freehand's
  session directory, outside the task's Python, and links it beside Freehand's
  runtime, so only Freehand's process can import it.
"""

import shlex
from typing import Any

from freehand.integrations.harbor import (  # ty: ignore[unresolved-import]
    FreehandAgent as _FreehandAgent,
)
from harbor.agents.capabilities import AgentCapabilities
from harbor.environments.base import BaseEnvironment

_GET_PIP = "https://bootstrap.pypa.io/get-pip.py"
# The range Freehand itself declares: SDK 2.x changes how the API key is sent.
_ANTHROPIC_SPEC = shlex.quote("anthropic>=1.13,<2")


def _install_anthropic(deps: str) -> str:
    """Return a shell script that installs `anthropic` into *deps* with only the stdlib.

    The image may lack pip, curl and wget, so pip itself is bootstrapped into a
    sibling directory when missing.
    """
    target = shlex.quote(deps)
    pip_dir = shlex.quote(f"{deps}.pip")
    get_pip = shlex.quote(f"{deps}.get-pip.py")
    return f"""
set -e
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
if ! python3 -m pip --version >/dev/null 2>&1; then
  python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \\
    {_GET_PIP} {get_pip}
  python3 {get_pip} --quiet --target {pip_dir}
  export PYTHONPATH={pip_dir}
fi
python3 -m pip install --quiet --target {target} {_ANTHROPIC_SPEC}
"""


class FreehandAgent(_FreehandAgent):
    """Freehand's adapter, adjusted to run in the evals workflow."""

    capabilities = AgentCapabilities(reasoning_effort=True)

    def _config(self) -> dict[str, Any]:
        """Leave cost unpriced rather than at the adapter's flat placeholder prices."""
        config = super()._config()
        if "pricing_per_token" not in self.overrides:
            config["pricing_per_token"] = None
        return config

    async def setup(self, environment: BaseEnvironment) -> None:
        """Install the `anthropic` SDK for Freehand's Anthropic provider."""
        await super().setup(environment)
        if self.overrides.get("provider") != "anthropic":
            return
        # A sibling of the harness root: writable wherever the root is, and outside
        # the directory Harbor downloads after the run.
        deps = f"{self.root}.deps"
        script = _install_anthropic(deps)
        result = await environment.exec(f"sh -c {shlex.quote(script)} 2>&1")
        if result.return_code != 0:
            msg = f"freehand: could not install the anthropic SDK: {(result.stdout or '')[-800:]}"
            raise RuntimeError(msg)
        # Freehand runs `python3 src/agent.py`, so its src/ directory is first on
        # sys.path. Links keep the packages out of the harness dir Harbor downloads.
        src = shlex.quote(f"{self.root}/src")
        link = f'mkdir -p {src} && for f in {shlex.quote(deps)}/*; do ln -sfn "$f" {src}/; done'
        await environment.exec(f"sh -c {shlex.quote(link)}")
