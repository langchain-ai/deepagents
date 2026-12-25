"""Whether Robin is turned on, asked without loading anything Robin needs.

The app asks this for every session, to decide what its command menu offers.
It lives apart from the code that talks to Robin so that a session on this
machine, which is nearly all of them, never loads that code to learn the answer
is no.
"""

from __future__ import annotations

HOW_TO_TURN_ON = (
    "Robin in dcode is experimental and off by default. Turn it on with "
    "DEEPAGENTS_CODE_ROBIN=1, or with `robin = true` under `[features]` in "
    "~/.deepagents/config.toml."
)
"""What to say when Robin is asked for and has not been turned on."""


def robin_enabled() -> bool:
    """Say whether the person turned Robin on.

    Returns:
        `True` when `features.robin` is set, through `DEEPAGENTS_CODE_ROBIN` or
            `[features].robin` in config.toml. A project `.env` cannot set it.
    """
    from deepagents_code.config import _ensure_bootstrap
    from deepagents_code.config_manifest import get_option
    from deepagents_code.configuration.resolver import get_config_resolver

    # `dcode robin` asks before anything else has loaded `~/.deepagents/.env`,
    # where the switch may be set.
    _ensure_bootstrap()
    option = get_option("features.robin")
    return option is not None and bool(get_config_resolver().get(option).value)
