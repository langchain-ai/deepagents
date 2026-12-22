"""Unit tests for the startup tip widget."""

from typing import TYPE_CHECKING

from deepagents_code._env_vars import DISABLE_MOUSE_CONTROLS, HIDE_SPLASH_TIPS
from deepagents_code.tui.widgets.startup_tip import (
    _TIP_RESIZE,
    _active_tips,
    show_startup_tip,
)

if TYPE_CHECKING:
    import pytest


class TestStartupTip:
    """Tests for the bottom startup tip widget."""

    def test_show_startup_tip_defaults_to_true(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Startup tips are visible by default."""
        monkeypatch.delenv(HIDE_SPLASH_TIPS, raising=False)

        assert show_startup_tip() is True

    def test_hide_splash_tips_env_var_hides_tip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`HIDE_SPLASH_TIPS` disables the bottom tip widget."""
        monkeypatch.setenv(HIDE_SPLASH_TIPS, "1")

        assert show_startup_tip() is False

    def test_mouse_opt_out_omits_only_resize_tip(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Terminals without mouse controls still get the other tips."""
        tips = _active_tips()
        assert tips.pop(_TIP_RESIZE) > 0

        monkeypatch.setenv(DISABLE_MOUSE_CONTROLS, "1")

        assert _active_tips() == tips
