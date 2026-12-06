"""Tests for the `/auth` prompt and manager screens."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import anyio
import pytest
from textual.app import App, ComposeResult
from textual.containers import Container
from textual.content import Content
from textual.widgets import (
    Collapsible,
    Input,
    OptionList,
    RadioButton,
    RadioSet,
    Static,
)

from deepagents_code import auth_store, model_config
from deepagents_code._paths import PATHS
from deepagents_code.config import get_glyphs
from deepagents_code.tui.widgets.auth import (
    _ENDPOINT_BY_REGION,
    PROVIDER_API_KEY_URLS,
    PROVIDER_DISPLAY_NAMES,
    AuthManagerScreen,
    AuthPromptScreen,
    AuthResult,
    Region,
    _is_safe_acquisition_url,
    _region_for_endpoint,
    provider_display_name,
    provider_short_name,
)
from deepagents_code.tui.widgets.codex_auth import CodexAuthScreen

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _restore_model_caches() -> Iterator[None]:
    """Reset model-config caches after tests that repoint `DEFAULT_CONFIG_PATH`.

    A few tests patch the config path to isolate base-URL resolution; clearing
    on teardown stops their throwaway config from leaking into later tests via
    the cached singleton.
    """
    yield
    model_config.clear_caches()


@pytest.fixture
def fake_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect the credential store into a temp directory."""
    state_dir = tmp_path / ".state"
    monkeypatch.setattr("deepagents_code.model_config.DEFAULT_STATE_DIR", state_dir)
    return state_dir


class _AuthHostApp(App[None]):
    """Minimal host app for pushing the auth screens."""

    def __init__(self) -> None:
        super().__init__()
        self._environment_mutation_lock = asyncio.Lock()
        self.prompt_result: AuthResult | None = None
        self.prompt_dismissed = False
        self.credential_saved_count = 0
        self.credential_deleted_count = 0
        self.last_saved_provider: str | None = None
        self.last_deleted_provider: str | None = None

    async def _reload_settings_from_environment_serialized(self) -> list[str]:
        """Use the production reload core while modeling its app-level lock."""
        from deepagents_code.app import DeepAgentsApp

        async with self._environment_mutation_lock:
            return await DeepAgentsApp._reload_settings_from_environment()

    def compose(self) -> ComposeResult:
        """Render a placeholder root."""
        yield Container(id="main")

    def show_prompt(
        self,
        provider: str,
        env_var: str | None,
        *,
        reason: str | None = None,
        allow_empty_submit: bool = False,
        input_placeholder: str | None = None,
        submit_label: str | None = None,
        show_cancel_hint: bool = True,
    ) -> None:
        """Push the prompt and capture the dismissal result."""

        def handle(result: AuthResult | None) -> None:
            self.prompt_result = result
            self.prompt_dismissed = True

        self.push_screen(
            AuthPromptScreen(
                provider,
                env_var,
                reason=reason,
                allow_empty_submit=allow_empty_submit,
                input_placeholder=input_placeholder,
                submit_label=submit_label,
                show_cancel_hint=show_cancel_hint,
            ),
            handle,
        )

    def show_manager(self, *, initial_provider: str | None = None) -> None:
        """Push the manager screen."""
        self.push_screen(AuthManagerScreen(initial_provider=initial_provider))

    def on_auth_manager_screen_credential_saved(
        self, event: AuthManagerScreen.CredentialSaved
    ) -> None:
        """Record credential-save notifications from the manager."""
        self.credential_saved_count += 1
        self.last_saved_provider = event.provider

    def on_auth_manager_screen_credential_deleted(
        self, event: AuthManagerScreen.CredentialDeleted
    ) -> None:
        """Record credential-delete notifications from the manager."""
        self.credential_deleted_count += 1
        self.last_deleted_provider = event.provider


class TestCodexAuthScreen:
    """Behavioral tests for ChatGPT sign-in modal helpers."""

    @pytest.mark.parametrize("opened_in_browser", [True, False])
    async def test_browser_url_disclosure(
        self, monkeypatch: pytest.MonkeyPatch, opened_in_browser: bool
    ) -> None:
        """Hide the fallback URL until requested unless browser launch fails."""
        url = "https://example.com/authorize?state=[test]"

        async def login(screen: CodexAuthScreen) -> None:
            screen.on_authorize_url(url, opened_in_browser)
            await asyncio.Event().wait()

        monkeypatch.setattr(CodexAuthScreen, "_run_login", login)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            screen = CodexAuthScreen()
            app.push_screen(screen)
            await pilot.pause()
            disclosure = screen.query_one(Collapsible)
            label = screen.query_one("#codex-auth-url", Static)
            assert disclosure.collapsed is opened_in_browser
            assert label.region.height == (0 if opened_in_browser else 1)
            content = label.render()
            assert isinstance(content, Content)
            assert str(content) == url
            assert content.get_style_at_offset(0).link == url
            await pilot.press("enter")
            await pilot.pause()
            assert disclosure.collapsed is not opened_in_browser
            assert label.region.height == (1 if opened_in_browser else 0)
            await pilot.press("escape")
            await pilot.pause()
            assert app.screen is not screen

    def test_link_hover_uses_pointer(self) -> None:
        """Hovering the inline authorize link sets a pointer cursor."""
        screen = CodexAuthScreen()
        link_event = SimpleNamespace(style=SimpleNamespace(link="https://example.com"))
        screen.on_mouse_move(link_event)  # ty: ignore[invalid-argument-type]
        assert screen.styles.pointer == "pointer"
        screen.on_leave()
        assert screen.styles.pointer == "default"


@pytest.mark.usefixtures("fake_state_dir")
class TestAuthPromptScreen:
    """Behavioral tests for the API-key prompt."""

    def test_provider_key_urls_point_at_login_or_key_pages(self) -> None:
        """Built-in key links route users directly to current provider key pages."""
        assert (
            PROVIDER_API_KEY_URLS["anthropic"]
            == "https://platform.claude.com/login?returnTo=%2Fsettings%2Fkeys"
        )
        assert (
            PROVIDER_API_KEY_URLS["cohere"]
            == "https://dashboard.cohere.com/welcome/login?redirect_uri=%2Fapi-keys"
        )
        assert (
            PROVIDER_API_KEY_URLS["baseten"]
            == "https://docs.baseten.co/organization/api-keys"
        )
        assert (
            PROVIDER_API_KEY_URLS["fireworks"]
            == "https://app.fireworks.ai/settings/users/api-keys"
        )
        assert PROVIDER_API_KEY_URLS["google_genai"] == (
            "https://aistudio.google.com/api-keys"
        )
        assert PROVIDER_API_KEY_URLS["huggingface"] == (
            "https://huggingface.co/login?next=%2Fsettings%2Ftokens"
        )
        assert PROVIDER_API_KEY_URLS["ibm"] == "https://cloud.ibm.com/iam/apikeys"
        assert (
            PROVIDER_API_KEY_URLS["litellm"]
            == "https://docs.litellm.ai/docs/proxy/virtual_keys"
        )
        assert PROVIDER_API_KEY_URLS["meta"] == "https://dev.meta.ai/api-keys/"
        assert (
            PROVIDER_API_KEY_URLS["openrouter"]
            == "https://openrouter.ai/workspaces/default/keys"
        )

    def test_provider_metadata_maps_reference_known_providers(self) -> None:
        """Map keys stay in sync with real providers so none silently never resolve."""
        # Services (e.g. LangSmith tracing) may carry a display name and key URL
        # but live in SERVICE_API_KEY_ENV rather than PROVIDER_API_KEY_ENV.
        known = (
            set(model_config.PROVIDER_API_KEY_ENV)
            | set(model_config.SERVICE_API_KEY_ENV)
            | {model_config.CODEX_PROVIDER}
        )
        assert set(PROVIDER_DISPLAY_NAMES) <= known
        # Codex uses ChatGPT login, not an API-key page, so it has no key URL.
        assert set(PROVIDER_API_KEY_URLS) <= (
            set(model_config.PROVIDER_API_KEY_ENV)
            | set(model_config.SERVICE_API_KEY_ENV)
        )

    def test_langsmith_service_has_display_name_and_key_url(self) -> None:
        """LangSmith tracing surfaces a branded label and a key-acquisition URL."""
        assert PROVIDER_DISPLAY_NAMES[model_config.LANGSMITH_SERVICE] == (
            "LangSmith (tracing)"
        )
        assert PROVIDER_API_KEY_URLS[model_config.LANGSMITH_SERVICE] == (
            "https://smith.langchain.com/settings"
        )

    def test_every_known_provider_has_a_display_name(self) -> None:
        """A new provider can't ship without a branded `/auth` label.

        The title-cased fallback would otherwise mask the omission silently, so
        this pins the reverse direction: every canonical provider must appear in
        `PROVIDER_DISPLAY_NAMES`.
        """
        assert set(model_config.PROVIDER_API_KEY_ENV) <= set(PROVIDER_DISPLAY_NAMES)

    def test_providers_without_key_url_are_intentionally_omitted(self) -> None:
        """Only providers with no self-serve key page may skip `PROVIDER_API_KEY_URLS`.

        `azure_openai` keys live on a per-resource page (special-cased in the
        instructions), while both Vertex providers use application-default
        credentials rather than an API-key page. Any other omission is an
        oversight that should fail here rather than ship a generic docs link.
        """
        no_self_serve_key_page = {
            "azure_openai",
            "google_anthropic_vertex",
            "google_vertexai",
        }
        missing = set(model_config.PROVIDER_API_KEY_ENV) - set(PROVIDER_API_KEY_URLS)
        assert missing == no_self_serve_key_page

    def test_display_name_falls_back_to_title_cased_key(self) -> None:
        """Unmapped provider keys degrade to a readable title-cased label."""
        assert provider_display_name("acme_gateway") == "Acme Gateway"

    def test_config_display_name_overrides_builtin_map(self) -> None:
        """A configured `display_name` wins over the built-in label.

        Pins the resolution order (config > built-in map) so reordering the
        `or` chain in `provider_display_name` would fail a test instead of
        silently shadowing user config.
        """
        config = model_config.ModelConfig(
            providers={"openai": {"display_name": "Custom OpenAI"}}
        )
        assert provider_display_name("openai", config) == "Custom OpenAI"
        # Without the override, resolution falls through to the built-in map.
        empty = model_config.ModelConfig()
        builtin_label = PROVIDER_DISPLAY_NAMES["openai"]
        assert provider_display_name("openai", empty) == builtin_label

    def test_short_name_uses_builtin_brand_map(self) -> None:
        """A provider with a verbose display name gets its compact brand."""
        empty = model_config.ModelConfig()
        assert provider_short_name("openai_codex", empty) == "OpenAI Codex"

    def test_short_name_falls_back_to_display_name(self) -> None:
        """Providers without a brand override reuse the display name."""
        empty = model_config.ModelConfig()
        assert provider_short_name("openai", empty) == PROVIDER_DISPLAY_NAMES["openai"]
        # Unmapped keys degrade through display-name resolution to title case.
        assert provider_short_name("acme_gateway", empty) == "Acme Gateway"

    def test_config_short_name_overrides_builtin_map(self) -> None:
        """A configured `short_name` wins over the built-in brand map.

        Pins the resolution order (config > built-in map > display name) so
        reordering the `or` chain in `provider_short_name` fails a test.
        """
        config = model_config.ModelConfig(
            providers={"openai_codex": {"short_name": "Codex"}}
        )
        assert provider_short_name("openai_codex", config) == "Codex"

    def test_is_safe_acquisition_url_rejects_non_http_schemes(self) -> None:
        """Only http/https URLs are eligible to render as clickable links."""
        assert _is_safe_acquisition_url("https://example.com/keys") is True
        assert _is_safe_acquisition_url("http://example.com/keys") is True
        assert _is_safe_acquisition_url("javascript:alert(1)") is False
        assert _is_safe_acquisition_url("file:///etc/passwd") is False
        assert _is_safe_acquisition_url("not a url") is False

    async def test_input_is_password_masked(self) -> None:
        """The key input is masked so the secret never echoes."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            assert app.screen.query_one("#auth-prompt-input", Input).password is True

    async def test_provider_instructions_precede_advanced_details(self) -> None:
        """The default prompt starts with acquisition guidance, not env precedence."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            storage_note = app.screen.query_one("#auth-prompt-storage-note", Static)
            key_meta = app.screen.query_one("#auth-prompt-key-meta", Static)
            base_url_label = app.screen.query_one("#auth-prompt-base-url-label", Static)
            base_url = app.screen.query_one("#auth-prompt-base-url", Input)
            toggle = app.screen.query_one("#auth-prompt-advanced-toggle", Static)
            assert "Sign in to Anthropic" in str(instructions.content)
            assert "create or copy an API key" in str(instructions.content)
            assert "Anthropic key page" in str(instructions.content)
            assert "dcode stores the above key locally" in str(storage_note.content)
            assert "Advanced (F2)" in str(toggle.content)
            assert base_url_label.display is False
            assert "Base URL override" in str(base_url_label.content)
            assert base_url.placeholder == "Base URL"
            assert key_meta.display is False
            assert base_url.display is False

    async def test_env_resolved_key_is_called_out_in_prompt(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Opening a provider with env auth shows the current credential source."""
        monkeypatch.delenv("DEEPAGENTS_CODE_OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "from-env")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            title = app.screen.query_one(".auth-prompt-title", Static)
            status = app.screen.query_one("#auth-prompt-env-status", Static)
            assert get_glyphs().checkmark in str(title.content)
            assert "Replace key for OpenAI" in str(title.content)
            assert "set from environment variable OPENAI_API_KEY" in str(status.content)
            assert "use a different key for dcode" in str(status.content)
            content = cast("Content", status.content)
            assert any("$success" in str(span.style) for span in content.spans)

    async def test_prefixed_env_key_status_notes_it_is_already_scoped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prefixed env auth doesn't invite users to scope the key again."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("DEEPAGENTS_CODE_OPENAI_API_KEY", "from-prefixed")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            title = app.screen.query_one(".auth-prompt-title", Static)
            status = app.screen.query_one("#auth-prompt-env-status", Static)
            text = str(status.content)
            assert get_glyphs().warning in str(title.content)
            assert "DEEPAGENTS_CODE_OPENAI_API_KEY" in text
            assert "scoped env var takes priority" in text
            assert "saved key will be used only when" in text
            assert "DEEPAGENTS_CODE_OPENAI_API_KEY is unset" in text
            assert "use a different key" not in text
            content = cast("Content", status.content)
            assert any("$warning" in str(span.style) for span in content.spans)

    async def test_prefixed_env_key_status_shows_when_stored_key_exists(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A scoped env override is shown even when stored auth exists."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("DEEPAGENTS_CODE_OPENAI_API_KEY", "from-prefixed")
        auth_store.set_stored_key("openai", "from-store")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            title = app.screen.query_one(".auth-prompt-title", Static)
            status = app.screen.query_one("#auth-prompt-env-status", Static)
            text = str(status.content)
            assert get_glyphs().warning in str(title.content)
            assert "Replace key for OpenAI (stored)" in str(title.content)
            assert "DEEPAGENTS_CODE_OPENAI_API_KEY" in text
            assert "scoped env var takes priority" in text
            assert "saved key will be used only when" in text

    async def test_azure_instructions_name_resource_keys_page(self) -> None:
        """Azure keys live on a resource-specific Keys and Endpoint page."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("azure_openai", "AZURE_OPENAI_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            text = str(instructions.content)
            assert "Find your key in your Azure OpenAI resource" in text
            assert "Keys and Endpoint page" in text
            assert "Sign in to Azure OpenAI" not in text

    async def test_openai_instructions_name_minimum_key_permissions(self) -> None:
        """OpenAI keys note the minimum Restricted scopes Deep Agents Code needs."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            text = str(instructions.content)
            assert "Sign in to OpenAI" in text
            assert "create or copy an API key" in text
            assert "Minimum permissions needed" in text
            assert "under Model capabilities" in text
            assert "Write access to Responses (/v1/responses)" in text
            assert "For older models" in text
            assert "Request access to Chat completions (/v1/chat/completions)" in text

    async def test_anthropic_instructions_warn_against_subscription_plans(
        self,
    ) -> None:
        """Anthropic keys note subscription plans don't work for API calls."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            text = str(instructions.content)
            assert "Sign in to Anthropic" in text
            assert "create or copy an API key" in text
            assert "Subscription plans (Claude Pro/Max, Claude Code) cannot be" in text
            assert "pay-as-you-go billing" in text

    async def test_provider_instructions_use_config_metadata(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Configured arbitrary providers can customize auth instructions."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.my_gateway]
display_name = "My Gateway"
api_key_url = "https://gateway.example/keys"
models = ["my-model"]
api_key_env = "MY_GATEWAY_API_KEY"
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("my_gateway", "MY_GATEWAY_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            assert "Sign in to My Gateway" in str(instructions.content)
            assert "My Gateway key page" in str(instructions.content)

    async def test_unmapped_provider_links_to_setup_docs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Providers with no key page point at setup docs, not a key link."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.my_gateway]
models = ["my-model"]
api_key_env = "MY_GATEWAY_API_KEY"
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("my_gateway", "MY_GATEWAY_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            text = str(instructions.content)
            assert "Sign in to My Gateway" in text
            assert "My Gateway setup docs" in text
            assert "key page" not in text

    async def test_unsafe_configured_key_url_is_not_rendered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-http `api_key_url` is dropped rather than rendered as a link."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.my_gateway]
display_name = "My Gateway"
api_key_url = "javascript:alert(1)"
models = ["my-model"]
api_key_env = "MY_GATEWAY_API_KEY"
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("my_gateway", "MY_GATEWAY_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            content = cast("Content", instructions.content)
            assert "javascript:" not in str(content)
            # The malformed URL is dropped, so no clickable link survives.
            assert not any("javascript" in str(span.style) for span in content.spans)
            # With the configured URL rejected and no built-in entry, it falls
            # back to the setup-docs link.
            assert "My Gateway setup docs" in str(content)

    async def test_unsafe_configured_key_url_surfaces_notice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rejected `api_key_url` is surfaced in the UI, not just the log."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.my_gateway]
display_name = "My Gateway"
api_key_url = "javascript:alert(1)"
models = ["my-model"]
api_key_env = "MY_GATEWAY_API_KEY"
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("my_gateway", "MY_GATEWAY_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            text = str(instructions.content)
            assert "configured api_key_url was ignored" in text
            assert "unsupported URL scheme" in text

    async def test_anthropic_notice_and_rejected_url_notice_coexist(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Provider-specific and rejected-URL notices both render when both fire."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.anthropic]
api_key_url = "javascript:alert(1)"
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            instructions = app.screen.query_one("#auth-prompt-key-instructions", Static)
            text = str(instructions.content)
            assert "Subscription plans (Claude Pro/Max, Claude Code) cannot be" in text
            assert "configured api_key_url was ignored" in text

    async def test_f2_toggles_advanced_details(self) -> None:
        """Advanced endpoint and env-var details are hidden behind F2."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            assert app.screen.query_one("#auth-prompt-key-meta", Static).display is True
            assert (
                app.screen.query_one("#auth-prompt-base-url-label", Static).display
                is True
            )
            assert app.screen.query_one("#auth-prompt-base-url", Input).display is True
            await pilot.press("f2")
            await pilot.pause()
            key_meta = app.screen.query_one("#auth-prompt-key-meta", Static)
            base_url_label = app.screen.query_one("#auth-prompt-base-url-label", Static)
            base_url = app.screen.query_one("#auth-prompt-base-url", Input)
            assert key_meta.display is False
            assert base_url_label.display is False
            assert base_url.display is False

    async def test_mouse_move_without_widget_does_not_crash(self) -> None:
        """Mouse moves over empty modal space still reset the pointer safely."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            event = SimpleNamespace(style=SimpleNamespace(link=None), widget=None)
            screen = app.screen
            if not isinstance(screen, AuthPromptScreen):
                pytest.fail(f"expected AuthPromptScreen, got {type(screen).__name__}")
            screen.on_mouse_move(event)  # ty: ignore[invalid-argument-type]
            assert screen.styles.pointer == "default"

    async def test_click_toggles_advanced_details(self) -> None:
        """Clicking the disclosure row opens Advanced settings."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.click("#auth-prompt-advanced-toggle")
            await pilot.pause()
            assert app.screen.query_one("#auth-prompt-key-meta", Static).display is True
            assert (
                app.screen.query_one("#auth-prompt-base-url-label", Static).display
                is True
            )
            assert app.screen.query_one("#auth-prompt-base-url", Input).display is True

    async def test_collapsing_advanced_restores_key_input_focus(self) -> None:
        """Collapsing Advanced returns focus to the key input for fast entry."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.press("f2")  # expand
            await pilot.pause()
            await pilot.press("f2")  # collapse
            await pilot.pause()
            key_input = app.screen.query_one("#auth-prompt-input", Input)
            assert app.screen.focused is key_input

    async def test_link_and_toggle_hover_use_pointer(self) -> None:
        """A pointer shows over links and the Advanced row; leaving resets it."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            screen = app.screen
            if not isinstance(screen, AuthPromptScreen):
                pytest.fail(f"expected AuthPromptScreen, got {type(screen).__name__}")
            toggle = screen.query_one("#auth-prompt-advanced-toggle", Static)
            link_event = SimpleNamespace(
                style=SimpleNamespace(link="https://example.com"), widget=None
            )
            screen.on_mouse_move(link_event)  # ty: ignore[invalid-argument-type]
            assert screen.styles.pointer == "pointer"
            toggle_event = SimpleNamespace(
                style=SimpleNamespace(link=None), widget=toggle
            )
            screen.on_mouse_move(toggle_event)  # ty: ignore[invalid-argument-type]
            assert screen.styles.pointer == "pointer"
            screen.on_leave()
            assert screen.styles.pointer == "default"

    async def test_existing_base_url_expands_advanced_by_default(self) -> None:
        """Stored endpoint values remain visible when replacing a key."""
        auth_store.set_stored_key(
            "openai", "sk-existing", base_url="https://proxy.example/v1"
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            base_url_label = app.screen.query_one("#auth-prompt-base-url-label", Static)
            base_url = app.screen.query_one("#auth-prompt-base-url", Input)
            assert base_url_label.display is True
            assert base_url.display is True
            assert base_url.value == "https://proxy.example/v1"

    async def test_existing_project_expands_advanced_by_default(self) -> None:
        """A stored LangSmith project keeps the advanced section visible."""
        auth_store.set_stored_key("langsmith", "lsv2_existing", project="my-app")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            project_label = app.screen.query_one("#auth-prompt-project-label", Static)
            project_input = app.screen.query_one("#auth-prompt-project", Input)
            assert project_label.display is True
            assert project_input.display is True
            assert project_input.value == "my-app"

    async def test_paste_and_submit_persists(self) -> None:
        """Submitting a non-empty value writes to the store and dismisses True."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            inp = app.screen.query_one("#auth-prompt-input", Input)
            inp.value = "sk-ant-test-12345"
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_dismissed is True
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_key("anthropic") == "sk-ant-test-12345"

    async def test_successful_save_notifies_with_provider_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A successful save surfaces a confirmation toast naming the provider."""
        # `openai` resolves to "OpenAI" via the built-in display-name map but
        # would title-case to "Openai" via the bare fallback, so asserting on it
        # proves the label is resolved through `provider_display_name` rather
        # than the raw provider key.
        notices: list[tuple[str, str | None, bool]] = []

        def _capture_notify(
            message: str,
            *_args: object,
            severity: str | None = None,
            markup: bool = True,
            **_kwargs: object,
        ) -> None:
            notices.append((str(message), severity, markup))

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "sk-test"
            await pilot.press("enter")
            await pilot.pause()

        assert app.prompt_result is AuthResult.SAVED
        # `markup=False` is load-bearing: a user-configured display name can
        # contain Textual markup metacharacters (e.g. `[`), so the toast must not
        # interpret its interpolated label as markup.
        assert (
            "Successfully saved key for OpenAI.",
            "information",
            False,
        ) in notices

    async def test_langsmith_save_notifies_with_service_label(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The save toast fires on the service path with the service's label."""
        notices: list[tuple[str, str | None, bool]] = []

        def _capture_notify(
            message: str,
            *_args: object,
            severity: str | None = None,
            markup: bool = True,
            **_kwargs: object,
        ) -> None:
            notices.append((str(message), severity, markup))

        # Stub the tracing activation so the test stays hermetic (no process
        # env mutation); the toast runs immediately after it on the LangSmith
        # branch, so the branch is still exercised end to end.
        monkeypatch.setattr(
            "deepagents_code.tui.widgets.auth.apply_stored_langsmith_auth",
            lambda **_kwargs: None,
        )

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            await pilot.press("enter")
            await pilot.pause()

        assert app.prompt_result is AuthResult.SAVED
        # "LangSmith (tracing)" carries a parenthetical the bare provider key
        # never would, proving the service branch resolves its label through
        # `provider_display_name` rather than echoing "langsmith".
        assert (
            "Successfully saved key for LangSmith (tracing).",
            "information",
            False,
        ) in notices

    async def test_langsmith_submit_applies_tracing_env_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Saving LangSmith auth activates tracing in the running process."""
        import os

        for var in (
            "LANGSMITH_API_KEY",
            "LANGSMITH_TRACING",
            "LANGCHAIN_TRACING_V2",
            "LANGSMITH_PROJECT",
            "DEEPAGENTS_CODE_LANGSMITH_API_KEY",
            "DEEPAGENTS_CODE_LANGSMITH_TRACING",
            "DEEPAGENTS_CODE_LANGSMITH_PROJECT",
        ):
            monkeypatch.delenv(var, raising=False)

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            await pilot.press("enter")
            await pilot.pause()

        assert app.prompt_result is AuthResult.SAVED
        assert os.environ["LANGSMITH_API_KEY"] == "lsv2_live"
        assert os.environ["LANGSMITH_TRACING"] == "true"

    async def test_langsmith_prompt_renders_region_selector(self) -> None:
        """The LangSmith prompt shows a region selector defaulting to US."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            region = app.screen.query_one("#auth-prompt-region", RadioSet)
            assert region.display is True
            us = app.screen.query_one("#auth-region-us", RadioButton)
            assert us.value is True
            # The custom URL field stays hidden until Custom is chosen.
            assert app.screen.query_one("#auth-prompt-base-url", Input).display is False

    async def test_langsmith_eu_region_saves_eu_endpoint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Choosing the Europe region stores the canonical EU endpoint."""
        from deepagents_code.config import LANGSMITH_EU_ENDPOINT

        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-region-eu", RadioButton).value = True
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_base_url("langsmith") == LANGSMITH_EU_ENDPOINT

    async def test_langsmith_custom_region_reveals_input_and_validates(self) -> None:
        """Custom reveals the URL field and rejects a non-http(s) value."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-region-custom", RadioButton).value = True
            await pilot.pause()
            custom = app.screen.query_one("#auth-prompt-base-url", Input)
            assert custom.display is True
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            custom.value = "ftp://nope.example.com"
            await pilot.press("enter")
            await pilot.pause()
            assert app.prompt_dismissed is False
            error = app.screen.query_one("#auth-prompt-error", Static)
            assert "http(s)" in str(error.render())
            assert auth_store.get_stored_key("langsmith") is None
            # A valid URL now saves the pair.
            custom.value = "https://langsmith.internal.example.com"
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert (
            auth_store.get_stored_base_url("langsmith")
            == "https://langsmith.internal.example.com"
        )

    async def test_langsmith_existing_eu_endpoint_preselects_region(self) -> None:
        """Reopening with a stored EU endpoint preselects the Europe region."""
        from deepagents_code.config import LANGSMITH_EU_ENDPOINT

        auth_store.set_stored_key(
            "langsmith", "lsv2_existing", base_url=LANGSMITH_EU_ENDPOINT
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            eu = app.screen.query_one("#auth-region-eu", RadioButton)
            assert eu.value is True

    async def test_langsmith_existing_custom_endpoint_preselects_and_prefills(
        self,
    ) -> None:
        """Reopening a stored self-hosted URL preselects Custom and prefills it."""
        auth_store.set_stored_key(
            "langsmith", "lsv2_existing", base_url="https://self.example.com"
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            custom = app.screen.query_one("#auth-region-custom", RadioButton)
            assert custom.value is True
            field = app.screen.query_one("#auth-prompt-base-url", Input)
            assert field.display is True
            assert field.value == "https://self.example.com"

    async def test_langsmith_cli_stored_us_url_preselects_us(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A CLI-stored literal US URL reopens as United States, not Custom."""
        from deepagents_code.config import LANGSMITH_US_ENDPOINT

        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        auth_store.set_stored_key(
            "langsmith", "lsv2_existing", base_url=LANGSMITH_US_ENDPOINT
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            us = app.screen.query_one("#auth-region-us", RadioButton)
            assert us.value is True
            assert app.screen.query_one("#auth-prompt-base-url", Input).display is False

    async def test_langsmith_custom_empty_url_blocks_save(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Custom with a blank URL errors instead of silently defaulting to US."""
        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-region-custom", RadioButton).value = True
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            await pilot.press("enter")
            await pilot.pause()
            assert app.prompt_dismissed is False
            error = app.screen.query_one("#auth-prompt-error", Static)
            assert "required" in str(error.render())
            assert auth_store.get_stored_key("langsmith") is None

    async def test_langsmith_region_switch_discards_typed_custom_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Typing a custom URL then switching to US saves the US default, not it."""
        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-region-custom", RadioButton).value = True
            await pilot.pause()
            app.screen.query_one(
                "#auth-prompt-base-url", Input
            ).value = "https://typed.example.com"
            app.screen.query_one("#auth-region-us", RadioButton).value = True
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_base_url("langsmith") is None

    async def test_langsmith_region_switch_custom_to_eu_discards_typed_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Typing a custom URL then switching to Europe saves the EU endpoint."""
        from deepagents_code.config import LANGSMITH_EU_ENDPOINT

        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-region-custom", RadioButton).value = True
            await pilot.pause()
            app.screen.query_one(
                "#auth-prompt-base-url", Input
            ).value = "https://typed.example.com"
            app.screen.query_one("#auth-region-eu", RadioButton).value = True
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_live"
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_base_url("langsmith") == LANGSMITH_EU_ENDPOINT

    async def test_langsmith_unknown_radio_id_leaves_region_unchanged(self) -> None:
        """A `Changed` from an unmapped radio id is a no-op, not a silent US reset."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            screen = cast("AuthPromptScreen", app.screen)
            screen.query_one("#auth-region-eu", RadioButton).value = True
            await pilot.pause()
            region_set = screen.query_one("#auth-prompt-region", RadioSet)
            stray = RadioButton("x", id="auth-region-bogus")
            # Synthesize a Changed from a foreign (renamed/unknown) radio id.
            screen.on_radio_set_changed(RadioSet.Changed(region_set, stray))
            assert screen._region == Region.EU  # unchanged, not degraded to us

    async def test_langsmith_env_notice_via_alternate_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The precedence notice also fires for a lone LANGCHAIN_ENDPOINT."""
        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        monkeypatch.setenv("LANGCHAIN_ENDPOINT", "https://from-alt-env.example.com")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            assert app.screen.query("#auth-prompt-endpoint-env-notice")

    async def test_langsmith_no_env_endpoint_hides_precedence_notice(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no env endpoint the notice is absent (no spurious warning)."""
        monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
        monkeypatch.delenv("LANGCHAIN_ENDPOINT", raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            assert not app.screen.query("#auth-prompt-endpoint-env-notice")

    async def test_non_langsmith_invalid_base_url_blocks_save(self) -> None:
        """A newly typed non-http(s) base URL is rejected for a non-LangSmith key."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "sk-x"
            app.screen.query_one(
                "#auth-prompt-base-url", Input
            ).value = "ftp://nope.example.com"
            await pilot.press("enter")
            await pilot.pause()
            assert app.prompt_dismissed is False
            error = app.screen.query_one("#auth-prompt-error", Static)
            assert "http(s)" in str(error.render())
            assert auth_store.get_stored_key("openai") is None

    async def test_non_langsmith_preexisting_invalid_base_url_allows_key_reroll(
        self,
    ) -> None:
        """A legacy non-http(s) base URL, left unchanged, never blocks a key update."""
        # A schemeless value could only get stored before this feature validated;
        # rotating just the key must not force the user to fix it.
        auth_store.set_stored_key("openai", "sk-old", base_url="localhost:8000")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "sk-new"
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_key("openai") == "sk-new"
        assert auth_store.get_stored_base_url("openai") == "localhost:8000"

    async def test_base_url_round_trips_on_submit(self) -> None:
        """A base URL typed alongside the key is persisted as the pair."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "sk-key"
            app.screen.query_one(
                "#auth-prompt-base-url", Input
            ).value = "  https://proxy.example/v1  "
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_key("openai") == "sk-key"
        # Whitespace is stripped before storage.
        assert auth_store.get_stored_base_url("openai") == "https://proxy.example/v1"

    async def test_submit_from_base_url_field_saves_pair(self) -> None:
        """Enter in the base-URL field saves the pair, not just the key field.

        `on_input_submitted` reads both inputs regardless of which one fired, so
        submitting from either field must persist the same key + endpoint.
        """
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "sk-key"
            base_url_field = app.screen.query_one("#auth-prompt-base-url", Input)
            base_url_field.value = "https://proxy.example/v1"
            base_url_field.focus()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_key("openai") == "sk-key"
        assert auth_store.get_stored_base_url("openai") == "https://proxy.example/v1"

    async def test_blank_base_url_field_stores_no_endpoint(self) -> None:
        """A whitespace-only base URL stores nothing (uses the provider default)."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "sk-key"
            app.screen.query_one("#auth-prompt-base-url", Input).value = "   "
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_base_url("openai") is None

    async def test_existing_base_url_prefills_field(self) -> None:
        """Reopening the prompt pre-fills the stored endpoint for editing."""
        auth_store.set_stored_key("openai", "k", base_url="https://stored.example/v1")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            base_url_field = app.screen.query_one("#auth-prompt-base-url", Input)
            assert base_url_field.value == "https://stored.example/v1"

    async def test_langsmith_prompt_saves_key_and_project(self) -> None:
        """The LangSmith prompt persists a key plus its custom project name."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            await pilot.press("f2")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "lsv2_test"
            project_field = app.screen.query_one("#auth-prompt-project", Input)
            project_field.value = "my-app"
            project_field.focus()
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_result is AuthResult.SAVED
        assert auth_store.get_stored_key("langsmith") == "lsv2_test"
        assert auth_store.get_stored_project("langsmith") == "my-app"

    async def test_langsmith_prompt_hides_custom_url_field_by_default(self) -> None:
        """LangSmith shows the project field; the custom URL field is hidden at US."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            assert app.screen.query("#auth-prompt-project")
            # The base-URL field exists (for Custom) but stays hidden under US.
            assert app.screen.query_one("#auth-prompt-base-url", Input).display is False

    async def test_empty_submit_shows_error_and_does_not_dismiss(self) -> None:
        """Empty input renders an inline error instead of dismissing."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
            err = app.screen.query_one("#auth-prompt-error", Static)
            assert "cannot be empty" in str(err.content)
        assert app.prompt_dismissed is False
        assert auth_store.get_stored_key("anthropic") is None

    async def test_optional_empty_submit_cancels_without_error(self) -> None:
        """Onboarding can use the auth prompt as an optional setup step."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt(
                "tavily",
                "TAVILY_API_KEY",
                allow_empty_submit=True,
                input_placeholder="Tavily API key (optional)",
                submit_label="Enter save/skip",
            )
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()

        assert app.prompt_dismissed is True
        assert app.prompt_result is AuthResult.CANCELLED
        assert auth_store.get_stored_key("tavily") is None

    async def test_optional_prompt_customizes_new_user_copy(self) -> None:
        """Onboarding can explain Tavily without a separate key-entry modal."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt(
                "tavily",
                "TAVILY_API_KEY",
                reason="Web search is optional. Press Enter to skip.",
                allow_empty_submit=True,
                input_placeholder="Tavily API key (optional)",
                submit_label="Enter save/skip",
                show_cancel_hint=False,
            )
            await pilot.pause()

            key_input = app.screen.query_one("#auth-prompt-input", Input)
            help_text = app.screen.query_one(".auth-prompt-help", Static)
            copy = "\n".join(str(widget.content) for widget in app.screen.query(Static))
            has_storage_note = bool(app.screen.query("#auth-prompt-storage-note"))

        assert key_input.placeholder == "Tavily API key (optional)"
        assert key_input.password is True
        assert "Web search is optional" in copy
        assert "Enter save/skip" in str(help_text.content)
        assert "Esc cancel" not in str(help_text.content)
        # Services (Tavily) omit the storage note entirely — the title and
        # reason already explain the key, so it would only be redundant copy.
        assert has_storage_note is False
        assert "stores the above key locally" not in copy

    async def test_default_prompt_keeps_cancel_hint(self) -> None:
        """Regular auth prompts continue to advertise Escape."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            help_text = app.screen.query_one(".auth-prompt-help", Static)

        assert "Esc cancel" in str(help_text.content)

    async def test_optional_prompt_surfaces_save_failure_and_stays_open(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed credential write shows an inline error and keeps the modal."""
        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_args: object, severity: str | None = None, **_kwargs: object
        ) -> None:
            notices.append((str(message), severity))

        def _raise(*_args: object, **_kwargs: object) -> auth_store.WriteOutcome:
            msg = "credential store is not writable"
            raise RuntimeError(msg)

        monkeypatch.setattr(auth_store, "set_stored_key", _raise)

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("tavily", "TAVILY_API_KEY", allow_empty_submit=True)
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "tvly-key"
            await pilot.press("enter")
            await pilot.pause()
            err = app.screen.query_one("#auth-prompt-error", Static)
            error_text = str(err.content)

        # Surfaced in-modal, not silently swallowed, and the modal stays open so
        # onboarding cannot proceed as if the key were saved.
        assert "Could not save credential" in error_text
        assert "credential store is not writable" in error_text
        assert app.prompt_dismissed is False
        # The success toast must never fire when the write raised — it would
        # tell the user the key was saved when it wasn't.
        assert not any(msg.startswith("Successfully saved key") for msg, _ in notices)

    async def test_optional_prompt_notifies_store_warnings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """chmod-style warnings from the store reach the user via `notify`."""
        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_args: object, severity: str | None = None, **_kwargs: object
        ) -> None:
            notices.append((str(message), severity))

        def _warn(*_args: object, **_kwargs: object) -> auth_store.WriteOutcome:
            return auth_store.WriteOutcome(warnings=("credential file is not private",))

        monkeypatch.setattr(auth_store, "set_stored_key", _warn)

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("tavily", "TAVILY_API_KEY", allow_empty_submit=True)
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "tvly-key"
            await pilot.press("enter")
            await pilot.pause()

        assert ("credential file is not private", "warning") in notices
        assert app.prompt_result is AuthResult.SAVED
        # When the store warns, the plain "success" toast is suppressed so it
        # can't visually bury (or seem to contradict) the security warning.
        assert not any(msg.startswith("Successfully saved key") for msg, _ in notices)

    async def test_escape_cancels(self) -> None:
        """Escape dismisses with `CANCELLED` and writes nothing."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            inp = app.screen.query_one("#auth-prompt-input", Input)
            inp.value = "should-not-be-saved"
            await pilot.press("escape")
            await pilot.pause()
        assert app.prompt_dismissed is True
        assert app.prompt_result is AuthResult.CANCELLED
        assert auth_store.get_stored_key("openai") is None

    async def test_ctrl_r_reload_continues_when_env_now_resolves(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl+R dismisses with SAVED (and clears caches) once creds resolve."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", raising=False)
        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_a: object, severity: str | None = None, **_k: object
        ) -> None:
            notices.append((str(message), severity))

        # Spy on cache invalidation: get_provider_auth_status reads os.environ
        # directly, so a missing clear_caches would still let this test pass on
        # the dismiss outcome while silently breaking downstream model lookups.
        cache_clears = 0
        real_clear = model_config.clear_caches

        def _spy_clear() -> None:
            nonlocal cache_clears
            cache_clears += 1
            real_clear()

        monkeypatch.setattr("deepagents_code.tui.widgets.auth.clear_caches", _spy_clear)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-env")
            await pilot.press("ctrl+r")
            await pilot.pause()
        assert app.prompt_dismissed is True
        assert app.prompt_result is AuthResult.SAVED
        assert cache_clears >= 1
        assert any("Continuing" in msg for msg, _ in notices)

    async def test_ctrl_r_reload_continues_when_store_is_corrupt_but_env_resolves(
        self, fake_state_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corrupt store must not hide a newly resolvable env credential."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", raising=False)
        store_dir = anyio.Path(fake_state_dir)
        await store_dir.mkdir(parents=True, exist_ok=True)
        await (store_dir / "auth.json").write_text("{", encoding="utf-8")

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            monkeypatch.setenv("ANTHROPIC_API_KEY", "test-env-key")
            await pilot.press("ctrl+r")
            await pilot.pause()

        assert app.prompt_dismissed is True
        assert app.prompt_result is AuthResult.SAVED

    async def test_ctrl_r_reload_stays_open_when_still_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl+R with nothing newly set keeps the modal open (no false SAVED)."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", raising=False)
        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_a: object, severity: str | None = None, **_k: object
        ) -> None:
            notices.append((str(message), severity))

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert app.prompt_dismissed is False
            assert isinstance(app.screen, AuthPromptScreen)
        assert any("No credentials detected" in msg for msg, _ in notices)

    async def test_ctrl_r_reload_offloads_remote_refresh(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stalled managed-config fetch leaves the event loop responsive."""
        started = threading.Event()
        release = threading.Event()

        def blocked_reload() -> list[str]:
            started.set()
            assert release.wait(timeout=1)
            return []

        monkeypatch.setattr(
            "deepagents_code.config.credentials.reload_from_environment",
            blocked_reload,
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            screen = cast("AuthPromptScreen", app.screen)
            reload_task = asyncio.create_task(screen.action_reload_env())
            started_in_time = await asyncio.wait_for(
                asyncio.to_thread(started.wait),
                timeout=0.5,
            )
            assert started_in_time
            assert not reload_task.done()
            release.set()
            await reload_task

    async def test_ctrl_r_reload_waits_for_environment_mutation_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An auth reload cannot overlap another shared environment mutation."""
        reload_started = threading.Event()

        def reload_from_environment() -> list[str]:
            reload_started.set()
            return []

        monkeypatch.setattr(
            "deepagents_code.config.credentials.reload_from_environment",
            reload_from_environment,
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            screen = cast("AuthPromptScreen", app.screen)
            async with app._environment_mutation_lock:
                reload_task = asyncio.create_task(screen.action_reload_env())
                await asyncio.sleep(0)
                assert not reload_started.is_set()
            await reload_task

        assert reload_started.is_set()

    async def test_ctrl_r_reload_surfaces_managed_policy_block(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A retained policy generation cannot be reported as reloaded."""
        from deepagents_code.config import MANAGED_RELOAD_BLOCKED_PREFIX

        blocked = (
            f"{MANAGED_RELOAD_BLOCKED_PREFIX}remote managed config could not "
            "be refreshed"
        )
        notices: list[tuple[str, str | None]] = []

        def capture_notify(
            message: str, *_args: object, severity: str | None = None, **_kwargs: object
        ) -> None:
            notices.append((str(message), severity))

        monkeypatch.setattr(
            "deepagents_code.config.credentials.reload_from_environment",
            lambda: [blocked],
        )
        cache_cleared = False

        def clear_caches() -> None:
            nonlocal cache_cleared
            cache_cleared = True

        monkeypatch.setattr(
            "deepagents_code.tui.widgets.auth.clear_caches",
            clear_caches,
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", capture_notify)
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert app.prompt_dismissed is False
            assert isinstance(app.screen, AuthPromptScreen)

        assert cache_cleared is False
        assert (blocked, "error") in notices
        assert not any(message == "Environment reloaded." for message, _ in notices)

    async def test_ctrl_r_reload_when_not_blocking_stays_open_and_toasts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Ctrl+R on a non-blocking modal never false-dismisses with SAVED.

        A stored key means the modal opened in a replace/edit flow (not
        blocking start), so reload must refresh in place and toast "Environment
        reloaded." rather than hand control back as if a fresh key resolved.
        """
        auth_store.set_stored_key("anthropic", "sk-ant-stored")
        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_a: object, severity: str | None = None, **_k: object
        ) -> None:
            notices.append((str(message), severity))

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert app.prompt_dismissed is False
            assert isinstance(app.screen, AuthPromptScreen)
        assert any(msg == "Environment reloaded." for msg, _ in notices)

    async def test_ctrl_r_reload_preserves_typed_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An in-progress key survives the reload recompose."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            app.screen.query_one("#auth-prompt-input", Input).value = "half-typed"
            await pilot.press("ctrl+r")
            await pilot.pause()
            value = app.screen.query_one("#auth-prompt-input", Input).value
        assert value == "half-typed"

    async def test_ctrl_r_reload_surfaces_config_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A malformed reload is caught, toasted as an error, and never crashes."""
        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_a: object, severity: str | None = None, **_k: object
        ) -> None:
            notices.append((str(message), severity))

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()

            def _boom() -> list[str]:
                msg = "bad .env"
                raise ValueError(msg)

            monkeypatch.setattr(
                "deepagents_code.config.credentials.reload_from_environment", _boom
            )
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert app.prompt_dismissed is False
            assert isinstance(app.screen, AuthPromptScreen)
        # The failure must reach the user as an error toast, not just a log line.
        assert any(
            "Could not reload configuration" in msg and severity == "error"
            for msg, severity in notices
        )

    async def test_ctrl_r_reload_survives_structurally_invalid_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A config.toml that parses but is structurally wrong must not crash.

        `ModelConfig.load()` swallows TOML *syntax* errors but lets a clean
        parse with the wrong shape (here a scalar `models`) raise
        AttributeError from the subsequent `.get(...)`. Since Ctrl+R clears
        caches and re-parses live, the probe must catch it at both construction
        and reload rather than take down the modal.
        """
        config_path = tmp_path / "config.toml"
        config_path.write_text('models = "oops"\n')
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", raising=False)

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            # Construction path: show_prompt instantiates the screen, which
            # probes credentials synchronously — a raise here would surface as a
            # test error, not a caught fallback.
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            assert isinstance(app.screen, AuthPromptScreen)
            # Live reload path: re-parses the bad config after clearing caches.
            await pilot.press("ctrl+r")
            await pilot.pause()
            assert app.prompt_dismissed is False
            assert isinstance(app.screen, AuthPromptScreen)

    async def test_ctrl_r_reload_refreshes_langsmith_endpoint_notice(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A LangSmith endpoint set via reload surfaces its precedence notice.

        The notice is derived in `__init__` and must be recomputed on reload;
        otherwise the recompose would render the construction-time (absent)
        notice while the region radio reflects the new endpoint.
        """
        for var in (
            "LANGSMITH_API_KEY",
            "DEEPAGENTS_CODE_LANGSMITH_API_KEY",
            "LANGSMITH_ENDPOINT",
            "LANGCHAIN_ENDPOINT",
        ):
            monkeypatch.delenv(var, raising=False)
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("langsmith", "LANGSMITH_API_KEY")
            await pilot.pause()
            assert not app.screen.query("#auth-prompt-endpoint-env-notice")
            # The global `.env`: a project `.env` cannot set endpoints.
            global_env = tmp_path / "global.env"
            global_env.write_text(
                "LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com\n"
            )
            import deepagents_code.config as config_mod

            monkeypatch.setattr(config_mod, "_GLOBAL_DOTENV_PATH", global_env)
            monkeypatch.chdir(tmp_path)
            await pilot.press("ctrl+r")
            await pilot.pause()
            # Still blocking (no key), so the modal recomposed in place — and the
            # notice now reflects the endpoint the reload picked up.
            assert app.screen.query("#auth-prompt-endpoint-env-notice")

    async def test_help_line_advertises_reload(self) -> None:
        """The modal help line tells users Ctrl+R reloads the environment."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            help_line = app.screen.query_one(".auth-prompt-help", Static)
            content = str(help_line.content)
        assert "Ctrl+R reload" in content

    async def test_advanced_copy_flags_reload_and_restart_caveat(self) -> None:
        """Advanced env-var copy points at Ctrl+R and the separate-shell caveat."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            key_meta = str(
                app.screen.query_one("#auth-prompt-key-meta", Static).content
            )
        assert "Ctrl+R" in key_meta
        assert "New shell exports require restarting the app" in key_meta

    async def test_ctrl_d_opens_confirm_then_deletes(self) -> None:
        """Ctrl+D opens the confirmation modal; Enter completes the delete."""
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        auth_store.set_stored_key("openai", "to-be-removed")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, DeleteCredentialConfirmScreen)
            await pilot.press("enter")
            await pilot.pause()
        assert app.prompt_dismissed is True
        assert app.prompt_result is AuthResult.DELETED
        assert auth_store.get_stored_key("openai") is None

    async def test_successful_delete_notifies_with_provider_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A completed delete surfaces a confirmation toast naming the provider."""
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        # `openai` resolves to "OpenAI" via the built-in display-name map but
        # would title-case to "Openai" via the bare fallback, so asserting on it
        # proves the label is resolved through `provider_display_name` rather
        # than the raw provider key.
        notices: list[tuple[str, str | None, bool]] = []

        def _capture_notify(
            message: str,
            *_args: object,
            severity: str | None = None,
            markup: bool = True,
            **_kwargs: object,
        ) -> None:
            notices.append((str(message), severity, markup))

        auth_store.set_stored_key("openai", "to-be-removed")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, DeleteCredentialConfirmScreen)
            await pilot.press("enter")
            await pilot.pause()

        assert app.prompt_result is AuthResult.DELETED
        # `markup=False` is load-bearing: a user-configured display name can
        # contain Textual markup metacharacters (e.g. `[`).
        assert (
            "Successfully removed key for OpenAI.",
            "information",
            False,
        ) in notices

    async def test_delete_failure_does_not_notify_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A failed delete shows an inline error and fires no success toast."""
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        notices: list[tuple[str, str | None]] = []

        def _capture_notify(
            message: str, *_args: object, severity: str | None = None, **_kwargs: object
        ) -> None:
            notices.append((str(message), severity))

        def _raise(*_args: object, **_kwargs: object) -> auth_store.DeleteOutcome:
            msg = "credential store is not writable"
            raise RuntimeError(msg)

        # Seed a key so Ctrl+D opens the confirm modal, then fail the delete
        # itself — the mirror of `test_optional_prompt_surfaces_save_failure`.
        auth_store.set_stored_key("openai", "to-be-removed")
        monkeypatch.setattr(auth_store, "delete_stored_key", _raise)

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, DeleteCredentialConfirmScreen)
            await pilot.press("enter")
            await pilot.pause()
            err = app.screen.query_one("#auth-prompt-error", Static)
            error_text = str(err.content)

        # Surfaced in-modal; the prompt stays open rather than dismissing
        # DELETED as if the removal had happened.
        assert "Could not delete credential" in error_text
        assert "credential store is not writable" in error_text
        assert app.prompt_dismissed is False
        # The success toast must never fire when the delete raised — it would
        # claim a removal that did not occur.
        assert not any(msg.startswith("Successfully removed key") for msg, _ in notices)

    async def test_noop_delete_notifies_already_removed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A delete that finds nothing surfaces only the 'already removed' toast."""
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        notices: list[tuple[str, str | None, bool]] = []

        def _capture_notify(
            message: str,
            *_args: object,
            severity: str | None = None,
            markup: bool = True,
            **_kwargs: object,
        ) -> None:
            notices.append((str(message), severity, markup))

        # The key exists when the modal opens (so Ctrl+D confirms) but is gone
        # by the time the delete runs — e.g. a concurrent delete from another
        # app instance. `removed=False` drives the "already removed" branch.
        auth_store.set_stored_key("openai", "to-be-removed")
        monkeypatch.setattr(
            auth_store,
            "delete_stored_key",
            lambda *_a, **_k: auth_store.DeleteOutcome(removed=False),
        )

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, DeleteCredentialConfirmScreen)
            await pilot.press("enter")
            await pilot.pause()

        # The no-op path still dismisses DELETED (shared with the success path),
        # surfaces the resolved label, and never claims a real removal.
        assert app.prompt_result is AuthResult.DELETED
        assert (
            "No stored credential for OpenAI — already removed.",
            "information",
            False,
        ) in notices
        assert not any(
            msg.startswith("Successfully removed key") for msg, _, _ in notices
        )

    async def test_delete_store_warning_suppresses_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Store warnings on the delete rewrite fire and suppress the success toast."""
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        notices: list[tuple[str, str | None, bool]] = []

        def _capture_notify(
            message: str,
            *_args: object,
            severity: str | None = None,
            markup: bool = True,
            **_kwargs: object,
        ) -> None:
            notices.append((str(message), severity, markup))

        warning = "Could not set mode 0600 on auth.json: denied. World-readable."
        auth_store.set_stored_key("openai", "to-be-removed")
        monkeypatch.setattr(
            auth_store,
            "delete_stored_key",
            lambda *_a, **_k: auth_store.DeleteOutcome(
                removed=True, warnings=(warning,)
            ),
        )

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            monkeypatch.setattr(app, "notify", _capture_notify)
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, DeleteCredentialConfirmScreen)
            await pilot.press("enter")
            await pilot.pause()

        assert app.prompt_result is AuthResult.DELETED
        # The security warning is surfaced...
        assert (warning, "warning", False) in notices
        # ...and the clean "success" toast is suppressed so it can't bury it.
        assert not any(
            msg.startswith("Successfully removed key") for msg, _, _ in notices
        )

    async def test_ctrl_d_then_escape_keeps_credential(self) -> None:
        """Esc on the confirm modal returns to the prompt without deleting."""
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        auth_store.set_stored_key("openai", "still-here")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert isinstance(app.screen, DeleteCredentialConfirmScreen)
            await pilot.press("escape")
            await pilot.pause()
        assert app.prompt_dismissed is False
        assert auth_store.get_stored_key("openai") == "still-here"

    async def test_ctrl_d_quits_without_existing_credential(self) -> None:
        """Ctrl+D falls through to quit when there's no stored key to delete.

        The `priority` binding would otherwise swallow the app-level
        Ctrl+D=quit, leaving the key dead in the modal.
        """
        from deepagents_code.tui.widgets.auth import DeleteCredentialConfirmScreen

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            # No confirm modal — there's nothing to delete.
            await pilot.press("ctrl+d")
            await pilot.pause()
            assert not isinstance(app.screen, DeleteCredentialConfirmScreen)
            # The key fell through to quit instead of being swallowed.
            assert app._exit is True

    async def test_title_shows_stored_when_existing(self) -> None:
        """Title surfaces a `(stored)` marker when a key already exists."""
        auth_store.set_stored_key("anthropic", "k")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            title = app.screen.query_one(".auth-prompt-title", Static)
            assert "stored" in str(title.content)

    async def test_title_omits_stored_when_no_credential(self) -> None:
        """Title doesn't claim a stored key when one doesn't exist."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            title = app.screen.query_one(".auth-prompt-title", Static)
            assert "stored" not in str(title.content)

    async def test_init_does_not_crash_on_corrupt_store(
        self, fake_state_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A corrupt auth.json must not crash the prompt at construction."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("DEEPAGENTS_CODE_ANTHROPIC_API_KEY", raising=False)
        path = fake_state_dir / "auth.json"
        path.parent.mkdir(parents=True)
        path.write_text("{not json")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            # Pushing must not raise; the screen should mount and show
            # an inline warning instead.
            app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
            await pilot.pause()
            assert isinstance(app.screen, AuthPromptScreen)
            error_widgets = app.screen.query(".auth-prompt-error")
            warning_text = " ".join(str(w.render()) for w in error_widgets)
            assert "unreadable" in warning_text
            # With no environment credential, the missing status renders no
            # env-source block and an unprefixed title.
            assert not app.screen.query("#auth-prompt-env-status")
            title_text = str(app.screen.query_one(".auth-prompt-title", Static).content)
            glyphs = get_glyphs()
            assert glyphs.warning not in title_text
            assert glyphs.checkmark not in title_text

    async def test_helper_text_describes_precedence_and_reload_location(self) -> None:
        """Helper text names env precedence, dotenv paths, and the reload scope."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            meta = app.screen.query_one("#auth-prompt-key-meta", Static)
            text = str(meta.content)
            assert "DEEPAGENTS_CODE_OPENAI_API_KEY" in text
            assert "dcode only, highest priority" in text
            assert "OPENAI_API_KEY" in text
            assert "shared, lowest priority" in text
            dotenv_display = PATHS.display(PATHS.profile.dotenv_file)
            assert f"project .env or {dotenv_display}" in text
            assert "Ctrl+R in this dialog to reload" in text
            assert "New shell exports require restarting the app" in text
            assert "Configuration docs" in text

    async def test_base_url_hint_names_endpoint_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With a known endpoint var but no survivor set, name it as a hint."""
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", tmp_path / "none.toml")
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            hint = app.screen.query_one("#auth-prompt-base-url-hint", Static)
            text = str(hint.content)
            assert "Override the provider endpoint for this stored key" in text
            assert "Leave blank to use the provider default" in text
            assert "Env override order" in text
            assert "DEEPAGENTS_CODE_OPENAI_BASE_URL, then OPENAI_BASE_URL" in text
            # It must not claim blank *uses* the plain var (it gets cleared).
            assert "use OPENAI_BASE_URL" not in text

    async def test_base_url_hint_generic_without_endpoint_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A provider with no base-URL env var falls back to the generic line."""
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", tmp_path / "none.toml")
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            # `google_vertexai` has an API-key env var but no base-URL mapping.
            app.show_prompt("google_vertexai", "GOOGLE_CLOUD_PROJECT")
            await pilot.pause()
            hint = app.screen.query_one("#auth-prompt-base-url-hint", Static)
            text = str(hint.content)
            assert "Override the provider endpoint for this stored key" in text
            assert "Leave blank to use the provider default" in text
            assert "Env override order" not in text

    async def test_base_url_hint_names_surviving_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The surviving env var is named (not its value) so blank is unambiguous."""
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", tmp_path / "none.toml")
        monkeypatch.setenv(
            "DEEPAGENTS_CODE_OPENAI_BASE_URL", "https://scoped.example/v1"
        )
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("openai", "OPENAI_API_KEY")
            await pilot.pause()
            hint = app.screen.query_one("#auth-prompt-base-url-hint", Static)
            text = str(hint.content)
            assert "Override the provider endpoint for this stored key" in text
            assert "Leave blank to use DEEPAGENTS_CODE_OPENAI_BASE_URL" in text
            assert "Env override order" in text
            # The URL value itself is not leaked into the hint.
            assert "scoped.example" not in text

    async def test_base_url_hint_names_surviving_alternate_var(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The blank-endpoint hint includes alternate env vars that still resolve."""
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", tmp_path / "none.toml")
        monkeypatch.setenv(
            "DEEPAGENTS_CODE_BASETEN_API_BASE", "https://legacy.example/v1"
        )
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_prompt("baseten", "BASETEN_API_KEY")
            await pilot.pause()
            hint = app.screen.query_one("#auth-prompt-base-url-hint", Static)
            text = str(hint.content)
            assert "Leave blank to use DEEPAGENTS_CODE_BASETEN_API_BASE" in text
            assert "DEEPAGENTS_CODE_BASETEN_BASE_URL, then BASETEN_BASE_URL" in text
            assert "DEEPAGENTS_CODE_BASETEN_API_BASE, then BASETEN_API_BASE" in text
            assert "legacy.example" not in text

    async def test_no_logging_of_secret(self, caplog: pytest.LogCaptureFixture) -> None:
        """Submitting a key never lands its value in widget logs."""
        secret = "sk-do-not-log-zzz"
        app = _AuthHostApp()
        with caplog.at_level("DEBUG"):
            async with app.run_test() as pilot:
                app.show_prompt("anthropic", "ANTHROPIC_API_KEY")
                await pilot.pause()
                inp = app.screen.query_one("#auth-prompt-input", Input)
                inp.value = secret
                await pilot.press("enter")
                await pilot.pause()
        for record in caplog.records:
            assert secret not in record.getMessage()


@pytest.mark.usefixtures("fake_state_dir")
class TestAuthManagerScreen:
    """Behavioral tests for the manager listing."""

    async def test_prompt_save_posts_credential_saved_event(self) -> None:
        """Saving a key notifies the app before the manager itself closes."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)

            screen._on_prompt_closed("openai", AuthResult.SAVED)
            await pilot.pause()

        assert app.credential_saved_count == 1
        assert app.last_saved_provider == "openai"

    async def test_prompt_cancel_does_not_post_credential_saved_event(self) -> None:
        """Cancelling or deleting credentials should not trigger startup recovery."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)

            screen._on_prompt_closed("openai", AuthResult.CANCELLED)
            screen._on_prompt_closed("openai", AuthResult.DELETED)
            await pilot.pause()

        assert app.credential_saved_count == 0

    async def test_prompt_delete_posts_credential_deleted_event(self) -> None:
        """Deleting a key notifies the app before the manager itself closes."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)

            screen._on_prompt_closed("tavily", AuthResult.DELETED)
            await pilot.pause()

        assert app.credential_deleted_count == 1
        assert app.last_deleted_provider == "tavily"

    async def test_prompt_cancel_does_not_post_credential_deleted_event(self) -> None:
        """Cancelling a prompt does not clear app-side credential state."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)

            screen._on_prompt_closed("tavily", AuthResult.CANCELLED)
            await pilot.pause()

        assert app.credential_deleted_count == 0

    async def test_lists_known_providers(self) -> None:
        """Every well-known provider appears in the option list."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }
        assert "anthropic" in ids
        assert "openai" in ids
        if "openai_codex" in ids:
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai_codex"
            )
            assert "OpenAI (Subscription login)" in label

    async def test_configured_provider_uses_display_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Configured display names appear in the auth manager list."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.my_gateway]
display_name = "My Gateway"
models = ["my-model"]
api_key_env = "MY_GATEWAY_API_KEY"
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "my_gateway"
            )
        assert "My Gateway" in label
        assert "my_gateway" not in label

    async def test_stored_provider_shows_stored_badge(self) -> None:
        """Stored providers render a `[stored]` badge in their option label."""
        auth_store.set_stored_key("openai", "k")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            label: Any = None
            for i in range(options.option_count):
                opt = options.get_option_at_index(i)
                if opt.id == "openai":
                    label = opt.prompt
                    break
        assert label is not None
        assert "stored" in str(label)

    async def test_configured_providers_sort_to_top(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Providers with a credential float above unconfigured ones.

        `openai` sorts after `anthropic` alphabetically, but storing a key for
        it should lift it to the top of the installed-provider group while the
        rest stay in alphabetical order.
        """
        for var in (
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda _provider: True,
        )
        auth_store.set_stored_key("openai", "k")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = [
                options.get_option_at_index(i).id for i in range(options.option_count)
            ]
        assert ids.index("openai") < ids.index("anthropic")

    async def test_configured_services_sort_with_configured_providers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Configured services float above missing provider rows."""
        for var in (
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
            "TAVILY_API_KEY",
            "DEEPAGENTS_CODE_TAVILY_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda _provider: True,
        )
        monkeypatch.setenv("TAVILY_API_KEY", "from-env")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = [
                options.get_option_at_index(i).id for i in range(options.option_count)
            ]
        assert ids.index("tavily") < ids.index("anthropic")

    async def test_uninstalled_providers_stay_below_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Greyed-out install-on-select entries sort after every installed row.

        An uninstalled provider routes to an install prompt rather than a key
        entry, so it stays at the bottom even when an installed-but-unconfigured
        provider (`anthropic`) sorts below a configured one (`openai`). The
        unconfigured installed row makes the float load-bearing: a list that
        ignored the credential float would order `anthropic` before `openai`.
        `groq` stays last because uninstalled extras are appended after the
        whole manageable block, regardless of the float.
        """
        for var in (
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
            "GROQ_API_KEY",
            "DEEPAGENTS_CODE_GROQ_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider != "groq",
        )
        auth_store.set_stored_key("openai", "k")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = [
                options.get_option_at_index(i).id for i in range(options.option_count)
            ]
        assert "groq" in ids
        # Configured openai floats above unconfigured anthropic, and the
        # uninstalled groq extra stays below both.
        assert ids.index("openai") < ids.index("anthropic") < ids.index("groq")

    async def test_refresh_options_resorts_after_saving_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Saving a key re-floats its provider on the next options refresh.

        The float is only useful if the live save/clear path re-sorts; this
        exercises `_refresh_options` rather than the initial render. `openai`
        starts below `anthropic` alphabetically and must overtake it once a key
        is stored.
        """
        for var in (
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda _provider: True,
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)

            def current_ids() -> list[str | None]:
                return [
                    options.get_option_at_index(i).id
                    for i in range(options.option_count)
                ]

            before = current_ids()
            assert before.index("anthropic") < before.index("openai")

            auth_store.set_stored_key("openai", "k")
            screen = cast("AuthManagerScreen", app.screen)
            screen._refresh_options()  # exercise the live re-sort path
            await pilot.pause()
            after = current_ids()
        assert after.index("openai") < after.index("anthropic")

    async def test_refresh_options_updates_footer_for_resorted_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A rebuild rewrites the footer for whatever row the cursor now sits on.

        `_refresh_options` preserves the highlighted *index*, and saving a key
        re-floats its provider, so the provider under an unmoved cursor
        changes. The footer has to follow the row rather than the index, or it
        promises an action Enter will not perform. Asserted before any
        `pilot.pause()` so the rebuild's own footer write is what satisfies
        it, not the re-posted `OptionHighlighted` a frame later.
        """
        for var in (
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
            "LANGSMITH_API_KEY",
            "DEEPAGENTS_CODE_LANGSMITH_API_KEY",
            "TAVILY_API_KEY",
            "DEEPAGENTS_CODE_TAVILY_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        # Only these two count as installed, so the manageable rows are
        # `anthropic`, `openai`, and the two services — a short enough list
        # that the alphabetical head is predictable.
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider in {"openai", "anthropic"},
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            help_text = app.screen.query_one("#auth-manager-help", Static)
            # Nothing is configured yet, so rows are alphabetical and
            # `anthropic` leads.
            assert options.highlighted == 0
            assert options.get_option_at_index(0).id == "anthropic"
            assert "Enter add " in str(help_text.content)

            auth_store.set_stored_key("openai", "k")
            screen = cast("AuthManagerScreen", app.screen)
            screen._refresh_options()
            # Index 0 is now `openai`, which has a stored key to replace.
            assert options.get_option_at_index(0).id == "openai"
            assert "Enter replace/delete " in str(help_text.content)

    async def test_configured_group_preserves_alphabetical_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Within each group, entries keep alphabetical order.

        The sort key is `(0|1, name)`, so the name tiebreaker must keep both the
        configured block and the unconfigured block alphabetical. A regression
        that dropped the name element (e.g. returned a bare flag) would scramble
        order within a group while still floating configured entries.
        """
        for var in (
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "COHERE_API_KEY",
            "DEEPAGENTS_CODE_COHERE_API_KEY",
            "MISTRAL_API_KEY",
            "DEEPAGENTS_CODE_MISTRAL_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda _provider: True,
        )
        auth_store.set_stored_key("anthropic", "k")
        auth_store.set_stored_key("openai", "k")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = [
                options.get_option_at_index(i).id for i in range(options.option_count)
            ]
        # Configured group stays alphabetical, unconfigured group stays
        # alphabetical, and the whole configured block sits above the rest.
        assert ids.index("anthropic") < ids.index("openai")
        assert ids.index("openai") < ids.index("cohere")
        assert ids.index("cohere") < ids.index("mistralai")

    async def test_env_configured_provider_floats(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A provider configured only via an env var floats like a stored key.

        The sort keys off resolved auth status, not the stored-key set, so an
        env-only credential must float too. `openai` is configured via
        `OPENAI_API_KEY` alone and overtakes unconfigured `anthropic`.
        """
        for var in (
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda _provider: True,
        )
        monkeypatch.setenv("OPENAI_API_KEY", "from-env")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = [
                options.get_option_at_index(i).id for i in range(options.option_count)
            ]
            openai_label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai"
            )
        assert ids.index("openai") < ids.index("anthropic")
        # The env-resolved status object must be threaded through to the badge,
        # not just the sort key: an env-only credential renders `[env set: …]`.
        assert "env set" in openai_label

    async def test_stored_service_is_not_duplicated(self) -> None:
        """Stored non-model services appear once in the manager list."""
        auth_store.set_stored_key("tavily", "k")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = [
                options.get_option_at_index(i).id for i in range(options.option_count)
            ]
        assert ids.count("tavily") == 1

    async def test_env_badge_shows_canonical_when_only_canonical_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Canonical env var only → label shows the canonical name."""
        monkeypatch.delenv("DEEPAGENTS_CODE_OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "from-env")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai"
            )
        assert "[env set: OPENAI_API_KEY]" in label

    async def test_env_badge_shows_prefixed_when_prefixed_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prefixed env var present → label shows the prefixed name."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("DEEPAGENTS_CODE_OPENAI_API_KEY", "from-prefix")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai"
            )
        assert "[env set: DEEPAGENTS_CODE_OPENAI_API_KEY]" in label

    async def test_env_badge_prefers_prefixed_when_both_set(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both set → label shows the prefixed variant (matches resolve order)."""
        monkeypatch.setenv("OPENAI_API_KEY", "canonical")
        monkeypatch.setenv("DEEPAGENTS_CODE_OPENAI_API_KEY", "prefixed")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai"
            )
        assert "[env set: DEEPAGENTS_CODE_OPENAI_API_KEY]" in label

    async def test_only_installed_well_known_providers_listed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Installed providers show as live rows; uninstalled ones grey out.

        When `openai` is installed, `openai_codex` rides along because it shares
        the same `langchain-openai` package. Every other known provider remains
        a greyed install-on-select row below the live entries.
        """
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider in {"openai", "anthropic"},
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            options = screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }
            live_ids = ids - set(screen._install_extras)
        # Non-model services (Tavily search, LangSmith tracing) are always
        # listed for key entry.
        assert live_ids == {
            "openai",
            "openai_codex",
            "anthropic",
            "tavily",
            "langsmith",
        }

    async def test_selecting_service_opens_prompt_for_its_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Selecting a service routes to the key prompt bound to its env var.

        Services must not fall through to the model-provider branch, which
        would look up a credential env var the service doesn't have.
        """
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            event = SimpleNamespace(option=SimpleNamespace(id="tavily"))
            screen.on_option_list_option_selected(cast("Any", event))
            await pilot.pause()
            prompt = app.screen
            assert isinstance(prompt, AuthPromptScreen)
            assert prompt._provider == "tavily"
            assert prompt._env_var == "TAVILY_API_KEY"

    async def test_service_row_shows_stored_badge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stored service key renders the `[stored]` badge on its row.

        Confirms the service-aware status branch in `_format_label` is wired
        up — a regression to `get_provider_auth_status` would `KeyError`.
        """
        auth_store.set_stored_key("tavily", "k")
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "tavily"
            )
        assert "stored" in label

    async def test_stored_provider_shown_even_when_uninstalled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stored credential remains visible after its package is uninstalled.

        Lets the user clean up stale credentials without reinstalling the
        provider's LangChain package first.
        """
        auth_store.set_stored_key("groq", "k")
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }
        assert "groq" in ids
        assert "openai" in ids

    async def test_uninstalled_known_provider_shown_greyed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A known provider whose package is missing appears, greyed out.

        Only `openai`/`anthropic` are installed and `groq` reports no package,
        so `groq` is surfaced as a `[not installed]` install-on-select entry
        for discoverability rather than being hidden.
        """
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider in {"openai", "anthropic"},
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            options = screen.query_one("#auth-manager-options", OptionList)
            label = next(
                str(options.get_option_at_index(i).prompt)
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "groq"
            )
            install_extras = dict(screen._install_extras)
        assert "not installed" in label
        assert install_extras.get("groq") == "groq"

    async def test_selecting_uninstalled_provider_prompts_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Selecting a greyed-out provider opens the install confirmation."""
        from deepagents_code.tui.widgets.install_confirm import (
            InstallProviderConfirmScreen,
        )

        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            event = SimpleNamespace(option=SimpleNamespace(id="groq"))
            screen.on_option_list_option_selected(cast("Any", event))
            await pilot.pause()
            assert isinstance(app.screen, InstallProviderConfirmScreen)

    async def test_confirming_install_records_extra_and_dismisses(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Confirming the install records the extra and dismisses the manager."""
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            screen._prompt_install_provider("groq", "groq")
            await pilot.pause()
            await pilot.press("enter")
            await pilot.pause()
        assert screen.pending_install_extra == "groq"
        assert screen.pending_install_provider == "groq"

    async def test_reopening_highlights_installed_provider_without_compatible_models(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An installed provider stays live even when its profiles are filtered out.

        Perplexity currently declares no tool-calling models, so model discovery
        excludes it. The auth manager must use package availability instead and
        highlight it when reopening after the extra install.
        """
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider in {"openai", "perplexity"},
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager(initial_provider="perplexity")
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            options = screen.query_one("#auth-manager-options", OptionList)
            assert options.highlighted is not None
            selected = options.get_option_at_index(options.highlighted)
            assert selected.id == "perplexity"
            assert "not installed" not in str(selected.prompt)

    async def test_reopening_manager_ignores_unknown_initial_provider(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An initial provider absent from the list leaves the cursor at the top."""
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager(initial_provider="not-a-real-provider")
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            options = screen.query_one("#auth-manager-options", OptionList)
            assert options.highlighted == 0

    async def test_cancelling_install_leaves_manager_without_pending_extra(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Declining the install records nothing and keeps the user on the manager."""
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            screen._prompt_install_provider("groq", "groq")
            await pilot.pause()
            await pilot.press("escape")
            await pilot.pause()
            assert screen.pending_install_extra is None
            assert screen.pending_install_provider is None
            assert isinstance(app.screen, AuthManagerScreen)

    async def test_disabled_known_provider_not_offered_for_install(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A provider disabled in config is neither shown nor install-on-select.

        `groq` reports no package and would normally surface greyed-out, but an
        explicit `enabled = false` in config keeps it out of the listing
        entirely — the same gate the model switcher honors.
        """
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.groq]
enabled = false
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider in {"openai", "anthropic"},
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            options = screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }
            install_extras = dict(screen._install_extras)
        assert "groq" not in install_extras
        assert "groq" not in ids

    async def test_known_provider_without_extra_not_offered_for_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A known provider with no curated extra is skipped, not greyed-out.

        Without a `provider_install_extra` mapping there is nothing to install,
        so the provider must not appear as an install-on-select row pointing at
        a `None` extra.
        """
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider != "groq",
        )
        monkeypatch.setattr(
            "deepagents_code.config_manifest.provider_install_extra",
            lambda provider: None if provider == "groq" else provider,
        )
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            screen = cast("AuthManagerScreen", app.screen)
            options = screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }
            install_extras = dict(screen._install_extras)
        assert "groq" not in install_extras
        assert "groq" not in ids

    async def test_description_includes_docs_link(self) -> None:
        """The manager description carries a clickable link to providers docs."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            copy = app.screen.query_one(".auth-manager-copy", Static)
            content = str(copy.content)
        assert "Lists installed model providers" in content
        assert "Docs" in content
        # URL is embedded as a Textual link style — assert the link target
        # surfaces in the rendered span representation.
        assert "providers" in repr(copy.content) or "providers" in content

    async def test_footer_tracks_highlighted_action(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Footer names the action exposed by the highlighted provider row.

        Pins all four non-codex branches of `_action_for_provider`: a stored
        key offers replace/delete, an env-only key offers replace, a known
        service with neither offers add, and an uninstalled provider offers
        install. The `set_stored_key`/`setenv` split is what separates the
        first two — scrubbing the env vars first keeps an ambient key from
        turning `tavily` or `openai` into a false pass.
        """
        for var in (
            "OPENAI_API_KEY",
            "DEEPAGENTS_CODE_OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "DEEPAGENTS_CODE_ANTHROPIC_API_KEY",
            "TAVILY_API_KEY",
            "DEEPAGENTS_CODE_TAVILY_API_KEY",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider in {"openai", "anthropic"},
        )
        auth_store.set_stored_key("openai", "stored-key")

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            help_text = app.screen.query_one("#auth-manager-help", Static)
            # Assert the mount-time footer before navigating, so deleting the
            # highlight handler can't be masked by dict ordering below.
            initial = str(help_text.content)
            assert "Enter replace " in initial, initial
            assert "Esc close" in initial, initial
            assert "navigate" in initial, initial
            expected_actions = {
                "openai": "replace/delete",
                "anthropic": "replace",
                "tavily": "add",
                "groq": "install",
            }
            for provider, action in expected_actions.items():
                index = next(
                    i
                    for i in range(options.option_count)
                    if options.get_option_at_index(i).id == provider
                )
                options.highlighted = index
                assert options.highlighted == index
                await pilot.pause()
                assert f"Enter {action} " in str(help_text.content)

    async def test_footer_uses_stored_snapshot_for_custom_providers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stored custom keys expose replace/delete regardless of auth status."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.managed_provider]
class_path = "example.models:ManagedChat"
models = ["managed-model"]
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )
        auth_store.set_stored_key("unknown_provider", "test-key")
        auth_store.set_stored_key("managed_provider", "test-key")

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            help_text = app.screen.query_one("#auth-manager-help", Static)
            for provider in ("unknown_provider", "managed_provider"):
                index = next(
                    i
                    for i in range(options.option_count)
                    if options.get_option_at_index(i).id == provider
                )
                options.highlighted = index
                await pilot.pause()
                assert "Enter replace/delete " in str(help_text.content)

    async def test_corrupt_store_surfaces_warning_banner(
        self, fake_state_dir: Path
    ) -> None:
        """A corrupt auth.json shows a visible banner in the manager."""
        path = fake_state_dir / "auth.json"
        path.parent.mkdir(parents=True)
        path.write_text("{not json")
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            warnings = app.screen.query(".auth-manager-warning")
            assert warnings, "expected a corruption warning banner to render"
            text = " ".join(str(w.render()) for w in warnings)
        assert "unreadable" in text


class TestCodexAuthInManager:
    """`/auth` -> `openai_codex` routes to the OAuth screen, not the API key prompt.

    These tests cover the dispatch in `AuthManagerScreen` itself; the
    behavior of the OAuth flow (PKCE, callback, token exchange) is covered
    by `test_openai_codex_integration.py` so we don't repeat the network /
    fake-`webbrowser` plumbing here.
    """

    async def test_codex_option_visible_when_openai_installed(self) -> None:
        """`langchain-openai` is a hard dep, so `openai_codex` is always shown."""
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }
        assert "openai_codex" in ids

    async def test_disabled_codex_option_hidden(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A disabled `openai_codex` provider stays out of the auth manager."""
        config_path = tmp_path / "config.toml"
        config_path.write_text("""
[models.providers.openai_codex]
enabled = false
""")
        monkeypatch.setattr(model_config, "DEFAULT_CONFIG_PATH", config_path)
        model_config.clear_caches()
        monkeypatch.setattr(
            "deepagents_code.config_manifest.is_provider_package_installed",
            lambda provider: provider == "openai",
        )

        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            ids = {
                options.get_option_at_index(i).id for i in range(options.option_count)
            }

        assert "openai" in ids
        assert "openai_codex" not in ids

    async def test_codex_badge_reflects_signed_out_state(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing token store renders the "[sign in to chatgpt]" badge."""
        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches

        monkeypatch.setattr(
            codex_integration, "default_store_path", lambda: tmp_path / "missing.json"
        )
        clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            target = None
            for i in range(options.option_count):
                opt = options.get_option_at_index(i)
                if opt.id == "openai_codex":
                    target = opt
                    break
        assert target is not None
        assert "sign in to chatgpt" in str(target.prompt).lower()

    async def test_codex_selection_pushes_oauth_screen_when_signed_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Choosing `openai_codex` while signed out opens the OAuth modal."""
        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches
        from deepagents_code.tui.widgets.codex_auth import CodexAuthScreen

        # Stub the OAuth flow so the modal does not try to bind a real
        # loopback port or run a token exchange when it mounts.
        async def _fake_run(  # noqa: RUF029  # async signature dictated by protocol
            *_args: object, **_kwargs: object
        ) -> codex_integration.CodexAuthStatus:
            return codex_integration.CodexAuthStatus(
                logged_in=False, store_path=tmp_path / "missing.json"
            )

        monkeypatch.setattr(codex_integration, "run_browser_login", _fake_run)

        monkeypatch.setattr(
            codex_integration, "default_store_path", lambda: tmp_path / "missing.json"
        )
        clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            target_index: int | None = None
            for i in range(options.option_count):
                if options.get_option_at_index(i).id == "openai_codex":
                    target_index = i
                    break
            assert target_index is not None
            options.highlighted = target_index
            await pilot.pause()
            help_text = app.screen.query_one("#auth-manager-help", Static)
            assert "Enter sign in " in str(help_text.content)
            # We just need to observe that the screen is pushed *before* the
            # fake worker finishes; capture the screen class via the
            # `screen_stack` instead of asserting on `app.screen` (which the
            # fast fake worker may have already popped).
            pushed: list[type] = []
            original = app.push_screen

            def _capture(screen, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                pushed.append(type(screen))
                return original(screen, *args, **kwargs)

            monkeypatch.setattr(app, "push_screen", _capture)
            await pilot.press("enter")
            await pilot.pause()
        assert CodexAuthScreen in pushed

    async def test_codex_oauth_cancel_dismisses_modal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Esc after the OAuth worker starts dismisses the modal as cancelled."""
        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.tui.widgets.codex_auth import CodexAuthScreen

        async def _fake_run(
            *_args: object, **_kwargs: object
        ) -> codex_integration.CodexAuthStatus:
            await asyncio.Event().wait()
            return codex_integration.CodexAuthStatus(
                logged_in=True, store_path=tmp_path / "auth.json"
            )

        monkeypatch.setattr(codex_integration, "run_browser_login", _fake_run)

        results: list[bool | None] = []
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.push_screen(CodexAuthScreen(), results.append)
            await pilot.pause()
            await pilot.press("escape")
            for _ in range(5):
                await pilot.pause()
                if results:
                    break
        assert results == [False]

    async def test_codex_success_posts_credential_saved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A ChatGPT sign-in counts as a saved credential, like an API key."""
        from datetime import datetime, timedelta

        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches

        async def _signed_in(  # noqa: RUF029  # async signature dictated by protocol
            *_args: object, **_kwargs: object
        ) -> codex_integration.CodexAuthStatus:
            return codex_integration.CodexAuthStatus(
                logged_in=True,
                store_path=tmp_path / "missing.json",
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )

        monkeypatch.setattr(codex_integration, "run_browser_login", _signed_in)
        monkeypatch.setattr(
            codex_integration, "default_store_path", lambda: tmp_path / "missing.json"
        )
        clear_caches()
        closed: list[bool | None] = []
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager(initial_provider="openai_codex")
            await pilot.pause()
            manager = cast("AuthManagerScreen", app.screen)
            on_closed = manager._on_codex_closed

            def _record(result: bool | None) -> None:
                closed.append(result)
                on_closed(result)

            monkeypatch.setattr(manager, "_on_codex_closed", _record)
            await pilot.press("enter")
            for _ in range(50):
                await pilot.pause()
                if closed:
                    break
            await pilot.pause()

        assert closed == [True]
        assert app.credential_saved_count == 1

    async def test_codex_selection_when_signed_in_shows_signout_overlay(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A logged-in user sees the sign-out / re-auth overlay instead."""
        import json
        from datetime import datetime, timedelta

        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches
        from deepagents_code.tui.widgets.codex_auth import CodexSignedInScreen

        path = tmp_path / "auth.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "access_token": "fake",
                    "refresh_token": "fake",
                    "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
                    "account_id": "acct",
                    "plan_type": "plus",
                    "user_id": "u",
                    "id_token": None,
                }
            )
        )
        path.chmod(0o600)
        monkeypatch.setattr(codex_integration, "default_store_path", lambda: path)
        clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            target_index: int | None = None
            for i in range(options.option_count):
                if options.get_option_at_index(i).id == "openai_codex":
                    target_index = i
                    break
            assert target_index is not None
            options.highlighted = target_index
            await pilot.pause()
            help_text = app.screen.query_one("#auth-manager-help", Static)
            assert "Enter manage " in str(help_text.content)
            pushed: list[type] = []
            original = app.push_screen

            def _capture(screen, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                pushed.append(type(screen))
                return original(screen, *args, **kwargs)

            monkeypatch.setattr(app, "push_screen", _capture)
            await pilot.press("enter")
            await pilot.pause()
        assert CodexSignedInScreen in pushed

    async def test_codex_expired_token_shows_manage_and_pushes_signed_in(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An expired access token is still a session: manage, not sign in.

        The row badges an expired token as `[chatgpt]` because the saved
        refresh token renews it on use, so the footer has to agree — and
        sign-out has to stay reachable, which only the signed-in overlay
        offers.
        """
        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches
        from deepagents_code.tui.widgets.codex_auth import (
            CodexAuthScreen,
            CodexSignedInScreen,
        )

        path = tmp_path / "auth.json"
        self._write_token(path, expired=True)
        monkeypatch.setattr(codex_integration, "default_store_path", lambda: path)

        async def _fake_run(  # noqa: RUF029  # async signature dictated by protocol
            *_args: object, **_kwargs: object
        ) -> codex_integration.CodexAuthStatus:
            return codex_integration.CodexAuthStatus(logged_in=False, store_path=path)

        monkeypatch.setattr(codex_integration, "run_browser_login", _fake_run)
        clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            target_index = next(
                i
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai_codex"
            )
            options.highlighted = target_index
            await pilot.pause()
            help_text = app.screen.query_one("#auth-manager-help", Static)
            assert "Enter manage " in str(help_text.content)
            pushed: list[type] = []
            original = app.push_screen

            def _capture(screen, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                pushed.append(type(screen))
                return original(screen, *args, **kwargs)

            monkeypatch.setattr(app, "push_screen", _capture)
            await pilot.press("enter")
            await pilot.pause()
        assert CodexSignedInScreen in pushed
        assert CodexAuthScreen not in pushed

    @staticmethod
    def _write_token(path: Path, *, expired: bool = False) -> None:
        """Write a ChatGPT token bundle at `path` with 0600 permissions.

        The token is unexpired unless `expired` is true.
        """
        import json
        from datetime import datetime, timedelta

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "access_token": "fake",
                    "refresh_token": "fake",
                    "expires_at": (
                        datetime.now(UTC) + timedelta(hours=-1 if expired else 1)
                    ).isoformat(),
                    "account_id": "acct",
                    "plan_type": "plus",
                    "user_id": "u",
                    "id_token": None,
                }
            ),
            encoding="utf-8",
        )
        path.chmod(0o600)

    async def test_signout_dispatch_deletes_token(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`SIGN_OUT` from the overlay deletes the token and re-labels the row.

        The footer reads the status cached when the option list was built, so
        signing out only re-labels the row if the dispatch invalidates that
        cache — this fails if either `clear_caches` or the refresh is dropped.
        """
        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches
        from deepagents_code.tui.widgets.codex_auth import CodexSignedInAction

        path = tmp_path / "auth.json"
        self._write_token(path)
        monkeypatch.setattr(codex_integration, "default_store_path", lambda: path)
        clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            options = app.screen.query_one("#auth-manager-options", OptionList)
            help_text = app.screen.query_one("#auth-manager-help", Static)
            options.highlighted = next(
                i
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai_codex"
            )
            await pilot.pause()
            assert "Enter manage " in str(help_text.content)

            manager = cast("AuthManagerScreen", app.screen)
            manager._on_codex_signed_in_closed(CodexSignedInAction.SIGN_OUT)
            await pilot.pause()
            # Signing out drops the row out of the configured block, so the
            # cursor's index now points at a different provider; re-find the
            # ChatGPT row rather than assuming the cursor followed it.
            options.highlighted = next(
                i
                for i in range(options.option_count)
                if options.get_option_at_index(i).id == "openai_codex"
            )
            await pilot.pause()
            assert "Enter sign in " in str(help_text.content)
        assert not path.exists()

    async def test_reauth_dispatch_pushes_oauth_screen(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`REAUTH` from the overlay opens a fresh sign-in flow."""
        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.model_config import clear_caches
        from deepagents_code.tui.widgets.codex_auth import (
            CodexAuthScreen,
            CodexSignedInAction,
        )

        store = tmp_path / "missing.json"

        async def _fake_run(  # noqa: RUF029  # async signature dictated by protocol
            *_args: object, **_kwargs: object
        ) -> codex_integration.CodexAuthStatus:
            return codex_integration.CodexAuthStatus(logged_in=False, store_path=store)

        monkeypatch.setattr(codex_integration, "run_browser_login", _fake_run)
        monkeypatch.setattr(codex_integration, "default_store_path", lambda: store)
        clear_caches()
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            app.show_manager()
            await pilot.pause()
            manager = cast("AuthManagerScreen", app.screen)
            pushed: list[type] = []
            original = app.push_screen

            def _capture(screen, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                pushed.append(type(screen))
                return original(screen, *args, **kwargs)

            monkeypatch.setattr(app, "push_screen", _capture)
            manager._on_codex_signed_in_closed(CodexSignedInAction.REAUTH)
            await pilot.pause()
        assert CodexAuthScreen in pushed

    async def test_codex_oauth_success_dismisses_true_with_plan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The worker SUCCESS path dismisses `True` and toasts the plan."""
        from datetime import datetime, timedelta

        from deepagents_code.integrations import openai_codex as codex_integration
        from deepagents_code.tui.widgets.codex_auth import CodexAuthScreen

        async def _fake_run(  # noqa: RUF029  # async signature dictated by protocol
            *_args: object, **_kwargs: object
        ) -> codex_integration.CodexAuthStatus:
            return codex_integration.CodexAuthStatus(
                logged_in=True,
                store_path=tmp_path / "auth.json",
                expires_at=datetime.now(UTC) + timedelta(hours=1),
                plan_type="plus",
                account_id="acct",
            )

        monkeypatch.setattr(codex_integration, "run_browser_login", _fake_run)

        results: list[bool | None] = []
        notices: list[str] = []
        app = _AuthHostApp()
        async with app.run_test() as pilot:
            original_notify = app.notify

            def _capture_notify(message, *args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                notices.append(str(message))
                return original_notify(message, *args, **kwargs)

            monkeypatch.setattr(app, "notify", _capture_notify)
            app.push_screen(CodexAuthScreen(), results.append)
            for _ in range(10):
                await pilot.pause()
                if results:
                    break
        assert results == [True]
        assert any("plus" in note for note in notices)


class TestRegionEndpointMapping:
    """Round-trip tests for the region <-> endpoint single-source table."""

    def test_fixed_saas_regions_round_trip(self) -> None:
        """Each fixed-SaaS region maps to an endpoint that maps back to it."""
        from deepagents_code.config import LANGSMITH_US_ENDPOINT

        for region in (Region.US, Region.EU):
            assert _region_for_endpoint(_ENDPOINT_BY_REGION[region]) == region
        # The US alias URL (what `--base-url us` persists) also classifies as US.
        assert _region_for_endpoint(LANGSMITH_US_ENDPOINT) == Region.US

    def test_self_hosted_endpoint_is_custom(self) -> None:
        """Any endpoint outside the SaaS set classifies as Custom."""
        assert _region_for_endpoint("https://self.example.com") == Region.CUSTOM


async def test_key_input_never_copies_or_cuts_its_value() -> None:
    """Textual's copy sends the selection to the terminal as OSC 52."""
    from textual.app import App, ComposeResult

    from deepagents_code.tui.widgets.auth import _SecretInput

    class _Host(App[None]):
        def compose(self) -> ComposeResult:
            yield _SecretInput(value="sk-secret", password=True)

    app = _Host()
    async with app.run_test() as pilot:
        field = app.query_one(_SecretInput)
        field.focus()
        field.action_select_all()
        await pilot.press("ctrl+c")
        await pilot.press("ctrl+x")
        value = field.value

    assert app.clipboard == ""
    assert value == "sk-secret"
