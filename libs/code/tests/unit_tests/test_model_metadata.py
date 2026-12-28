"""Server metadata resolution and client failure isolation."""

import json
import tomllib
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock, patch

import pytest
from starlette.requests import Request

from deepagents_code.app import DeepAgentsApp
from deepagents_code.client.remote_client import RemoteAgent
from deepagents_code.config import runtime_state
from deepagents_code.launch_status import RuntimeBuildError
from deepagents_code.model_api import model_metadata
from deepagents_code.model_config import ModelConfigError
from deepagents_code.model_metadata import ModelMetadata, ModelPurpose
from deepagents_code.workspace import WorkspaceConflictError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def clear_model_config_cache() -> Iterator[None]:
    """Keep policy loaded from temporary configs from leaking between tests."""
    from deepagents_code.model_config import clear_caches

    clear_caches()
    yield
    clear_caches()


def _request(payload: object) -> Request:
    receive = AsyncMock(
        return_value={"type": "http.request", "body": json.dumps(payload).encode()}
    )

    return Request({"type": "http", "path_params": {"thread_id": "thread"}}, receive)


@pytest.fixture
def model_runtime(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    runtime = SimpleNamespace(
        model_metadata=ModelMetadata("test", "custom", 4096, frozenset({"video"})),
        model_environment={},
    )
    monkeypatch.setattr(
        "deepagents_code.model_api.require_thread_workspace",
        AsyncMock(return_value=SimpleNamespace(cwd="/workspace")),
    )
    monkeypatch.setattr(
        "deepagents_code.server_graph._workspace_runtime",
        AsyncMock(return_value=runtime),
    )
    monkeypatch.setattr(
        "deepagents_code.server_graph._resolve_bound_workspace_config",
        AsyncMock(
            return_value=SimpleNamespace(
                profile_overrides={"max_input_tokens": 4096}, cli_max_retries=2
            )
        ),
    )
    return runtime


@pytest.fixture
def model_api_client(monkeypatch: pytest.MonkeyPatch) -> RemoteAgent:
    """Connect the real client to the model endpoints without network I/O."""
    from json import loads

    from deepagents_code.model_api import model_catalog

    async def post(path: str, *, json: dict[str, object]) -> dict[str, object]:
        handler = model_catalog if path.endswith("/models") else model_metadata
        response = await handler(_request(json))
        assert response.status_code == 200
        return loads(bytes(response.body))

    remote = RemoteAgent("http://test")
    monkeypatch.setattr(remote, "_workspace_for_thread", AsyncMock(return_value={}))
    graph = Mock()
    graph.client.http.post = AsyncMock(side_effect=post)
    monkeypatch.setattr(remote, "_get_graph", lambda: graph)
    return remote


async def test_cold_model_requests_do_not_wait_for_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Start without a cached binding, as on the first /model after launch."""
    import asyncio

    import httpx

    from deepagents_code import offload_api, server_graph
    from deepagents_code._server_config import ServerConfig
    from deepagents_code.config import active_environment
    from deepagents_code.launch_status import LaunchStatus
    from deepagents_code.model_catalog import ModelCatalog

    monkeypatch.setenv("DEEPAGENTS_CODE_SERVER_DB_PATH", str(tmp_path / "sessions.db"))
    config = ServerConfig(cwd=str(tmp_path), interactive=True)
    status = LaunchStatus()
    discovering = asyncio.Event()

    async def build_tools(*_args: object, **_kwargs: object) -> None:
        discovering.set()
        await asyncio.Event().wait()

    def catalog(**_kwargs: object) -> ModelCatalog:
        assert active_environment() is status.model_environment
        return ModelCatalog(models=["custom:test"], providers={}, profiles={})

    model = SimpleNamespace(
        model_name="test",
        provider="custom",
        model=SimpleNamespace(profile=None),
        context_limit=4096,
        unsupported_modalities=frozenset(),
        apply_to_runtime_state=Mock(),
    )
    monkeypatch.setattr(ServerConfig, "from_env", lambda: config)
    monkeypatch.setattr(server_graph, "LAUNCH_STATUS", status)
    monkeypatch.setattr(server_graph, "_workspace_runtime_lock", asyncio.Lock())
    monkeypatch.setattr(
        server_graph, "_get_runtime", server_graph._build_runtime_factory(status=status)
    )
    monkeypatch.setattr(server_graph, "_build_tools", build_tools)
    monkeypatch.setattr(server_graph, "_configure_server_tracing", Mock())
    monkeypatch.setattr(server_graph, "_server_tracing_settings", None)
    monkeypatch.setattr("deepagents_code.config.create_model", Mock(return_value=model))
    monkeypatch.setattr("deepagents_code.model_catalog.load_model_catalog", catalog)
    monkeypatch.setattr(
        "deepagents_code.configuration.service.require_healthy_managed_config", Mock()
    )
    remote = RemoteAgent("http://test")
    remote.set_workspace(str(tmp_path))
    thread = {"configurable": {"thread_id": "thread"}}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=offload_api.app), base_url="http://test"
    ) as client:

        async def post(path: str, *, json: dict[str, object]) -> object:
            response = await client.post(path, json=json)
            response.raise_for_status()
            return response.json()

        graph = Mock()
        graph.client.http.post = post
        monkeypatch.setattr(remote, "_get_graph", lambda: graph)
        build = asyncio.create_task(server_graph.get_server_runtime())
        try:
            async with asyncio.timeout(5):
                await discovering.wait()
                assert (await remote.aget_model_catalog(thread)).models == [
                    "custom:test"
                ]
                assert (await remote.aresolve_model(thread)) == status.model_metadata
                result = await remote.aresolve_model(
                    thread, "custom:test", purpose="auxiliary"
                )
                assert result.model_name == "test"
                assert not remote._workspaces
                assert not build.done()
        finally:
            build.cancel()
            await asyncio.gather(build, return_exceptions=True)
    assert status.model_environment is None


async def test_model_snapshot_requires_matching_runtime(tmp_path: Path) -> None:
    """A matching cwd alone cannot authorize another runtime's environment."""
    from deepagents_code import server_graph
    from deepagents_code._server_config import ServerConfig
    from deepagents_code.launch_status import LaunchStatus

    config = ServerConfig(cwd=str(tmp_path), model="custom:old")
    binding = await server_graph._default_workspace_binding(config)
    assert binding is not None
    status = LaunchStatus(
        runtime_key=server_graph._runtime_cache_key(binding),
        model_environment={"MODEL_VERSION": "old"},
    )
    status.publish_model(ModelMetadata("old", "custom"), deferred_failures=True)
    assert "MODEL_VERSION" not in json.dumps(status.snapshot())
    current = ServerConfig(cwd=str(tmp_path), model="custom:new")
    with (
        patch.object(server_graph, "LAUNCH_STATUS", status),
        patch.object(
            server_graph, "_resolve_bound_workspace_config", return_value=current
        ),
        patch.object(
            server_graph,
            "_workspace_runtime",
            side_effect=RuntimeBuildError("not ready"),
        ),
        pytest.raises(RuntimeBuildError, match="not ready"),
    ):
        await server_graph.workspace_models(binding)


async def test_startup_metadata_works_despite_thread_workspace_conflicts() -> None:
    import httpx

    from deepagents_code.offload_api import app

    reason = "bound_elsewhere"
    metadata = ModelMetadata("test", "custom", 4096, frozenset({"video"}))
    with (
        patch(
            "deepagents_code.server_graph.startup_model_metadata",
            AsyncMock(return_value=metadata),
        ),
        patch(
            "deepagents_code.model_api.require_thread_workspace",
            AsyncMock(side_effect=WorkspaceConflictError(reason)),
        ),
        patch("deepagents_code.config.create_model") as create,
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            startup = await client.get("/dcode/model")
            switch = await client.post(
                "/dcode/threads/thread/model",
                json={"workspace": {}, "model_spec": "custom:new"},
            )
    assert startup.status_code == 200
    assert startup.json() == metadata.to_payload()
    assert switch.status_code == 409
    assert reason in switch.json()["detail"]
    create.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [RuntimeBuildError("unavailable"), RuntimeError("unavailable"), SystemExit(1)],
)
async def test_startup_metadata_unavailable(error: BaseException) -> None:
    from deepagents_code.model_api import startup_model_metadata

    with patch(
        "deepagents_code.server_graph.startup_model_metadata",
        AsyncMock(side_effect=error),
    ):
        response = await startup_model_metadata(_request({}))
    assert response.status_code == 503


@pytest.mark.parametrize("spec", [None, "custom:test"])
async def test_server_returns_only_metadata(
    spec: str | None, model_runtime: SimpleNamespace
) -> None:
    result = SimpleNamespace(
        model_name="test",
        provider="custom",
        context_limit=4096,
        unsupported_modalities=frozenset({"video"}),
        model=SimpleNamespace(profile=None),
    )
    with patch("deepagents_code.config.create_model", return_value=result) as create:
        response = await model_metadata(
            _request(
                {
                    "workspace": {},
                    "model_spec": spec,
                    "extra_kwargs": {"temperature": 0.5} if spec else None,
                }
            )
        )
    assert response.status_code == 200
    assert json.loads(bytes(response.body)) == model_runtime.model_metadata.to_payload()
    if spec is None:
        create.assert_not_called()
    else:
        create.assert_called_once_with(
            spec,
            extra_kwargs={"temperature": 0.5},
            profile_overrides={"max_input_tokens": 4096},
            cli_max_retries=2,
        )


@pytest.mark.parametrize("environment_available", [False, True])
async def test_switch_metadata_uses_runtime_environment(
    environment_available: bool, model_runtime: SimpleNamespace
) -> None:
    from deepagents_code.config import active_environment

    model_runtime.model_environment = (
        {"MODEL_VERSION": "original"} if environment_available else None
    )

    def resolve(_spec: str, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            model_name=active_environment()["MODEL_VERSION"],
            provider="custom",
            context_limit=None,
            unsupported_modalities=frozenset(),
            model=SimpleNamespace(profile=None),
        )

    with (
        patch(
            "deepagents_code.config._preview_dotenv_environ",
            return_value={"MODEL_VERSION": "edited"},
        ),
        patch.dict("os.environ", {"MODEL_VERSION": "process"}),
        patch("deepagents_code.config.create_model", side_effect=resolve) as create,
    ):
        response = await model_metadata(_request({"model_spec": "custom:test"}))

    if environment_available:
        assert response.status_code == 200
        assert json.loads(bytes(response.body))["model_name"] == "original"
    else:
        assert response.status_code == 503
        create.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"model_spec": 2},
        {"extra_kwargs": []},
        {"class_path": "untrusted.Model"},
        {"model_spec": "custom:test", "purpose": []},
        {"model_spec": "custom:test", "purpose": "unknown"},
        {"purpose": "auxiliary"},
        {"model_spec": "custom:test", "purpose": "auxiliary", "extra_kwargs": {}},
    ],
)
async def test_server_rejects_malformed_requests_before_model_creation(
    payload: object,
) -> None:
    with patch("deepagents_code.config.create_model") as create:
        response = await model_metadata(_request(payload))
    assert response.status_code == 422
    create.assert_not_called()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ModelConfigError("provider package unavailable"), 422),
        (SystemExit(1), 503),
    ],
)
async def test_server_resolution_failures_are_contained(
    error: BaseException, status: int
) -> None:
    with (
        patch(
            "deepagents_code.model_api.require_thread_workspace",
            AsyncMock(return_value=SimpleNamespace(cwd="/workspace")),
        ),
        patch(
            "deepagents_code.server_graph.workspace_models",
            AsyncMock(side_effect=error),
        ),
    ):
        response = await model_metadata(_request({"workspace": {}}))
    assert response.status_code == status


@pytest.mark.parametrize("same_model", [False, True])
async def test_failed_switch_preserves_all_active_state(
    same_model: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DeepAgentsApp()
    app._agent = RemoteAgent("http://test")
    app._model_override = "custom:old"
    app._model_params_override = {"temperature": 0.2}
    monkeypatch.setattr(runtime_state, "model_name", "old")
    monkeypatch.setattr(runtime_state, "model_provider", "custom")
    monkeypatch.setattr(runtime_state, "model_context_limit", 4096)
    monkeypatch.setattr(
        runtime_state, "model_unsupported_modalities", frozenset({"video"})
    )
    monkeypatch.setattr(app, "_mount_message", AsyncMock())
    with (
        patch.object(
            RemoteAgent,
            "aresolve_model",
            AsyncMock(side_effect=ConnectionError("server unavailable")),
        ),
        patch(
            "deepagents_code.model_config.get_provider_auth_status", return_value=None
        ),
        patch("deepagents_code.model_config.save_recent_model") as save,
        patch("deepagents_code.config.create_model") as create,
    ):
        await app._switch_model(
            "custom:old" if same_model else "custom:new",
            extra_kwargs={"temperature": 0.8},
        )
    assert app._model_override == "custom:old"
    assert app._model_params_override == {"temperature": 0.2}
    assert runtime_state.model_name == "old"
    assert runtime_state.model_provider == "custom"
    assert runtime_state.model_context_limit == 4096
    assert runtime_state.model_unsupported_modalities == frozenset({"video"})
    assert not app._model_switching
    save.assert_not_called()
    create.assert_not_called()


@pytest.mark.parametrize("status", [404, 422])
async def test_remote_surfaces_server_failure(
    status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx
    from langgraph_sdk.errors import APIStatusError

    remote = RemoteAgent("http://test")
    body = {"detail": "provider is not allowed"} if status == 422 else {}
    error = APIStatusError(
        "request failed",
        response=httpx.Response(status, request=httpx.Request("POST", "http://test")),
        body=body,
    )
    monkeypatch.setattr(remote, "_workspace_for_thread", AsyncMock(return_value={}))
    monkeypatch.setattr(
        remote,
        "_get_graph",
        Mock(
            return_value=SimpleNamespace(
                client=SimpleNamespace(
                    http=SimpleNamespace(post=AsyncMock(side_effect=error))
                )
            )
        ),
    )
    with pytest.raises(
        RuntimeError,
        match="provider is not allowed" if status == 422 else "Update or restart",
    ):
        await remote.aresolve_model(
            {"configurable": {"thread_id": "thread"}}, "custom:test"
        )


async def test_bare_switch_adopts_server_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_name = "claude-test"
    client_provider = "anthropic"
    server_provider = "google_anthropic_vertex"
    app = DeepAgentsApp()
    remote = RemoteAgent("http://test")
    app._agent = remote
    monkeypatch.setattr(app, "_mount_message", AsyncMock())
    monkeypatch.setattr(app, "_restore_effort_override", AsyncMock())
    monkeypatch.setattr(runtime_state, "model_name", model_name)
    monkeypatch.setattr(runtime_state, "model_provider", client_provider)
    monkeypatch.setattr(runtime_state, "model_context_limit", None)
    monkeypatch.setattr(runtime_state, "model_unsupported_modalities", frozenset())

    def resolve(_config: object, spec: str, **_kwargs: object) -> ModelMetadata:
        if spec != model_name:
            msg = "Only the server's inferred provider is available."
            raise ModelConfigError(msg)
        return ModelMetadata(model_name, server_provider, 4096)

    monkeypatch.setattr(remote, "aresolve_model", AsyncMock(side_effect=resolve))
    with (
        patch("deepagents_code.config.detect_provider", return_value=client_provider),
        patch(
            "deepagents_code.model_config.get_provider_auth_status",
            side_effect=AssertionError("client provider import"),
        ),
        patch(
            "deepagents_code.config.create_model",
            side_effect=AssertionError("client model construction"),
        ),
        patch(
            "deepagents_code.model_config.save_recent_model", return_value=True
        ) as save,
        patch("deepagents_code.model_config.touch_recent_model"),
    ):
        await app._switch_model(model_name)

    resolved_spec = f"{server_provider}:{model_name}"
    assert app._model_override == resolved_spec
    assert runtime_state.model_provider == server_provider
    assert runtime_state.model_context_limit == 4096
    save.assert_called_once_with(resolved_spec)


@pytest.mark.parametrize(
    ("command", "attribute"),
    [
        ("/offload model", "_summarization_model_override"),
        ("/auto model", "_auto_classifier_model"),
        ("/goal model", "_rubric_model"),
        ("/rubric model", "_rubric_model"),
    ],
)
async def test_auxiliary_selection_uses_server_environment_and_profile(
    command: str,
    attribute: str,
    model_runtime: SimpleNamespace,
    model_api_client: RemoteAgent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selectors consume server metadata without retargeting the main model."""
    from deepagents_code.config import active_environment

    app = DeepAgentsApp()
    app._agent = model_api_client
    app._lc_thread_id = "thread"
    app._model_override = "custom:main"
    model_runtime.model_environment = {"MODEL_VERSION": "server"}
    monkeypatch.setattr(runtime_state, "model_name", "main")
    monkeypatch.setattr(runtime_state, "model_provider", "custom")
    monkeypatch.setattr(runtime_state, "model_context_limit", 8192)
    monkeypatch.setattr(runtime_state, "model_unsupported_modalities", frozenset())
    messages = AsyncMock()
    monkeypatch.setattr(app, "_mount_message", messages)
    monkeypatch.setattr(app, "_persist_goal_rubric_state", AsyncMock(return_value=True))

    def resolve(spec: str, **kwargs: object) -> SimpleNamespace:
        assert spec == "alias"
        assert active_environment()["MODEL_VERSION"] == "server"
        assert kwargs["profile_overrides"] is None
        assert kwargs["cli_max_retries"] == 2
        return SimpleNamespace(
            model_name="resolved",
            provider="server_provider",
            context_limit=4096,
            unsupported_modalities=frozenset({"video"}),
            model=SimpleNamespace(profile={"structured_output": False}),
        )

    monkeypatch.setattr("deepagents_code.config.create_model", resolve)
    monkeypatch.setattr(
        "deepagents_code.config.detect_provider",
        Mock(side_effect=AssertionError("client provider inference")),
    )
    monkeypatch.setattr(
        "deepagents_code.model_config.get_provider_auth_status",
        Mock(side_effect=AssertionError("client authentication check")),
    )
    await app._handle_command(f"{command} alias")

    expected: dict[str, str | None] = {
        "_summarization_model_override": None,
        "_auto_classifier_model": None,
        "_rubric_model": None,
    }
    expected[attribute] = "server_provider:resolved"
    assert {name: getattr(app, name) for name in expected} == expected
    assert app._model_override == "custom:main"
    assert runtime_state.model_name == "main"
    assert runtime_state.model_provider == "custom"
    assert runtime_state.model_context_limit == 8192
    assert runtime_state.model_unsupported_modalities == frozenset()
    if command == "/auto model":
        assert any(
            "does not advertise structured output" in str(call.args[0]._content)
            for call in messages.await_args_list
        )


@pytest.mark.parametrize(
    "command",
    [
        "/offload model",
        "/auto model",
        "/rubric model",
    ],
)
async def test_auxiliary_resolution_failure_preserves_selections(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No selector confirms or persists a choice the server cannot validate."""
    from deepagents_code.tui.widgets.messages import ErrorMessage

    app = DeepAgentsApp()
    remote = RemoteAgent("http://test")
    app._agent = remote
    app._lc_thread_id = "thread"
    app._summarization_model_override = "custom:summary"
    app._auto_classifier_model = "custom:classifier"
    app._rubric_model = "custom:grader"
    app._rubric_model_recorded = True
    app._server_kwargs = {"auto_classifier_model": "custom:classifier"}
    messages = AsyncMock()
    persist = AsyncMock()
    monkeypatch.setattr(app, "_mount_message", messages)
    monkeypatch.setattr(app, "_persist_goal_rubric_state", persist)
    monkeypatch.setattr(
        remote,
        "aresolve_model",
        AsyncMock(side_effect=RuntimeError("Server provider unavailable")),
    )

    await app._handle_command(f"{command} custom:unavailable")

    assert app._summarization_model_override == "custom:summary"
    assert app._auto_classifier_model == "custom:classifier"
    assert app._rubric_model == "custom:grader"
    assert app._rubric_model_recorded is True
    assert app._server_kwargs == {"auto_classifier_model": "custom:classifier"}
    persist.assert_not_awaited()
    assert any(
        isinstance(call.args[0], ErrorMessage) for call in messages.await_args_list
    )


async def test_default_can_be_saved_before_server_connects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = DeepAgentsApp()
    app._connecting = True
    monkeypatch.setattr(app, "_mount_message", AsyncMock())
    with patch(
        "deepagents_code.config.create_model",
        side_effect=AssertionError("Saving config must not construct a model"),
    ):
        await app._handle_command("/model --default :gpt-test")

    with (tmp_path / "config.toml").open("rb") as handle:
        assert tomllib.load(handle)["models"]["default"] == "openai:gpt-test"
    assert app._model_override is None


@pytest.mark.parametrize(
    ("command", "selection"),
    [
        ("/model", "custom:new"),
        ("/offload model", "custom:new"),
        ("/auto model", "clear"),
    ],
)
async def test_connecting_model_choices_report_queue_and_startup_failure(
    command: str, selection: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed connection reports choices it could not apply."""
    app = DeepAgentsApp()
    notify = Mock()
    monkeypatch.setattr(app, "notify", notify)
    async with app.run_test() as pilot:
        await pilot.pause()
        app._connecting = True
        app._model_override = "custom:old"
        app._summarization_model_override = "custom:old"
        app._auto_classifier_model = "custom:old"
        app._rubric_model = "custom:old"
        app._rubric_model_recorded = True

        await app._handle_command(f"{command} {selection}")

        notify.assert_any_call(
            "Model selection will apply once the session is ready.", markup=False
        )
        app.on_deep_agents_app_server_start_failed(
            DeepAgentsApp.ServerStartFailed(error=RuntimeError("connection failed"))
        )
        await pilot.pause()

        assert app._startup_failure_widget is not None
        failure = str(app._startup_failure_widget._content)
        assert "Commands you ran while the server was starting" in failure
        assert "Run them again once it is up" in failure
        assert app._model_override == "custom:old"
        assert app._summarization_model_override == "custom:old"
        assert app._auto_classifier_model == "custom:old"
        assert app._rubric_model == "custom:old"


@pytest.mark.parametrize(
    ("command", "attribute"),
    [
        ("/offload model", "_summarization_model_override"),
        ("/auto model", "_auto_classifier_model"),
    ],
)
@pytest.mark.parametrize("allowed", [False, True])
async def test_auxiliary_choices_without_server_enforce_policy(
    command: str,
    attribute: str,
    allowed: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code.tui.widgets.messages import ErrorMessage

    (tmp_path / "config.toml").write_text('[models]\nallowed = ["custom:allowed"]\n')
    app = DeepAgentsApp()
    messages = AsyncMock()
    monkeypatch.setattr(app, "_mount_message", messages)
    spec = "custom:allowed" if allowed else "custom:blocked"
    with patch(
        "deepagents_code.config.create_model",
        side_effect=AssertionError("Saving config must not construct a model"),
    ):
        await app._handle_command(f"{command} {spec}")

    assert getattr(app, attribute) == (spec if allowed else None)
    assert (
        any(isinstance(call.args[0], ErrorMessage) for call in messages.await_args_list)
        is not allowed
    )


@pytest.mark.parametrize("spec", ["custom:blocked", "unknown-model", "custom:"])
async def test_invalid_default_without_server_preserves_config(
    spec: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepagents_code.tui.widgets.messages import ErrorMessage

    config = tmp_path / "config.toml"
    original = '[models]\ndefault = "custom:allowed"\nallowed = ["custom:allowed"]\n'
    config.write_text(original)
    app = DeepAgentsApp()
    messages = AsyncMock()
    monkeypatch.setattr(app, "_mount_message", messages)

    await app._handle_command(f"/model --default {spec}")

    assert config.read_text() == original
    assert any(
        isinstance(call.args[0], ErrorMessage) for call in messages.await_args_list
    )


@pytest.mark.parametrize(
    "command",
    [
        "/model",
        "/auto model",
        "/offload model",
        "/compact model",
        "/goal model",
        "/rubric model",
        "/criteria  model",
    ],
)
async def test_picker_opens_during_startup_but_mutations_queue(
    command: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepagents_code.model_catalog import CatalogProvider, ModelCatalog
    from deepagents_code.model_config import ProviderAuthState
    from deepagents_code.tui.widgets.model_selector import ModelSelectorScreen

    app = DeepAgentsApp()
    catalog = ModelCatalog(
        models=["custom:test"],
        profiles={},
        providers={"custom": CatalogProvider(state=ProviderAuthState.MISSING)},
    )
    monkeypatch.setattr(app, "_load_model_catalog", AsyncMock(return_value=catalog))
    async with app.run_test() as pilot:
        await pilot.pause()
        app._connecting = True
        await app._submit_input(command, "command")
        await pilot.pause()
        assert isinstance(app.screen, ModelSelectorScreen)
        assert app.screen._catalog is catalog
        await pilot.press("escape")
        change = f"{command} custom:test"
        await app._submit_input(change, "command")
        assert [item.text for item in app._pending_messages] == [change]


async def test_picker_saves_default_without_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from deepagents_code.model_catalog import CatalogProvider, ModelCatalog
    from deepagents_code.model_config import ProviderAuthState

    app = DeepAgentsApp()
    monkeypatch.setattr(
        app,
        "_load_model_catalog",
        AsyncMock(
            return_value=ModelCatalog(
                models=["custom:test"],
                profiles={},
                providers={"custom": CatalogProvider(state=ProviderAuthState.MISSING)},
            )
        ),
    )
    async with app.run_test() as pilot:
        app.push_screen(app._build_model_selector_screen())
        await pilot.pause()
        await pilot.press("ctrl+s")
        await pilot.pause()

        with (tmp_path / "config.toml").open("rb") as handle:
            assert tomllib.load(handle)["models"]["default"] == "custom:test"
        assert app._model_override is None


def test_invalid_structured_output_metadata_is_rejected() -> None:
    payload = ModelMetadata("test", "custom").to_payload()
    payload["structured_output"] = "false"
    with pytest.raises(TypeError, match="structured output"):
        ModelMetadata.from_payload(payload)


@pytest.mark.parametrize("purpose", ["main", "auxiliary"])
async def test_catalog_uses_workspace_environment_and_filters_profile_extensions(
    purpose: ModelPurpose,
    model_runtime: SimpleNamespace,
    model_api_client: RemoteAgent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from deepagents_code.config import active_environment
    from deepagents_code.model_config import (
        ModelConfig,
        ProviderAuthState,
        ProviderAuthStatus,
    )

    model_runtime.model_environment = {"MODEL_VERSION": "server"}
    monkeypatch.setattr(
        "deepagents_code.model_catalog.ModelConfig.load",
        Mock(return_value=ModelConfig()),
    )

    def available() -> dict[str, list[str]]:
        return {active_environment()["MODEL_VERSION"]: ["test"]}

    def profiles(*, cli_override: dict[str, object] | None) -> dict[str, object]:
        return {
            "server:test": {
                "profile": {
                    "max_input_tokens": cli_override["max_input_tokens"]
                    if cli_override
                    else 2048,
                    "private_extension": "must stay on the server",
                },
                "overridden_keys": frozenset({"max_input_tokens"})
                if cli_override
                else frozenset(),
            }
        }

    monkeypatch.setattr("deepagents_code.model_catalog.get_available_models", available)
    monkeypatch.setattr("deepagents_code.model_catalog.get_model_profiles", profiles)
    monkeypatch.setattr(
        "deepagents_code.model_catalog.get_provider_auth_status",
        lambda provider: ProviderAuthStatus(
            state=ProviderAuthState.NOT_REQUIRED,
            provider=provider,
        ),
    )
    catalog = await model_api_client.aget_model_catalog(
        {"configurable": {"thread_id": "thread"}},
        purpose=purpose,
    )
    assert catalog.models == ["server:test"]
    assert catalog.profiles["server:test"].profile == {
        "max_input_tokens": 4096 if purpose == "main" else 2048,
    }


@pytest.mark.parametrize(
    "payload", [[], {"purpose": []}, {"recommended_models": [3]}, {"current_spec": 4}]
)
async def test_catalog_rejects_invalid_requests(payload: object) -> None:
    from deepagents_code.model_api import model_catalog

    response = await model_catalog(_request(payload))
    assert response.status_code == 422
