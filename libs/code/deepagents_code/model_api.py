"""Launch metadata and workspace-bound model resolution in the server process."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from starlette.responses import JSONResponse

from deepagents_code.model_config import ModelConfigError
from deepagents_code.model_metadata import ModelMetadata
from deepagents_code.workspace import WorkspaceConflictError, require_thread_workspace

if TYPE_CHECKING:
    from starlette.requests import Request

logger = logging.getLogger(__name__)


async def startup_model_metadata(_request: Request) -> JSONResponse:
    """Read launch metadata without binding or validating a conversation thread.

    Args:
        _request: The startup metadata request.

    Returns:
        Cached launch model properties or an availability error.
    """
    from deepagents_code.server_graph import startup_model_metadata as resolve

    try:
        metadata = await resolve()
        return JSONResponse(metadata.to_payload())
    except Exception, SystemExit:
        logger.exception("Server startup model metadata is unavailable")
    return JSONResponse(
        {"detail": "Startup model metadata is unavailable. Restart the server."},
        status_code=503,
    )


async def launch_mcp_status(request: Request) -> JSONResponse:  # noqa: RUF029  # Starlette route handlers on the server loop are async
    """Report launch runtime and MCP discovery progress for the client.

    Never starts discovery or waits on the graph build; it reads the status the
    launch build reports into. Only loopback callers may read it, since the
    launching client always connects locally.

    Args:
        request: The status request.

    Returns:
        The versioned launch status snapshot, or 403 for non-loopback callers.
    """
    from deepagents_code.launch_status import LAUNCH_STATUS

    if not _is_loopback_client(request):
        return JSONResponse({"detail": "Forbidden"}, status_code=403)
    return JSONResponse(LAUNCH_STATUS.snapshot())


def _is_loopback_client(request: Request) -> bool:
    """Return whether the request comes from this machine's loopback interface.

    Returns:
        `True` for a loopback peer address.
    """
    import ipaddress

    client = request.client
    if client is None:
        return False
    try:
        return ipaddress.ip_address(client.host).is_loopback
    except ValueError:
        return False


async def model_metadata(request: Request) -> JSONResponse:
    """Resolve metadata without committing a model switch or running inference.

    Returns:
        Model properties or a validation/availability error.
    """
    from deepagents_code.server_graph import (
        _resolve_bound_workspace_config,
        _workspace_runtime,
    )

    try:
        body = await request.json()
        if not isinstance(body, dict) or body.keys() - {
            "workspace",
            "model_spec",
            "extra_kwargs",
            "purpose",
        }:
            return JSONResponse(
                {"detail": "Invalid model metadata request."}, status_code=422
            )
        spec = body.get("model_spec")
        params = body.get("extra_kwargs")
        purpose = body.get("purpose", "main")
        if (
            not isinstance(purpose, str)
            or purpose not in {"main", "auxiliary"}
            or (purpose == "auxiliary" and (spec is None or params is not None))
        ):
            return JSONResponse(
                {"detail": "Invalid model resolution purpose or parameters."},
                status_code=422,
            )
        if (spec is not None and (not isinstance(spec, str) or not spec)) or (
            params is not None and not isinstance(params, dict)
        ):
            return JSONResponse(
                {"detail": "Invalid model specification or parameters."},
                status_code=422,
            )
        binding = await require_thread_workspace(
            request.path_params["thread_id"], body.get("workspace")
        )
        if spec is None and params is not None:
            return JSONResponse(
                {"detail": "Model parameters require a model specification."},
                status_code=422,
            )
        runtime = await _workspace_runtime(binding)
        if spec is None:
            metadata = runtime.model_metadata
            if metadata is None:
                return JSONResponse(
                    {"detail": "Model metadata is unavailable."}, status_code=503
                )
        else:
            if runtime.model_environment is None:
                return JSONResponse(
                    {"detail": "Model resolution environment is unavailable."},
                    status_code=503,
                )
            config = await _resolve_bound_workspace_config(binding)

            def resolve() -> ModelMetadata:
                from deepagents_code.config import (
                    create_model,
                    use_environment,
                )

                with use_environment(runtime.model_environment):
                    result = create_model(
                        spec,
                        extra_kwargs=params,
                        profile_overrides=(
                            config.profile_overrides if purpose == "main" else None
                        ),
                        cli_max_retries=config.cli_max_retries,
                    )
                profile = result.model.profile
                structured_output = (
                    profile.get("structured_output") if profile else None
                )
                return ModelMetadata(
                    result.model_name,
                    result.provider,
                    result.context_limit,
                    result.unsupported_modalities,
                    structured_output=structured_output,
                )

            metadata = await asyncio.to_thread(resolve)
        return JSONResponse(metadata.to_payload())
    except WorkspaceConflictError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=409)
    except (ModelConfigError, TypeError, ValueError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=422)
    except Exception, SystemExit:
        logger.exception("Server model metadata resolution failed")
        return JSONResponse(
            {
                "detail": (
                    "The server could not resolve model metadata. "
                    "Check the server log and retry."
                )
            },
            status_code=503,
        )


async def model_catalog(request: Request) -> JSONResponse:
    """Discover selectable models in a thread's bound inference environment.

    Args:
        request: Catalog request, including workspace binding and model purpose.

    Returns:
        A catalog containing only model presentation and readiness metadata.
    """
    from deepagents_code.server_graph import (
        _resolve_bound_workspace_config,
        _workspace_runtime,
    )

    try:
        body = await request.json()
        if not isinstance(body, dict) or body.keys() - {
            "workspace",
            "purpose",
            "recommended_models",
            "current_spec",
        }:
            return JSONResponse(
                {"detail": "Invalid model catalog request."}, status_code=422
            )
        purpose = body.get("purpose", "main")
        recommendations = body.get("recommended_models", [])
        current_spec = body.get("current_spec")
        if (
            not isinstance(purpose, str)
            or purpose not in {"main", "auxiliary"}
            or not isinstance(recommendations, list)
            or not all(isinstance(spec, str) for spec in recommendations)
            or (current_spec is not None and not isinstance(current_spec, str))
        ):
            return JSONResponse(
                {"detail": "Invalid model catalog parameters."}, status_code=422
            )
        binding = await require_thread_workspace(
            request.path_params["thread_id"], body.get("workspace")
        )
        runtime = await _workspace_runtime(binding)
        config = await _resolve_bound_workspace_config(binding)
        if runtime.model_environment is None:
            return JSONResponse(
                {"detail": "Model environment is unavailable."}, status_code=503
            )

        def discover() -> dict[str, object]:
            from deepagents_code.config import use_environment
            from deepagents_code.model_catalog import load_model_catalog

            with use_environment(runtime.model_environment):
                catalog = load_model_catalog(
                    profile_overrides=config.profile_overrides
                    if purpose == "main"
                    else None,
                    recommended_models=recommendations,
                    current_spec=current_spec,
                )
            return catalog.model_dump(mode="json")

        return JSONResponse(await asyncio.to_thread(discover))
    except WorkspaceConflictError as exc:
        return JSONResponse({"detail": str(exc)}, status_code=409)
    except (ModelConfigError, TypeError, ValueError) as exc:
        return JSONResponse({"detail": str(exc)}, status_code=422)
    except Exception, SystemExit:
        logger.exception("Server model catalog discovery failed")
        return JSONResponse(
            {"detail": "Model catalog is unavailable. Check the server log and retry."},
            status_code=503,
        )
