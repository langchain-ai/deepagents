---
type: integration
title: MCP Integration
description: Configure, trust, load, authenticate, and operate MCP servers in dcode and Talon. Covers configuration provenance, remote and stdio safety, OAuth credential lifecycle, call deadlines, and reload behavior.
tags: [mcp, dcode, talon, oauth, configuration, security]
sources:
  - id: openwiki-source-2fb89d2b59c886d0cb3ee3ea
    resource: repo://libs/code/deepagents_code/config_manifest.py
  - id: openwiki-source-7f6b98925b5f1ba065df3a04
    resource: repo://libs/code/deepagents_code/config.py
  - id: openwiki-source-8896ee5af2462c92e51bfb6e
    resource: repo://libs/code/deepagents_code/local_context.py
  - id: openwiki-source-2e03fee957625ca21a1c21af
    resource: repo://libs/code/deepagents_code/main.py
  - id: openwiki-source-a97cce048cd7efd394ae7dca
    resource: repo://libs/code/deepagents_code/mcp_auth.py
  - id: openwiki-source-216ca680d81dc35eb4d3e76e
    resource: repo://libs/code/deepagents_code/mcp_config.py
  - id: openwiki-source-e59c3d25feac176713c41be3
    resource: repo://libs/code/deepagents_code/mcp_middleware.py
  - id: openwiki-source-f6d553e7afdf54acac36e7d3
    resource: repo://libs/code/deepagents_code/mcp_tools.py
  - id: openwiki-source-a9eb680bb6bdae179f52a3ac
    resource: repo://libs/code/deepagents_code/server_graph.py
  - id: openwiki-source-aad6a47bab3ae4304630d3c9
    resource: repo://libs/code/deepagents_code/tui/widgets/mcp_viewer.py
  - id: openwiki-source-31e40ff79779f51cafd03f01
    resource: repo://libs/talon/deepagents_talon/mcp_auth.py
  - id: openwiki-source-111101dcd1462ff54277b1fc
    resource: repo://libs/talon/deepagents_talon/mcp_config.py
  - id: openwiki-source-82cac27adeecff8a900a40fa
    resource: repo://libs/talon/deepagents_talon/mcp.py
verified:
  - by: openwiki/0.4.2
    at: 2026-11-29T08:04:04.517Z
generated: { by: "openwiki/0.4.2", at: "2026-11-29T08:04:04.517Z" }
---

# MCP Integration

MCP configuration is security-sensitive: it can launch a local program, make remote requests, and attach credentials. dcode and Talon both turn configured servers into agent tools, but dcode resolves layered configuration behind project-trust controls whereas Talon loads one operator-selected JSON file and exposes narrow management tools for it.

Treat configuration, server names and errors, and every MCP tool response as untrusted integration input. Trust gates decide which definitions are activated, and redaction or prompt sanitization limits particular disclosure or injection paths; neither makes a server response trustworthy or confines a process that can execute commands or read a secret.

> Discovery, provenance, project trust, environment interpolation, redaction, workspace placement, and sandbox choice are **not OS-level authorization boundaries**. They decide what the application will load or reveal; they do not prevent a process that can read a secret or execute a command from using it. Use OS-level isolation, a separate identity, a keyring, or a sandbox whose process cannot read the secret when that protection is required.

## dcode: resolution, trust, and activation

`resolve_and_load_mcp_tools()` is the resolver used by local startup and the server graph. It discovers the selected profile's user `.mcp.json`, then `<project-root>/.deepagents/.mcp.json`, then `<project-root>/.mcp.json`; later definitions win by server name. It then layers plugin-provided definitions and finally an explicit `--mcp-config` file. Thus the effective order is user, plugin, project, explicit. An explicitly selected file that cannot load is fatal; discovered-file and plugin-layer problems become status entries, allowing independent servers to remain usable. `--no-mcp` returns no tools or statuses.

Project discovery does not authorize a server. After precedence selects a project winner, user-owned policy can approve it with a scoped fingerprint approval or whole-config trust; explicit deny wins. `trust_project_mcp=None` and `False` do not grant whole-config trust, while `True` does. If the policy cannot be read, whole-config trust fails closed. This order matters: approval of a lower-precedence definition never approves a replacement that shadows it. Installing a plugin is the trust decision for its bundled servers, but the same user deny policy still applies.

`[mcp].disabled_servers` is a persistent, name-based deny list. It prevents connection for every same-named definition while retaining a `disabled` status entry; an unreadable managed deny policy disables every merged server. Use `--trust-project-mcp` only after reviewing project-provided definitions.

### Environment interpolation is not a trust channel

`resolve_mcp_server_env()` deep-copies the definition and expands only `${VAR}` and `${VAR:-default}` in `command`, `url`, `args`, `env`, `headers`, and `oauth`. Bare `$VAR` stays literal. The default form applies when the variable is unset or empty; malformed syntax and a missing required value fail that server. Explicit `oauth` settings are restricted to Slack `auth: oauth` servers and to a non-empty `client_id` plus optional non-empty `client_secret` without control characters.

A repository `.env` cannot self-authorize MCP. `startup.read_project_dotenv` is resolved before the project dotenv is loaded; it may be supplied through managed policy, the process environment, a trusted global dotenv, TOML, or the default. Project dotenv values that affect execution, endpoints, or project-MCP trust/approval are blocked, and an unreadable global dotenv makes dcode skip the project dotenv.

After policy is applied, dcode independently resolves environment values, preflights stdio, builds a transport, connects and lists tools, adapts schemas, and filters tools. Environment-resolution, preflight, connection, and adaptation failures become per-server metadata rather than aborting siblings. When raw configuration interpolates environment values, setup, connection, and construction detail is redacted to avoid echoing resolved secrets.

```mermaid
flowchart TD
    Source["Discover and merge configuration"] --> Trust["Apply trust and disabled policy"]
    Trust --> Resolve["Resolve environment and preflight"]
    Resolve --> Connect["Connect and list tools"]
    Connect --> Adapt["Adapt and filter tools"]
    Adapt --> Ready["Return tools and server metadata"]
    Resolve --> Failed["Record blocked or failed status"]
    Connect --> Failed
    Adapt --> Failed
```

*Each dcode server is activated in isolation, so one failure does not withdraw tools loaded from another server.*

### `MCPServerInfo` status contract

Both runtimes enforce a construction-time invariant: an `ok` row has no error; every non-`ok` row has an error and no tools. dcode statuses are `ok`, `unauthenticated`, `awaiting_reconnect`, `error`, `disabled`, and `untrusted`; Talon has all except `untrusted`. An `untrusted` dcode project definition awaits approval and is intentionally omitted from local-context prompt inventory.

`awaiting_reconnect` is a dcode UI status used after successful OAuth login while the LangGraph server has not reloaded tools. Separately, `pending_reconnect` is valid **only** on a `disabled` entry: it preserves reconnect guidance when a TUI toggle has re-enabled a server but a reconnect is still required. A new load must create the `ok` entry before tools become available.

When dcode includes status in local model context, an unapproved project's entry is omitted entirely. Error text is treated as untrusted: hidden or control characters are flattened, whitespace and length are bounded, and the result is isolated in an `<error>` delimiter. This is a prompt-injection and log-forging mitigation for displayed diagnostics, not a reason to trust MCP output or grant a definition access.

Remote activation prefers a static `Authorization` header over OAuth. Otherwise explicit OAuth configuration or a stored token is used. An explicitly OAuth-configured server with no stored token becomes `unauthenticated` without attempting a connection. Routine loading is non-interactive; OAuth challenges and unusable refresh credentials likewise produce an actionable unauthenticated outcome.

Exported dcode names are deterministic and provider-safe, while metadata retains the original tool identity. A definition may use exactly one `allowedTools` or `disabledTools` filter. Literal and glob entries match original or exported names; unmatched entries warn but do not block startup.

## dcode invocation and lifetime boundaries

Production agent stacks install `mcp_tool_middleware()` for MCP calls. It omits empty strings only for optional string-like arguments, preserving required and explicitly non-string values. It applies the bounded `mcp.tool_timeout` wall-clock budget. This setting accepts finite floating-point seconds from 1 through 900; an invalid higher-precedence value is ignored and resolution falls through to the next configuration source. On timeout it cancels the local await and returns an error `ToolMessage` warning that server-side work may continue, so retry can duplicate work. `ToolException` is left intact so tool-local actionable errors are not hidden.

`MCPSessionManager` retains FastMCP router and backend resources across reloads so in-flight tools retain their resources, then uses bounded best-effort cleanup. A genuinely stateless load closes discovery resources and reconnects the owning server per tool call; an externally supplied manager wins over that conversion. The LangGraph server uses stateless discovery with a process-wide, event-loop-bound manager to create backend sessions lazily on invocation; the local app's metadata preload cleans up its temporary manager.

## dcode OAuth and local UI/reload boundary

`FileTokenStorage` isolates credentials by safe server identity plus resolved endpoint and configured client identity. It persists tokens, public OAuth metadata, client registration, and an absolute expiry sidecar under the selected profile state directory; mutations serialize and replace atomically. The expiry-aware provider restores expiry and metadata, and uses a cross-process token-file lock. It reloads storage after acquiring that lock before deciding whether to refresh, avoiding reuse of a rotated refresh token.

`dcode mcp login <server>` is the interactive entrypoint for remote HTTP/SSE transports. It resolves effective trust-gated configuration and environment before choosing storage identity. The local `/mcp` viewer provides login, persistent disable toggles, error details, and reconnect requests. Following successful login, it records the transitional reconnect state and restarts an app-owned LangGraph server immediately or after active work completes; it refuses login when connected to a remote server it cannot restart. Persisted credentials therefore do not change the tool snapshot until reload or restart succeeds.

## Talon configuration, tools, and mediated updates

Talon reads one JSON `mcpServers` configuration selected by `DEEPAGENTS_TALON_MCP_CONFIG` from Talon's environment or the process environment, defaulting to `~/.deepagents/.mcp.json`. A missing file means no servers. It validates the document, server names, and `enabled` flags before connection. Enabled definitions resolve `${NAME}` and `${NAME:-default}` in command/URL, arguments, environment, and headers using the Talon environment before the process environment; disabled entries are copied, not resolved or connected.

Talon supports stdio, SSE, and streamable HTTP (`http` is an alias). Stdio requires a command and string arguments and rejects dangerous execution-affecting environment variables. Remote servers require URL and string headers; OAuth cannot be combined with a static `Authorization` header. A per-server load failure, including the tool-list timeout, is contained as `error` or `unauthenticated`, so siblings can load.

Talon prefixes tool names as `<server>_<tool>`, marks them as Talon MCP tools, optionally marks them skill-only, filters one allow or deny list, and sorts output. `MCPToolProvider` adds status, OAuth authentication, scheduled reload, and configuration-management tools, and rejects name collisions with those management tools. Reload is serialized and revision-based: cancellation leaves work eligible to retry, but a non-cancellation failure is marked applied rather than retried indefinitely. A scheduled reload only changes future tool snapshots; use `get_agent_tools` to verify it.

`get_mcp_configuration` provides a redacted managed-field view and an HMAC revision, not raw file contents. `update_mcp_server` compares that revision while holding a bounded sidecar lock, reads only a regular no-follow file, validates without opening a session, atomically replaces the document, and schedules reload. Repeating `<redacted>` at the same position preserves the stored string. An auto-approved update that preserves a redacted value may only change tool filters; it cannot alter other managed execution or routing fields that could redirect an unseen credential. Unknown hand-authored fields are retained but hidden.

This mediation and redaction are not containment. Talon's execution-capable default shell can read accessible paths and bypass the management API. Keep secrets as `${ENV_VAR}` references whose values are unavailable to the agent, or place them beyond the Talon process using OS isolation; a workspace location produces a warning, not a deny rule.

## Talon OAuth and attended authorization

Talon token storage isolates credentials by endpoint and non-default OAuth settings, applies owner-only directory/file modes, uses locked atomic persistence, and stores absolute expiry. Refresh responses preserve an old refresh token only when the response omits one; a new interactive grant does not retain a potentially revoked old grant.

OAuth discovery, registration, device authorization, and refresh use a proxy-ignoring HTTPS-only SSRF-safe client. It validates and resolves endpoints, rejects redirects, bounds responses and DNS resolution, and validates metadata before credential-bearing requests. Device flow is used when supported by discovery and a suitable public client; otherwise authorization-code flow delivers a URL and requires a callback matching the configured loopback redirect.

Within an admitted channel turn, `authenticate_mcp_server` binds authorization to the tool invocation. It reports completion or failure through the current channel handler and schedules reload after persisted credentials even if later session teardown or event delivery fails. Unattended jobs and background subagents lack that handler, so they fail with an explicit `deepagents-talon mcp login <server>` remedy rather than initiating an OAuth interaction.

```mermaid
sequenceDiagram
    participant Agent as Talon agent turn
    participant Provider as MCP tool provider
    participant Channel as Channel authorization handler
    participant OAuth as OAuth provider
    participant Store as Token storage
    participant Remote as MCP server

    Agent->>Provider: authenticate_mcp_server
    Provider->>OAuth: Open authenticated session
    OAuth->>Channel: Send URL or device code
    Channel-->>OAuth: Return callback when needed
    OAuth->>Store: Persist credentials
    OAuth->>Remote: Open session
    Provider-->>Agent: Complete and schedule reload
```

*Authorization is tied to an attended invocation; delivery failures cannot roll back credentials already persisted.*

## Operations and focused verification

For dcode, use `dcode mcp config` to inspect discovery paths and `dcode mcp login <server>` to authorize a remote OAuth server. Reconnect or restart after a login or disable-state change. Configure `mcp.tool_timeout` only with a bounded seconds value. For Talon, use `deepagents-talon mcp config`, `deepagents-talon mcp login <server>`, and the status/reload tools; verify activation after reload because active tasks retain the old capabilities.

Focused dcode tests include `libs/code/tests/unit_tests/test_mcp_config.py` for interpolation and Slack OAuth validation, plus `test_mcp_tools.py` for precedence, trust, failure isolation, filtering, and lifetime behavior. Talon tests in `libs/talon/tests/test_mcp.py` and `libs/talon/tests/unit_tests/test_mcp_config.py` exercise load and reload semantics, managed updates, redaction, locking, and failure behavior.

## Related pages

- [Configuration layering](/openwiki/concepts/config-layering.md)
- [Plugins](/openwiki/concepts/plugins.md)
- [ACP Integration](/openwiki/integrations/acp.md)
- [Talon Runtime Integration](/openwiki/integrations/talon.md)
- [Security operations](/openwiki/operations/security.md)
- [Testing guide](/openwiki/testing/testing-guide.md)
