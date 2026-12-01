---
type: integration
title: MCP Integration
description: Configure, trust, load, authenticate, and operate MCP servers in dcode and Talon. Covers configuration provenance, server status, OAuth lifetime, timeouts, private status APIs, and isolated failures.
tags: [mcp, dcode, talon, oauth, configuration, security]
sources:
  - id: openwiki-source-2fb89d2b59c886d0cb3ee3ea
    resource: repo://libs/code/deepagents_code/config_manifest.py
  - id: openwiki-source-7f6b98925b5f1ba065df3a04
    resource: repo://libs/code/deepagents_code/config.py
  - id: openwiki-source-8b4f8f6f9fb3f7e2799571e1
    resource: repo://libs/code/deepagents_code/launch_status.py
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
  - id: openwiki-source-7e241f30f5c7753642ea34d5
    resource: repo://libs/code/deepagents_code/model_api.py
  - id: openwiki-source-ea1089f0d7536fbc96c64866
    resource: repo://libs/code/deepagents_code/offload_api.py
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
    at: 2026-12-01T08:05:31.416Z
generated: { by: "openwiki/0.4.2", at: "2026-12-01T08:05:31.416Z" }
---

# MCP Integration

MCP configuration is security-sensitive: it may launch a local program, make remote requests, and attach credentials. dcode resolves layered configuration behind project-trust controls; Talon loads one selected JSON file and offers narrow management tools for it. In both systems, MCP configuration, server names and error text, and tool responses are untrusted integration input.

> Discovery, provenance, redaction, workspace placement, and an approval prompt are not OS-level containment. An admitted stdio server can execute with the dcode or Talon process identity; an admitted remote server can receive whatever headers or credentials that process supplies. Use separate identities, a keyring, or process isolation when a server must not access a secret.

## dcode: resolve, trust, then activate

`resolve_and_load_mcp_tools()` is the common resolver. It discovers the profile user `.mcp.json`, `<project-root>/.deepagents/.mcp.json`, and `<project-root>/.mcp.json`, then layers trusted plugin definitions and finally an explicit `--mcp-config`; later definitions win by server name. The explicit file is highest precedence and its load error is fatal. Discovery and plugin problems instead become server-status entries, so independent servers can still load. `--no-mcp` short-circuits all loading.

Project discovery is not authorization. The resolver merges project winners before applying user-owned trust policy, so an approval for a shadowed definition cannot authorize its replacement. A matching scoped approval (project root and definition fingerprint) or whole-project trust can enable a winner; an explicit deny wins. If the trust policy cannot be read, whole-project trust fails closed. Plugin installation is the trust decision for bundled servers, but the same deny policy applies to them.

`[mcp].disabled_servers` is a persistent, name-based deny list. It prevents connection for every same-named effective definition while retaining a `disabled` status entry; an unreadable managed deny policy disables every merged server. Project `.env` input cannot self-authorize MCP: it is blocked from execution-affecting and project-MCP trust/approval controls.

### Activation pipeline and failure isolation

The resolver deep-copies a definition and expands only `${VAR}` and `${VAR:-default}` in supported fields (`command`, `url`, `args`, `env`, `headers`, and `oauth`). Bare `$VAR` remains literal; malformed braces and required-unset values fail that server. Explicit OAuth settings are limited to Slack `auth: oauth` configuration and are validated without exposing secrets.

After trust is decided, dcode independently resolves environment values, preflights stdio, creates a transport, connects, lists tools, adapts schemas, and filters tools. Environment, preflight, connection, and adaptation errors settle as a status for that server rather than aborting siblings. Details derived from interpolated configuration are redacted.

```mermaid
flowchart TD
    Discover["Discover and merge definitions"] --> Trust["Apply trust and disabled policy"]
    Trust --> Prepare["Resolve environment and preflight"]
    Prepare --> Connect["Connect and list tools"]
    Connect --> Adapt["Adapt and filter tools"]
    Adapt --> Ready["Return tools and metadata"]
    Prepare --> Failed["Record server status"]
    Connect --> Failed
    Adapt --> Failed
```

*Each dcode server proceeds independently after policy resolution, preserving usable siblings when one definition fails.*

### Status, loading progress, and reconnect

`MCPServerInfo` is a strict status contract: `ok` has no error, while any other status has an error and no tools. dcode statuses are `ok`, `unauthenticated`, `awaiting_reconnect`, `error`, `disabled`, and `untrusted`; Talon has all except `untrusted`. `pending_reconnect` is permitted only for a dcode `disabled` entry, which represents an optimistic re-enable awaiting a reconnect.

Following a successful dcode OAuth login, the TUI can show `awaiting_reconnect`: credentials are persisted but the running LangGraph graph still has the previous tool snapshot. The `/mcp` viewer mediates login, persistent disable toggles, error details, and reconnect requests. An app-owned server can restart immediately or after active work; a remote server that the client cannot restart is refused. Thus neither a login nor a toggle changes active tools until reload/restart succeeds.

The local server exposes this asynchronous launch state at `GET /dcode/mcp/status` for loopback callers only. The versioned snapshot separates runtime state (`building`, `ready`, or `failed`) from MCP state (`pending`, `settled`, `disabled`, or `failed`), reports settled/total discovery progress, and includes server metadata only when discovery settled. Public error text is bounded and redacted; raw third-party errors are reduced to safe categories while full detail stays in server logs. The workspace binding response likewise returns the runtime's MCP metadata after it has built the workspace runtime.

When dcode renders MCP status in model context, it omits an untrusted project server entirely. Error text is treated as untrusted: control/deceptive content is removed, the result is flattened and bounded, and it is isolated as error detail. This mitigates displayed diagnostic injection; it does not make MCP output safe.

## dcode calls, deadlines, and lifetime

Exported tool names are deterministic and provider-safe while metadata keeps the original identity. A server may have exactly one `allowedTools` or `disabledTools` list; literal or glob entries match original or exported names. Static `Authorization` takes precedence over OAuth. Otherwise explicit OAuth or a stored token is used; an explicitly OAuth-configured server without a stored token becomes `unauthenticated` without connecting.

`mcp_tool_middleware()` omits an empty string only for optional string-like parameters, preserving required and explicitly non-string values. It bounds each call with `mcp.tool_timeout`, a finite floating-point value from 1 to 900 seconds. An invalid high-precedence value is skipped so resolution can fall through. A timeout cancels the local await and warns that server-side work may continue, so retrying can duplicate work.

Discovery has an independent per-server budget: `startupTimeout` in a server definition overrides `[mcp].startup_timeout` / `DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT`. Global startup values are finite values from 1 to 600 seconds (default 30); simultaneous setup/discovery is capped at eight pipelines. A deadline becomes that server's failure status, and abandoned discovery receives bounded cleanup rather than retaining the entire load.

`MCPSessionManager` preserves FastMCP router/backend resources across reloads, protecting in-flight calls, and performs bounded best-effort cleanup. Stateless discovery closes its discovery resources and reconnects the owning server at invocation; a supplied manager overrides that behavior. The LangGraph server requests stateless discovery with a process-wide event-loop session manager, while local metadata preload cleans up its temporary manager.

## dcode OAuth credentials

`FileTokenStorage` keys credentials by safe server identity, resolved endpoint, and client identity. It atomically persists tokens, public OAuth metadata, registration, and absolute expiry in the profile state directory. The expiry-aware provider serializes refresh through a cross-process token-file lock and rereads storage after acquiring it, avoiding reuse of a refresh token another process rotated.

`dcode mcp login <server>` resolves the same effective, trust-gated configuration and environment before choosing token storage. Routine load remains non-interactive: OAuth challenges, missing credentials, and unusable refresh credentials become actionable `unauthenticated` statuses.

## Talon: selected configuration and managed updates

Talon reads one JSON `mcpServers` document from `DEEPAGENTS_TALON_MCP_CONFIG` in Talon's environment or the process environment, defaulting to `~/.deepagents/.mcp.json`; a missing file means no servers. It validates names and `enabled` flags. Enabled entries resolve `${NAME}` and `${NAME:-default}` against the Talon environment before the process environment; disabled entries are copied without resolution or connection.

Talon supports stdio, SSE, and streamable HTTP (`http` aliases streamable HTTP). Stdio requires a command and string arguments and rejects dangerous execution-affecting environment variables. Remote servers require a URL and string headers; OAuth cannot coexist with a static `Authorization` header. Tool-list loading has its own timeout. Each load failure becomes `error` or `unauthenticated`, preserving sibling servers.

Talon prefixes names as `<server>_<tool>`, marks MCP tools in metadata, can mark them `skillOnly`, applies one allow or deny filter, and sorts output. `MCPToolProvider` adds status, authorization, reload, and configuration-management tools and rejects name collisions. Its revision-based reload is serialized: cancellation remains retryable, while a non-cancellation failure is marked applied rather than retried indefinitely. Reload affects future tool snapshots; use `get_agent_tools` to verify it.

`get_mcp_configuration` returns a redacted managed-field view with an HMAC revision rather than raw content. `update_mcp_server` performs a locked, no-follow, atomic compare-and-swap update and schedules reload. Reusing `<redacted>` at the same location preserves an unseen secret; consequently an auto-approved update preserving a redacted value may change only tool filters, not execution or routing fields. This is mediation, not containment: Talon's execution-capable default shell can bypass the management API and read accessible paths.

## Talon OAuth and attended authorization

Talon isolates credential files by endpoint and non-default OAuth settings, records absolute expiry, uses owner-only directory/file modes, and atomically persists under a lock. A refresh response that omits `refresh_token` retains the old one, while a new interactive grant does not retain a possibly revoked old grant.

OAuth discovery, registration, device authorization, and refresh use a proxy-ignoring, HTTPS-only SSRF-safe client. It validates endpoints, rejects redirects, bounds DNS/response handling, and validates metadata before credential-bearing requests. In an attended turn, `authenticate_mcp_server` binds authorization to its invocation and channel handler; after credentials persist it schedules reload even if later event delivery or teardown fails. Unattended/background work instead directs the operator to `deepagents-talon mcp login <server>`.

```mermaid
sequenceDiagram
    participant Agent as Talon agent turn
    participant Provider as MCP provider
    participant Channel as Authorization handler
    participant OAuth as OAuth provider
    participant Store as Token storage

    Agent->>Provider: authenticate_mcp_server
    Provider->>OAuth: Open authorized session
    OAuth->>Channel: Send URL or device code
    Channel-->>OAuth: Return callback if needed
    OAuth->>Store: Persist credentials
    Provider-->>Agent: Schedule reload
```

*Authorization is tied to an attended invocation; persisted credentials survive subsequent delivery or teardown failures.*

## Operations and focused tests

For dcode, use `dcode mcp config` to inspect discovery paths and `dcode mcp login <server>` to authorize a remote server. Reconnect or restart after login and after a disable-state change. Set `mcp.tool_timeout` and `mcp.startup_timeout` to bounded seconds values; use per-server `startupTimeout` only when that server needs a distinct discovery budget.

Focused dcode coverage in `libs/code/tests/unit_tests/test_mcp_tools.py` exercises precedence, trust, timeout, filtering, status, and cleanup paths. `test_mcp_config.py`, `test_launch_status.py`, and `test_config_manifest.py` cover interpolation, safe status exposure, and bounds. Talon MCP and OAuth tests cover isolated loading, managed updates, redaction/locking, and attended authorization.

## Related pages

- [Code agent architecture](/openwiki/architecture/code-agent.md)
- [Configuration layering](/openwiki/concepts/config-layering.md)
- [Talon Runtime Integration](/openwiki/integrations/talon.md)
- [Security operations](/openwiki/operations/security.md)
- [Run a dcode session](/openwiki/workflows/run-dcode-session.md)
