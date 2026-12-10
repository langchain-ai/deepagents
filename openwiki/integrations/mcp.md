---
type: integration
title: Model Context Protocol Integration
description: Configure and operate Talon Model Context Protocol servers, including reload behavior, managed configuration updates, OAuth authorization, and safe credential persistence.
tags: [mcp, talon, oauth, configuration, security]
sources:
  - id: openwiki-source-6a038e6e1a11f450bcafce54
    resource: repo://libs/talon/deepagents_talon/__main__.py
  - id: openwiki-source-31e40ff79779f51cafd03f01
    resource: repo://libs/talon/deepagents_talon/mcp_auth.py
  - id: openwiki-source-111101dcd1462ff54277b1fc
    resource: repo://libs/talon/deepagents_talon/mcp_config.py
  - id: openwiki-source-d98b6d615a63b95a7c893810
    resource: repo://libs/talon/deepagents_talon/mcp_middleware.py
  - id: openwiki-source-983a454564593f4639e342ed
    resource: repo://libs/talon/deepagents_talon/mcp_oauth.py
  - id: openwiki-source-82cac27adeecff8a900a40fa
    resource: repo://libs/talon/deepagents_talon/mcp.py
  - id: openwiki-source-665a21e2fbd09a89d3f13ac0
    resource: repo://libs/talon/deepagents_talon/runtime.py
verified:
  - by: openwiki/0.4.2
    at: 2026-12-03T08:05:09.116Z
generated: { by: "openwiki/0.4.2", at: "2026-12-03T08:05:09.116Z" }
---

# Model Context Protocol Integration

Talon loads MCP servers as part of its agent tool surface. An MCP definition can launch a local process, connect to a remote endpoint, and convey credentials, so treat its configuration and any admitted server as operator-controlled, security-sensitive input. MCP configuration management and approval prompts mediate normal agent changes; they are not process containment. See [Talon Runtime Integration](/openwiki/integrations/talon.md), [Permissions and Human-in-the-Loop Controls](/openwiki/concepts/permissions-hitl.md), and [Security operations](/openwiki/operations/security.md).

## Configuration, loading, and server state

Talon selects exactly one JSON document: `DEEPAGENTS_TALON_MCP_CONFIG` from Talon's configuration environment takes precedence over the process environment, otherwise the path is `~/.deepagents/.mcp.json`. A missing or non-file path produces an empty MCP surface. The document must have an `mcpServers` object; server names may contain only letters, digits, `_`, and `-`.

An enabled server resolves `${NAME}` and `${NAME:-default}` using the Talon environment first and then the process environment. Resolution covers command, URL, arguments, environment, headers, and an OAuth client secret. A missing required variable or malformed reference rejects configuration before connecting. Disabled entries are copied without environment resolution, connection, or authentication, so `enabled: false` is a safe way to unload a server whose credentials are currently unavailable.

Talon supports `stdio`, SSE, and streamable HTTP; `http`, `streamable_http`, and `streamable-http` select the latter. Stdio needs a command and string arguments, uses non-persistent processes, and rejects execution-affecting environment variables such as `LD_PRELOAD`, `PYTHONPATH`, and `BASH_ENV`. Remote entries need a URL and string headers. OAuth and a static `Authorization` header cannot be combined. Discovery/listing has a 30-second budget, and each server's configuration, connection, protocol, or timeout failure is recorded independently so usable siblings remain available.

`MCPServerInfo` maintains a strict state contract: `ok` has no error; every non-`ok` state has an error and no tools; and `pending_reconnect` is valid only for `disabled`. The status vocabulary is `ok`, `unauthenticated`, `awaiting_reconnect`, `error`, and `disabled`. OAuth failures that require login become `unauthenticated`; other isolated failures become `error`.

Loaded tools are named `<server>_<tool>`, marked as Talon MCP tools, sorted, and represented in server metadata. A server may set exactly one nonempty `allowedTools` or `disabledTools` list; case-sensitive glob patterns match both the prefixed and original tool name. `skillOnly` keeps an MCP tool available to skills while excluding it from ordinary MCP tool search.

## Provider and runtime lifecycle

`MCPToolProvider` is constructed during Talon startup, loads tools, and appends management capabilities: `get_mcp_server_status`, `authenticate_mcp_server` when an OAuth server exists, `reload_mcp_configuration`, `get_mcp_configuration`, and `update_mcp_server`. It rejects collisions between those names and a loaded MCP tool. The CLI also provides `deepagents-talon mcp config` to show the selected path and `deepagents-talon mcp login <server>` for terminal OAuth login; `--mcp-config` overrides the path for that login command.

A reload request increments the provider revision. Refreshes are serialized: a cancellation leaves the revision unapplied and therefore retryable, whereas another load failure records the revision as applied to avoid retrying the same invalid change indefinitely. The runtime serializes replacement too: it builds a replacement graph before swapping its tool and graph references. Consequently, a failed reload leaves the prior graph usable. Saved changes and successful authorization apply on a later turn; running turns and tasks retain their original graph snapshot. `get_agent_tools` reports inactive saved changes or a failed MCP reload.

```mermaid
sequenceDiagram
    participant Operator
    participant Provider as MCP tool provider
    participant Runtime as Talon runtime
    participant Graph as Agent graph

    Operator->>Provider: update or request reload
    Provider->>Provider: increment refresh revision
    Runtime->>Provider: refresh before next turn
    Provider->>Provider: load selected configuration
    Provider-->>Runtime: replacement tools or error
    Runtime->>Graph: build replacement graph
    Runtime->>Runtime: atomically replace tools and graph
    Note over Runtime,Graph: Existing turns keep their original graph
```

*Reload constructs the next graph before activation, so an invalid replacement does not discard the active MCP tool snapshot.*

Talon's MCP middleware preserves marked MCP schemas when a compatible OpenAI model uses tool search or the Responses API. On an MCP tool call it omits an empty value only for an optional string-like parameter, binds the tool-call ID as the authorization invocation, and converts an MCP protocol error into an error `ToolMessage` without exposing the error's data payload. Other exceptions propagate normally.

## Managed configuration updates and approval

`MCPConfigStore` gives the model a narrow interface rather than raw file access. `get_mcp_configuration` returns managed server fields with strings redacted except transport/auth enums and exact `${ENV_VAR}` references, plus a process-local HMAC revision. `update_mcp_server` adds, replaces, or removes one complete server definition only when its expected revision matches. It locks the path, opens only a regular non-symlink file, and atomically publishes a private replacement; stale or busy updates return a conflict. Unknown stored fields are hidden from the model but preserved across managed updates.

`update_mcp_server` is normally subject to Talon's exact-name approval policy. On an auto-approved invocation, a submitted `<redacted>` restores the unseen stored value at the same location, but it may not accompany any managed change other than `allowedTools` or `disabledTools`: changing a command, transport, URL, or another routing field could redirect a retained credential. An approved update may make such a change, and an update that supplies no restored secret may use `${ENV_VAR}` references instead of literals.

A warning is logged when the configuration file or token directory lies inside the agent workspace, but that warning and the managed API are not a confidentiality boundary. Talon's normal shell backend can use an accessible absolute path and bypass redaction or the update API. Keep literal secrets out of MCP JSON, use environment references, and use an OS account, keyring, or sandbox boundary when the Talon process itself must not read a credential.

## OAuth authorization and credential persistence

Set `auth: "oauth"` only on a remote server. Ordinary loading is non-interactive: if no stored token exists, Talon reports `unauthenticated` and directs the operator to login instead of opening an authorization flow. `authenticate_mcp_server` is available only for configured OAuth servers and authenticates one server at a time. An attended channel invocation binds authorization to its tool-call ID and channel handler; URL/device-code presentation and callback collection are scoped to that binding. Scheduled and background work without such a handler receives guidance to use `deepagents-talon mcp login <server>`.

```mermaid
sequenceDiagram
    participant Agent as Attended Talon turn
    participant Provider as MCP tool provider
    participant Channel as Channel handler
    participant OAuth as OAuth server
    participant Store as Credential storage

    Agent->>Provider: authenticate_mcp_server
    Provider->>OAuth: start authorization
    OAuth->>Channel: authorization URL or device code
    Channel-->>OAuth: matching callback when required
    OAuth->>Store: persist grant and expiry
    Provider->>Provider: schedule reload
    Provider-->>Agent: completed
```

*Persisting credentials schedules a future reload even if later notification or session teardown fails.*

`FileTokenStorage` isolates token files by endpoint plus non-default client settings and stores tokens, registration, and absolute expiry under `~/.deepagents/mcp-tokens`. It uses owner-only directories/files, a lock for read-modify-write updates, and atomic private JSON writes. An expiry-aware provider restores the stored expiry after restart. A refresh response without `refresh_token` retains the stored token, while a fresh interactive grant without one clears a prior refresh token rather than attaching a possibly revoked grant.

Explicit OAuth settings support `client_id`, `client_secret`, `token_endpoint_auth_method`, `callback_url`, and `scopes`. A confidential `client_secret` must be the complete raw `${ENV_VAR}` reference, must have a `client_id`, and is resolved only while loading. It is excluded from repr, token-file persistence, and the credential-storage identity. It is attached only when the persisted registration has the matching client ID; secret rotation or changing public to confidential client mode therefore retains the compatible grant without writing the secret to disk. Callback URLs, when explicit, must be canonical HTTP loopback URLs with an explicit non-default port and path and no credentials, query, or fragment.

OAuth discovery, registration, device authorization, and refresh use a dedicated HTTPS-only, proxy-ignoring SSRF-safe client. Endpoint validation rejects unsafe or private destinations, credentials in URLs, issuer mismatch where required, redirects, oversized JSON responses, and unbounded name resolution. The OAuth client does not trust ambient proxy configuration.

## Operations and focused validation

1. Place the selected configuration outside the agent workspace where possible; set `DEEPAGENTS_TALON_MCP_CONFIG` for a non-default path.
2. Use `enabled: false` to deactivate a server without resolving its fields. For a remote OAuth server, run `deepagents-talon mcp login <server>` interactively, then allow the next turn to reload; verify active tools with `get_agent_tools`.
3. Treat `reload_mcp_configuration` and an `update_mcp_server` success as scheduled activation, not proof that an existing turn changed capabilities. Diagnose invalid definitions before expecting a retry, because non-cancellation reload failures are considered applied.
4. Put client secrets in an environment variable referenced as `${NAME}`; never write a literal `oauth.client_secret` or rely on a `${NAME:-default}` fallback for it.

Focused coverage is in `libs/talon/tests/test_mcp.py` for configuration, isolated loading, state, filtering, login, and revision behavior; `libs/talon/tests/test_mcp_auth.py` for storage, refresh-token semantics, safe OAuth networking, and confidential clients; `libs/talon/tests/unit_tests/test_mcp_config.py` for redaction, locking, compare-and-swap, approval-sensitive secret reuse, and workspace warnings; and `libs/talon/tests/test_mcp_middleware.py` for schema, argument, authorization-context, and protocol-error behavior.

## Related pages

- [Talon Runtime Integration](/openwiki/integrations/talon.md)
- [Permissions and Human-in-the-Loop Controls](/openwiki/concepts/permissions-hitl.md)
- [Security operations](/openwiki/operations/security.md)
- [Runtime behavior](/openwiki/architecture/runtime-behavior.md)
