---
type: configuration architecture
title: dcode Configuration Layering
description: How dcode resolves cached configuration generations, controls dotenv trust, preserves startup fast paths, and transfers typed invocation settings to its server process.
tags: [configuration, deepagents-code, bootstrap, precedence, startup, server, security]
verified:
  - by: openwiki/0.4.2
    at: 2026-12-01T08:05:31.416Z
sources:
  - id: openwiki-source-1728494bdd59604ce9b5f65b
    resource: repo://libs/code/deepagents_code/_server_config.py
  - id: openwiki-source-074ce96a8baea27a6c43328b
    resource: repo://libs/code/deepagents_code/client/launch/server.py
  - id: openwiki-source-2fb89d2b59c886d0cb3ee3ea
    resource: repo://libs/code/deepagents_code/config_manifest.py
  - id: openwiki-source-7f6b98925b5f1ba065df3a04
    resource: repo://libs/code/deepagents_code/config.py
  - id: openwiki-source-52d96f61bc4737f02a18cf79
    resource: repo://libs/code/deepagents_code/configuration/resolver.py
  - id: openwiki-source-2e03fee957625ca21a1c21af
    resource: repo://libs/code/deepagents_code/main.py
  - id: openwiki-source-216ca680d81dc35eb4d3e76e
    resource: repo://libs/code/deepagents_code/mcp_config.py
  - id: openwiki-source-2843d86bbaef4173c77ca3e1
    resource: repo://libs/code/tests/unit_tests/test_config.py
  - id: openwiki-source-6fafd399a848bd81dad433e6
    resource: repo://libs/code/tests/unit_tests/test_mcp_config.py
  - id: openwiki-source-4df2bda291da47157bed7cbb
    resource: repo://libs/code/tests/unit_tests/test_reload.py
  - id: openwiki-source-54521cccedf4bf9153674a9d
    resource: repo://libs/code/tests/unit_tests/test_server_helpers.py
  - id: openwiki-source-0c1ad33c13d023a3467dbca9
    resource: repo://libs/code/tests/unit_tests/test_startup_fast_paths.py
generated: { by: "openwiki/0.4.2", at: "2026-11-29T08:04:04.517Z" }
---

# dcode Configuration Layering

`dcode` configuration is process-level policy and invocation state, not graph or thread state. It resolves durable and launch-time choices within a process, then explicitly transfers the invocation subset required by the separately spawned LangGraph server. Resolver caches, graph state, and mutable session state do not cross that boundary.

For model-selection detail, see [Profiles and models](/openwiki/concepts/profiles-models.md). For MCP usage, see [MCP](/openwiki/integrations/mcp.md), and for a session lifecycle see [Run a dcode session](/openwiki/workflows/run-dcode-session.md).

## Configuration surface, precedence, and generations

`config_manifest.py` is the canonical catalog for user-tunable scalar settings: option key, coercion, typed default, environment and TOML locations, optional CLI binding, and sensitivity metadata. Structured user tables retain dedicated typed loaders; the manifest exposes them only for discovery. Credential-carrying structured tables are redacted so `dcode config` can report presence and source without printing secrets.

The shared `ConfigResolver` processes ranked providers, where the lower number wins:

1. managed TOML policy;
2. parsed session CLI flags;
3. retained runtime reload values where applicable;
4. process environment;
5. user `~/.deepagents/config.toml`;
6. the typed manifest default.

Providers coerce their own inputs and return found, unset, or invalid results. A malformed numeric, list, duration, ISO value, boolean token, or wrong-typed TOML value is diagnosed and falls through to the next provider instead of preventing sibling settings from resolving. Managed policy can therefore mask a CLI value; manifest reporting preserves source/provenance and can identify a masked flag. Options declared to merge restrictions use their declared merge behavior rather than ordinary replacement.

A resolver is a cached process generation, keyed by active config paths and carrying one installed CLI provider. `install_cli_provider()` deliberately neither imports model configuration nor reads TOML: it stores parsed argv for the first real resolver access, preserving help-path performance. A second, different provider is rejected rather than silently changing the CLI tier. An explicit reload refreshes the served generation; an on-disk edit alone does not change an already cached resolver. In particular, a supplied managed snapshot from a different generation must be installed through `refresh_managed=True`, not silently discarded.

`dcode config` uses the same manifest/resolver model as runtime reads, so inspection and execution cannot maintain divergent schemas. It can expose values, sources, and set-via locations; `dcode config path` discovers managed/user config, dotenv, and relevant state locations.

## Dotenv discovery is a trust-gated input

Bootstrap discovers the nearest project `.env` by walking upward from the start directory, but project loading is conditional on the resolver-backed `startup.read_project_dotenv` decision. The loader first reads that toggle from the trusted global dotenv against the original environment; if that file cannot be read, it fails closed by skipping project dotenv rather than disregarding a user opt-out. The project file loads before the global profile dotenv, and both sit below the caller environment: a shell value wins, while the global file fills only a project-file gap. Files interpolate against the original baseline, so one dotenv layer cannot supply a value used while expanding another layer.

A project dotenv is not a general policy channel. It cannot set dangerous startup controls or user-level decisions such as project-MCP allow/deny lists, Auto classifier model or deadline, extension trust, plugin-cache location, shell allow-list, extra skills directories, forked subagents, or the upstream recursion default. It also cannot choose destinations for credentials: built-in model-provider base-URL variables, LangSmith endpoints, and provider-specific `base_url_env` names found in configuration are denied in both canonical and `DEEPAGENTS_CODE_`-prefixed forms. The global dotenv and shell remain trusted sources for those choices.

`resolve_env_var()` supplies a separate credential convention: a present `DEEPAGENTS_CODE_{NAME}` wins over `{NAME}`, even when empty (an empty prefixed value suppresses the canonical value). Code which reads the environment directly does not acquire this convention automatically. New settings should therefore use the appropriate manifest/provider or an intentional direct-read contract.

## Startup paths and lazy bootstrap

`cli_main()` prints version before parsing. Otherwise it parses arguments and installs the light CLI provider before normal resolution. Bare command-group help returns before settings bootstrap. `config`, `auth path`, `doctor`, and completion dispatch before the managed-policy health gate; other non-help paths require enforceable managed policy and exit with status 78 when it cannot be enforced. State migration and credential access occur only afterward.

```mermaid
flowchart TD
    Entry["CLI entry"] --> Version{"Version only"}
    Version -->|yes| Print["Print version and exit"]
    Version -->|no| Parse["Parse arguments and install CLI provider"]
    Parse --> Help{"Bare help"}
    Help -->|yes| HelpExit["Return without settings bootstrap"]
    Help -->|no| Diagnostic{"Config auth path doctor or completion"}
    Diagnostic -->|yes| Dispatch["Dispatch lightweight command"]
    Diagnostic -->|no| Gate["Require healthy managed policy"]
    Gate --> Normal["Migrate state and access settings"]
    Normal --> Bootstrap["Lazy bootstrap on credential access"]
```

This shows the command-level startup decision points; parsing a CLI option is not settings bootstrap or runtime initialization.

Bootstrap is process-local, lock-protected, and one-shot. Before dotenv changes it snapshots LangSmith selectors; it establishes project context, loads dotenv, refreshes logging, preserves the original LangSmith project, and applies stored tracing/auth settings. Errors are logged, and the completion flag is set in `finally`, so a partial bootstrap proceeds with the current environment rather than retrying indefinitely. The server is a separate interpreter and has independent bootstrap and resolver state.

Subprocess regression tests protect this boundary: help-only commands must neither import heavy agent/model/LangChain/LangGraph/Textual/HTTP modules nor complete bootstrap. Lightweight diagnostics also skip bootstrap, while credential-resolving auth commands complete it so dotenv-loaded credentials are visible.

## Model and MCP configuration consumers

Model construction first canonicalizes or infers the provider/model specification and checks `models.allowed`. This policy gate precedes stored-credential bridging, provider profiles, and provider imports, so a rejected model cannot copy credentials to environment variables or trigger provider initialization. Provider kwargs layer profile/configuration and explicit `--model-params`; explicit parameters win. Configured profile overrides are applied before explicit CLI profile overrides. A configured override assignment failure warns, while an explicit CLI override failure is fatal.

MCP server configuration uses the active environment snapshot rather than blindly reading live process environment. It expands only `${VAR}` and `${VAR:-default}` in supported `command`, `url`, `args`, `env`, `headers`, and `oauth` fields. The `:-` form uses its default for unset or empty variables; an unset required value or malformed braced expression is an error, and resolution returns a copied configuration rather than mutating the input. Approval previews use the same expansion semantics but do not fail: unset values are displayed as placeholders and secret-looking variable names are masked.

These consumer-specific rules are not additional scalar-resolver ranks. Model profile metadata is merged during model construction, and MCP interpolation is applied to a server definition under the run's environment snapshot.

## Typed client-to-server handoff

`ServerConfig` is the explicit transport contract between client and server interpreter. The client builds it from parsed launch choices and project context, normalizing launch-relative paths such as MCP configuration paths to absolute paths. It serializes fields into `DEEPAGENTS_CODE_SERVER_*` variables, encoding structured fields as JSON; `None` means remove the variable rather than transmit an ambiguous empty string. The server reconstructs and validates the payload with `ServerConfig.from_env()`.

```mermaid
flowchart TD
    Args["CLI arguments and project context"] --> Config["Build normalized ServerConfig"]
    Config --> Serialize["Serialize server environment fields"]
    Parent["Sanitized parent environment"] --> ChildEnv["Build child environment"]
    Serialize --> ChildEnv
    ChildEnv --> Spawn["Spawn langgraph dev"]
    Spawn --> Rebuild["ServerConfig from environment"]
    Rebuild --> Resolve["Server resolves its own runtime settings"]
```

This is the client-to-server handoff, not a shared-memory configuration cache. `ServerConfig` validates security-relevant invariants at the boundary, including non-empty shell and filesystem lists, mandatory `read_file` in a filesystem allowlist, and valid numeric retry/recursion values. New fields need a typed default, validation, serialization, parsing, and a decision about whether they belong in invocation transport or server-resolved policy.

The spawned environment is also constrained: dotenv-loaded, startup-hijack, and control-plane values are removed; profile and internal carrier values are pinned against caller overrides. Launch `PYTHONPATH` is retained only in an owned carrier for later approval-gated shell execution, not handed to the server interpreter as an import-path override.

## Safe changes and focused tests

When adding a setting:

- Put scalar cross-surface settings in the manifest with coercion, default, source, redaction, and merge behavior. Keep structured tables in their typed loader.
- Test precedence, masking, and invalid-value fallthrough, plus cache/reload behavior when source snapshots change.
- Decide whether a new environment setting is safe for a project dotenv. Any trust decision, startup/import control, endpoint, or credential-routing input should have an explicit boundary.
- For server-needed launch intent, add a validated `ServerConfig` field and a serialization round trip; do not rely on an inherited ad-hoc environment variable.
- Preserve help and diagnostic fast paths by avoiding heavy imports and settings bootstrap before their dispatch.
- For model or MCP changes, test policy before credential/provider side effects and test environment interpolation/validation under an explicit environment snapshot.
