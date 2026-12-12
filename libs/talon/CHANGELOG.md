# Changelog

## [0.1.3](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.1.2...deepagents-talon==0.1.3) (2026-12-12)


### Features

* **talon:** add a `send_file` tool for channel attachments ([#8019](https://github.com/langchain-ai/deepagents/issues/8019)) ([9db4ce1](https://github.com/langchain-ai/deepagents/commit/9db4ce12c4e3026f83f0292813e71df9c81fcca9))
* **talon:** add checkpointed planner workers and shared approvals ([#8217](https://github.com/langchain-ai/deepagents/issues/8217)) ([edbcd9e](https://github.com/langchain-ai/deepagents/commit/edbcd9e27c8d0499c64b80ec4463a57b6852c2b9))
* **talon:** add direct planner wakes and cron scheduling ([#8216](https://github.com/langchain-ai/deepagents/issues/8216)) ([85428df](https://github.com/langchain-ai/deepagents/commit/85428df49292eb2a52866b034f7e973f62681fe3))
* **talon:** add persistent planner and scoped home history ([#8215](https://github.com/langchain-ai/deepagents/issues/8215)) ([610b7ab](https://github.com/langchain-ai/deepagents/commit/610b7ab42a12b08a46ba2170a2ed5e9238c317a5))
* **talon:** add read-only `list_mcp_server_tools` catalog ([#8274](https://github.com/langchain-ai/deepagents/issues/8274)) ([8b778a3](https://github.com/langchain-ai/deepagents/commit/8b778a3150224ce4fd99834b0dacd52f416c8b6c))
* **talon:** batch MCP configuration changes under one approval ([#8297](https://github.com/langchain-ai/deepagents/issues/8297)) ([070b917](https://github.com/langchain-ai/deepagents/commit/070b91743c663c8a184fe76c4e166e9ead91a055))
* **talon:** combine MCP server status and catalog inspection ([#8293](https://github.com/langchain-ai/deepagents/issues/8293)) ([b5855f7](https://github.com/langchain-ai/deepagents/commit/b5855f782cb19d329e884513f81ec59b6c58ec45))
* **talon:** compact idle conversations after 55 minutes ([#8267](https://github.com/langchain-ai/deepagents/issues/8267)) ([c6eb70a](https://github.com/langchain-ai/deepagents/commit/c6eb70a9d7d416c6724798a2902f55ed2a48b9d5))
* **talon:** consolidate conversation and planner history tools ([#8294](https://github.com/langchain-ai/deepagents/issues/8294)) ([d2b514c](https://github.com/langchain-ai/deepagents/commit/d2b514cb9a69be8ef203da9cb56bd1db0a812fb1))
* **talon:** continue the conversation after MCP edits and login ([#8295](https://github.com/langchain-ai/deepagents/issues/8295)) ([934df91](https://github.com/langchain-ai/deepagents/commit/934df91f4297a0938511911008612ffffb5ec828))
* **talon:** enable deferred MCP tools by default ([#8242](https://github.com/langchain-ai/deepagents/issues/8242)) ([15418e7](https://github.com/langchain-ai/deepagents/commit/15418e7b6e2dd191b57d0c931acb94fe1d56117c))
* **talon:** load MCP schemas on exact-name selection ([#8234](https://github.com/langchain-ai/deepagents/issues/8234)) ([1082d79](https://github.com/langchain-ai/deepagents/commit/1082d79b5a7b4fdb200e7434507cc26245a73682))
* **talon:** move history reset to an operator-only CLI command ([#8306](https://github.com/langchain-ai/deepagents/issues/8306)) ([4a5c504](https://github.com/langchain-ai/deepagents/commit/4a5c504c06ccc89d6084ed22ee6dc4629ff1004b))
* **talon:** raise the recursion limit to 5000 and drop approval round caps ([#8292](https://github.com/langchain-ai/deepagents/issues/8292)) ([e38a5c2](https://github.com/langchain-ai/deepagents/commit/e38a5c2f7e90188e678f17b7818d14752de6199f))
* **talon:** read `AI_GATEWAY_API_KEY` for history embeddings on Vercel AI Gateway ([#8369](https://github.com/langchain-ai/deepagents/issues/8369)) ([ba0fdfc](https://github.com/langchain-ai/deepagents/commit/ba0fdfc399b4309fd0c0cd1d9c71bacf78d26c62))
* **talon:** remove the `import-fleet` command ([#8052](https://github.com/langchain-ai/deepagents/issues/8052)) ([f486823](https://github.com/langchain-ai/deepagents/commit/f48682313a8b2fca4f4a30904e90dbab3183a553))
* **talon:** search deferred MCP tools by keyword ([#8240](https://github.com/langchain-ai/deepagents/issues/8240)) ([6a10756](https://github.com/langchain-ai/deepagents/commit/6a10756bd88056c5eeded2bbf5969e9fbee6700b))


### Bug Fixes

* **deps:** raise dependency minimums to exclude orjson ([#8346](https://github.com/langchain-ai/deepagents/issues/8346)) ([dbc4481](https://github.com/langchain-ai/deepagents/commit/dbc4481ab5849af885c4dceae20e582cc53a50fc))
* **talon:** account for active MCP schemas in Context Doctor ([#8244](https://github.com/langchain-ai/deepagents/issues/8244)) ([55a9f33](https://github.com/langchain-ai/deepagents/commit/55a9f332814e6d16c255cbce53bd23d57486bc68))
* **talon:** bind small MCP tool sets on the first request ([#8270](https://github.com/langchain-ai/deepagents/issues/8270)) ([0e44250](https://github.com/langchain-ai/deepagents/commit/0e44250148e084599a569b297c2f925b11cef56a))
* **talon:** bound local model resource use ([#8254](https://github.com/langchain-ai/deepagents/issues/8254)) ([6dac17a](https://github.com/langchain-ai/deepagents/commit/6dac17a2866812109d377817a0d507816c1f3846))
* **talon:** bound remote MCP HTTP/SSE timeouts ([#8120](https://github.com/langchain-ai/deepagents/issues/8120)) ([11dccc5](https://github.com/langchain-ai/deepagents/commit/11dccc50a6d28052e081b3e886b21746b74c8ebf))
* **talon:** bump LangGraph and LangSmith dependency minimums ([#8341](https://github.com/langchain-ai/deepagents/issues/8341)) ([15d87d9](https://github.com/langchain-ai/deepagents/commit/15d87d92777e8e1bbe15ede25fbbba50b3b445ca))
* **talon:** clarify least-privilege tool scoping over main-vs-subagent restrictions ([#8325](https://github.com/langchain-ai/deepagents/issues/8325)) ([019342e](https://github.com/langchain-ai/deepagents/commit/019342e835148849da331ac261dd33f9b2424152))
* **talon:** close pending model spans when turns are cancelled ([#8237](https://github.com/langchain-ai/deepagents/issues/8237)) ([7aada8d](https://github.com/langchain-ai/deepagents/commit/7aada8d62699d9954e0f76e564d15246cf67521c))
* **talon:** download Discord attachments like other channels ([#8017](https://github.com/langchain-ai/deepagents/issues/8017)) ([94c0cb0](https://github.com/langchain-ai/deepagents/commit/94c0cb00f7630cb00ddc970532be738c76fbaf40))
* **talon:** drop stale summarization middleware from planner stack ([#8252](https://github.com/langchain-ai/deepagents/issues/8252)) ([5edfba7](https://github.com/langchain-ai/deepagents/commit/5edfba75142c2747ad047a400b9bbaf451e5b533))
* **talon:** drop the v3-only internal-call metadata from summary calls ([#8355](https://github.com/langchain-ai/deepagents/issues/8355)) ([f4aba35](https://github.com/langchain-ai/deepagents/commit/f4aba35682ec6e84ab372eca77c79f233547bf90))
* **talon:** exclude deferred MCP tools from context budgeting ([#8296](https://github.com/langchain-ai/deepagents/issues/8296)) ([443dc2d](https://github.com/langchain-ai/deepagents/commit/443dc2d2984814081e428e660ad1a279ae6f81fa))
* **talon:** expire idle deferred MCP selections ([#8269](https://github.com/langchain-ai/deepagents/issues/8269)) ([c5c0a01](https://github.com/langchain-ai/deepagents/commit/c5c0a0155e02859fb083218526da486313ff8811))
* **talon:** keep MCP status tool schema stable across reloads ([#8022](https://github.com/langchain-ai/deepagents/issues/8022)) ([87f6080](https://github.com/langchain-ai/deepagents/commit/87f6080d9f3375e0b41aa07a71ce0a8f1027dd9a))
* **talon:** leave conversation compaction to the runtime ([#8246](https://github.com/langchain-ai/deepagents/issues/8246)) ([e14301c](https://github.com/langchain-ai/deepagents/commit/e14301c8306262fbaeaab7e25a052e882280e38b))
* **talon:** let conversation summaries reuse the agent's cached prompt ([#8275](https://github.com/langchain-ai/deepagents/issues/8275)) ([fae7341](https://github.com/langchain-ai/deepagents/commit/fae7341381dae95edc893aed6c544745e39cae6d))
* **talon:** make empty wake and job listings visible ([#8304](https://github.com/langchain-ai/deepagents/issues/8304)) ([178f61c](https://github.com/langchain-ai/deepagents/commit/178f61cc4d7ce66dff5c5161af5df339ba86f9d3))
* **talon:** match the memory cache breakpoint to the one-hour prompt cache ([#8087](https://github.com/langchain-ai/deepagents/issues/8087)) ([8da2564](https://github.com/langchain-ai/deepagents/commit/8da2564b57f89795eb82f72ca38d54e9a5411e78))
* **talon:** narrow Planner tool discovery to a worker query ([#8319](https://github.com/langchain-ai/deepagents/issues/8319)) ([3aee7d0](https://github.com/langchain-ai/deepagents/commit/3aee7d0586626cb3bd80d79663e8ee69f4d9ce0d))
* **talon:** omit middleware trace inputs and reuse the hooks parser ([#8123](https://github.com/langchain-ai/deepagents/issues/8123)) ([3fc3d7c](https://github.com/langchain-ai/deepagents/commit/3fc3d7c2dec5b1427f5ca421905edd4c5ee1bb0c))
* **talon:** only attach `breakout` for supported channels ([#8247](https://github.com/langchain-ai/deepagents/issues/8247)) ([ad51e7c](https://github.com/langchain-ai/deepagents/commit/ad51e7c5106a342dfdddd58e320236fd1cd77a40))
* **talon:** parse chat commands from their first line only ([#8020](https://github.com/langchain-ai/deepagents/issues/8020)) ([374597a](https://github.com/langchain-ai/deepagents/commit/374597adebcc87b7c73b5a0ac85fb710dd650f81))
* **talon:** pass `ignore_case` through the planner `grep` override ([#8315](https://github.com/langchain-ai/deepagents/issues/8315)) ([f177d17](https://github.com/langchain-ai/deepagents/commit/f177d1770b743520c5a36c7c8cea24258d38cb19))
* **talon:** place Planner goals before the current turn ([#8305](https://github.com/langchain-ai/deepagents/issues/8305)) ([6201466](https://github.com/langchain-ai/deepagents/commit/6201466cdf8cb33588d285b854201d6c1c038420))
* **talon:** preserve deferred MCP tool selections across turns ([#8241](https://github.com/langchain-ai/deepagents/issues/8241)) ([eedfba0](https://github.com/langchain-ai/deepagents/commit/eedfba00b8f3ec7081285c9ea1059acd4aa1b3b1))
* **talon:** preserve prompt caching across Planner goals edits ([#8272](https://github.com/langchain-ai/deepagents/issues/8272)) ([24a6cbc](https://github.com/langchain-ai/deepagents/commit/24a6cbc11edbb7484d1704048a98333a2cec0e28))
* **talon:** preserve readable MCP attachments and filter fresh subagent content ([#8233](https://github.com/langchain-ai/deepagents/issues/8233)) ([276f4d6](https://github.com/langchain-ai/deepagents/commit/276f4d68bf600385a3f770756e7011d2968f4f1d))
* **talon:** recover safe one-shot cron failures ([#8326](https://github.com/langchain-ai/deepagents/issues/8326)) ([985f0e0](https://github.com/langchain-ai/deepagents/commit/985f0e0c9a267a5d7de584c08c2ec498aafedde4))
* **talon:** reject ambiguous Slack file URLs ([#8064](https://github.com/langchain-ai/deepagents/issues/8064)) ([54a7d0c](https://github.com/langchain-ai/deepagents/commit/54a7d0cf57c9101fa8184040977b1278d712580d))
* **talon:** rename the context audit command to `/context` ([#8308](https://github.com/langchain-ai/deepagents/issues/8308)) ([4fef5fd](https://github.com/langchain-ai/deepagents/commit/4fef5fdfa51005b030a3971148354db0805c57c9))
* **talon:** report full local storage in subagent results ([#8238](https://github.com/langchain-ai/deepagents/issues/8238)) ([896a21c](https://github.com/langchain-ai/deepagents/commit/896a21cb199e654f49aafef6bb57d382e4e25482))
* **talon:** report runtime MCP login failures ([#8310](https://github.com/langchain-ai/deepagents/issues/8310)) ([9aae77e](https://github.com/langchain-ai/deepagents/commit/9aae77efb0231c4ef78b052f75ef8a356cec3fa1))
* **talon:** report wrapped MCP login timeouts ([#8309](https://github.com/langchain-ai/deepagents/issues/8309)) ([7fee46e](https://github.com/langchain-ai/deepagents/commit/7fee46e4c485265642ab7445f25157d60673f6e4))
* **talon:** require evidence for Planner handoffs ([#8321](https://github.com/langchain-ai/deepagents/issues/8321)) ([bb539f7](https://github.com/langchain-ai/deepagents/commit/bb539f781d1c8480b4e936643d691b894ad99926))
* **talon:** require the orjson-free coding agent ([#8364](https://github.com/langchain-ai/deepagents/issues/8364)) ([02aaf2b](https://github.com/langchain-ai/deepagents/commit/02aaf2b1fc27fdf54395b275d1b234db6570aed0))
* **talon:** retry Planner wakes until the turn completes ([#8276](https://github.com/langchain-ai/deepagents/issues/8276)) ([1a1ee5d](https://github.com/langchain-ai/deepagents/commit/1a1ee5d2c381e0652066ef5625408093c6b7b889))
* **talon:** stop treating markdown image references as attachments ([#8018](https://github.com/langchain-ai/deepagents/issues/8018)) ([5254e27](https://github.com/langchain-ai/deepagents/commit/5254e271a82c146d43f156c9ab9e85ab029adb25))
* **talon:** suppress unchanged subagent inspections ([#8239](https://github.com/langchain-ai/deepagents/issues/8239)) ([385911d](https://github.com/langchain-ai/deepagents/commit/385911d67c188027281f2f2b4f3f84b2439dd411))
* **talon:** swap retiring Baseten DeepSeek models for V4.1 Flash 1017 in `/effort` ([#8010](https://github.com/langchain-ai/deepagents/issues/8010)) ([42caf16](https://github.com/langchain-ai/deepagents/commit/42caf164f805e2aea5264987f62fffd7f11738ba))
* **talon:** tell the agent MCP logins run one at a time ([#8088](https://github.com/langchain-ai/deepagents/issues/8088)) ([5865157](https://github.com/langchain-ai/deepagents/commit/5865157e631b64db17543491ab6ba8a853233d68))
* **talon:** validate local task tool selections before dispatch ([#8273](https://github.com/langchain-ai/deepagents/issues/8273)) ([cd7e361](https://github.com/langchain-ai/deepagents/commit/cd7e36194bd899cd044394f6e9a5e4dba9e190a7))
* **talon:** verify planner status before reporting it ([#8271](https://github.com/langchain-ai/deepagents/issues/8271)) ([5812da1](https://github.com/langchain-ai/deepagents/commit/5812da1be1c0dd8c5211022d3ccc48d7daa207f6))
* **talon:** withhold scheduled results after their sender is revoked ([#8053](https://github.com/langchain-ai/deepagents/issues/8053)) ([2ae8232](https://github.com/langchain-ai/deepagents/commit/2ae8232767aac617af3742111fedf45736617473))
* **talon:** write inbound attachments atomically ([#8290](https://github.com/langchain-ai/deepagents/issues/8290)) ([6a7ef37](https://github.com/langchain-ai/deepagents/commit/6a7ef37f5afcf54d3e22129096934fa0d5d5edcc))


### Performance Improvements

* **talon:** cache checkpoint appends ([#8255](https://github.com/langchain-ai/deepagents/issues/8255)) ([6875ac8](https://github.com/langchain-ai/deepagents/commit/6875ac8e182240041f23025717fbdee587c3ed1d))

### Dependencies

- `deepagents`: `>=0.7.41` → `>=0.7.49`
- `deepagents-code`: `>=0.2.14,<1.0.0` → `>=0.2.21,<1.0.0`
- `langchain`: `>=1.5.2,<2.0.0` → `>=1.6.0,<2.0.0`
- `langchain-core`: `>=1.8.4,<2.0.0` → `>=1.9.4,<2.0.0`
- `langchain-openai`: `>=1.8.5,<2.0.0` → `>=1.8.8,<2.0.0` (`history-openai` extra)
- `langgraph`: `>=1.2.24,<2.0.0` → `>=1.3.2,<2.0.0`
- `langgraph-checkpoint-postgres`: `>=3.1.3,<3.2.0` → `>=3.3.0,<3.4.0` (`postgres` extra)
- `langgraph-checkpoint-sqlite`: `>=3.1.3,<4.0.0` → `>=3.2.0,<4.0.0`
- `langgraph-sdk`: `>=0.4.14,<1.0.0` → `>=0.4.16,<1.0.0`
- `langsmith`: `>=0.16.1` → `>=0.16.12`

## [0.1.2](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.1.1...deepagents-talon==0.1.2) (2026-11-24)

### Features

- Discover MCP tools on demand. ([#7977](https://github.com/langchain-ai/deepagents/pull/7977))
- Send messages to local Claude Code sessions through inbox sockets, Codex sessions, and dcode sessions through event sockets. ([#7685](https://github.com/langchain-ai/deepagents/pull/7685), [#7686](https://github.com/langchain-ai/deepagents/pull/7686), [#7956](https://github.com/langchain-ai/deepagents/pull/7956))
- Support confidential OAuth clients for MCP servers. ([#7958](https://github.com/langchain-ai/deepagents/pull/7958))

### Bug Fixes

- Honor approval settings when messaging local sessions and scoped authorization when retrieving local CLI data. ([#7975](https://github.com/langchain-ai/deepagents/pull/7975), [#7887](https://github.com/langchain-ai/deepagents/pull/7887))
- Preserve user messages across turn retries. ([#7883](https://github.com/langchain-ai/deepagents/pull/7883))
- Keep confirmed write batches on the main agent. ([#7882](https://github.com/langchain-ai/deepagents/pull/7882))
- Evict oversized tool results from fresh subagents. ([#7969](https://github.com/langchain-ai/deepagents/pull/7969))
- Refresh memory on every conversation turn. ([#7885](https://github.com/langchain-ai/deepagents/pull/7885))
- Apply MCP tool search after tool filtering and account for deferred MCP tools in `/context-doctor`. ([#7980](https://github.com/langchain-ai/deepagents/pull/7980), [#7986](https://github.com/langchain-ai/deepagents/pull/7986))
- Explain unavailable-model failures with recovery guidance. ([#7690](https://github.com/langchain-ai/deepagents/pull/7690))
- Preserve safe provider status information in subagent failures. ([#7884](https://github.com/langchain-ai/deepagents/pull/7884))
- Extend Anthropic prompt caching to one hour. ([#7881](https://github.com/langchain-ai/deepagents/pull/7881))
- Group retry attempts under a single turn trace. ([#7880](https://github.com/langchain-ai/deepagents/pull/7880))

### Performance Improvements

- Shorten scheduled-job tool descriptions. ([#7979](https://github.com/langchain-ai/deepagents/pull/7979))

### Dependencies

- `deepagents`: `>=0.7.40` → `>=0.7.41`
- `deepagents-code`: `>=0.2.11,<1.0.0` → `>=0.2.14,<1.0.0`
- `langchain-core`: `>=1.8.3,<2.0.0` → `>=1.8.4,<2.0.0`
- `langchain-openai`: `>=1.8.3,<2.0.0` → `>=1.8.5,<2.0.0` (`history-openai` extra)
- `langgraph`: `>=1.2.22,<2.0.0` → `>=1.2.24,<2.0.0`
- `langgraph-prebuilt`: `>=1.1.2,<2.0.0` → `>=1.1.3,<2.0.0`
- `langsmith`: `>=0.15.0` → `>=0.16.1`
- `voyageai`: `>=0.5.0` → `>=0.6.0` (`history-voyage` extra)
- Plus 9 routine third-party floor raises.

## [0.1.1](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.1.0...deepagents-talon==0.1.1) (2026-11-19)

### Features

- Ask structured clarifying questions in chat. ([#7607](https://github.com/langchain-ai/deepagents/pull/7607))
- Inspect and guide background subagents. ([#7609](https://github.com/langchain-ai/deepagents/pull/7609))
- Enable or disable configured MCP servers, and use skill-scoped MCP tools. ([#7608](https://github.com/langchain-ai/deepagents/pull/7608), [#7280](https://github.com/langchain-ai/deepagents/pull/7280))
- Add command hooks for the main agent and local subagents. ([#7380](https://github.com/langchain-ai/deepagents/pull/7380), [#7381](https://github.com/langchain-ai/deepagents/pull/7381))
- Filter conversation history by time window and role. ([#7712](https://github.com/langchain-ai/deepagents/pull/7712))
- Support DeepSeek reasoning levels. ([#7439](https://github.com/langchain-ai/deepagents/pull/7439))
- Add a `media-cpu` extra with CPU-only PyTorch on Linux. ([#7596](https://github.com/langchain-ai/deepagents/pull/7596))

### Bug Fixes

- Block precompiled delegation when approvals are enabled, and reject tool approvals without a sender. ([#7604](https://github.com/langchain-ai/deepagents/pull/7604), [#7605](https://github.com/langchain-ai/deepagents/pull/7605))
- Reject symlinked hook configuration. ([#7603](https://github.com/langchain-ai/deepagents/pull/7603))
- Erase hook transcripts when deleting conversation history. ([#7382](https://github.com/langchain-ai/deepagents/pull/7382))
- Prevent shell workarounds for unavailable integrations. ([#7622](https://github.com/langchain-ai/deepagents/pull/7622))
- Avoid duplicate subagent result delivery, and correctly extract text from subagent and tool-attached task results. ([#7619](https://github.com/langchain-ai/deepagents/pull/7619), [#7645](https://github.com/langchain-ai/deepagents/pull/7645), [#7652](https://github.com/langchain-ai/deepagents/pull/7652))
- Preserve SDK refusal reporting for tool-attached tasks. ([#7760](https://github.com/langchain-ai/deepagents/pull/7760))
- Avoid stale WhatsApp Web cache on startup. ([#7631](https://github.com/langchain-ai/deepagents/pull/7631))
- Preserve gateway provider reasoning controls. ([#7047](https://github.com/langchain-ai/deepagents/pull/7047))
- Preserve optional MCP arguments when using the Responses API. ([#7530](https://github.com/langchain-ai/deepagents/pull/7530))
- Provide actionable MCP login errors and summarize stored values in MCP approval prompts. ([#7646](https://github.com/langchain-ai/deepagents/pull/7646), [#7812](https://github.com/langchain-ai/deepagents/pull/7812))
- Correctly parse comma-separated skills and memory paths. ([#7625](https://github.com/langchain-ai/deepagents/pull/7625))
- Delegate lengthy investigations earlier and summarize fresh subagent context. ([#7621](https://github.com/langchain-ai/deepagents/pull/7621), [#7676](https://github.com/langchain-ai/deepagents/pull/7676))
- Download only Transformers files for local speech models. ([#7597](https://github.com/langchain-ai/deepagents/pull/7597))
- Suppress unchanged `list_subagents` polls. ([#7677](https://github.com/langchain-ai/deepagents/pull/7677))
- Identify user interruptions in traces. ([#7623](https://github.com/langchain-ai/deepagents/pull/7623))

## [0.1.0](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.9...deepagents-talon==0.1.0) (2026-10-22)

### ⚠ BREAKING CHANGES

- `deepagents-talon` now requires Python 3.14 (`>=3.14,<3.15`). ([#7052](https://github.com/langchain-ai/deepagents/pull/7052))

### Features

- Added `/effort` controls for reasoning. ([#7043](https://github.com/langchain-ai/deepagents/pull/7043))
- Added the NVIDIA OpenShell sandbox provider and an `openshell` extra for Talon. ([#6999](https://github.com/langchain-ai/deepagents/pull/6999), [#7000](https://github.com/langchain-ai/deepagents/pull/7000))
- Added independent breakout tasks for Slack and Discord. ([#6932](https://github.com/langchain-ai/deepagents/pull/6932))
- Discord guild mentions now receive replies in threads, as they do in Slack. ([#7012](https://github.com/langchain-ai/deepagents/pull/7012))
- Added configurable verbosity for interim progress updates. ([#7037](https://github.com/langchain-ai/deepagents/pull/7037))
- Made background subagent capacity and checkpoint backends configurable. ([#7048](https://github.com/langchain-ai/deepagents/pull/7048), [#6727](https://github.com/langchain-ai/deepagents/pull/6727))
- Skills can now be pinned to scheduled jobs and reload when their files change. ([#6906](https://github.com/langchain-ai/deepagents/pull/6906), [#6904](https://github.com/langchain-ai/deepagents/pull/6904))
- Inbound media is now stored as backend blobs. ([#6905](https://github.com/langchain-ai/deepagents/pull/6905))

### Bug Fixes

- Slack thread context now preserves other participants, includes authorized bot replies, and labels bot history as participant messages. ([#6862](https://github.com/langchain-ai/deepagents/pull/6862), [#6742](https://github.com/langchain-ai/deepagents/pull/6742), [#6743](https://github.com/langchain-ai/deepagents/pull/6743))
- Scheduled jobs are now shared across channel threads, while each run starts on a fresh thread. ([#6707](https://github.com/langchain-ai/deepagents/pull/6707), [#6936](https://github.com/langchain-ai/deepagents/pull/6936))
- Operator pairing approvals now work in shared chats. ([#6710](https://github.com/langchain-ai/deepagents/pull/6710))
- History search now resumes past the scan budget. ([#6740](https://github.com/langchain-ai/deepagents/pull/6740))
- Channel documents are now exposed without inlining their contents. ([#7049](https://github.com/langchain-ai/deepagents/pull/7049))
- Progress-tool guidance now reflects the configured verbosity. ([#7041](https://github.com/langchain-ai/deepagents/pull/7041))
- MCP OAuth requests now include a user agent. ([#6981](https://github.com/langchain-ai/deepagents/pull/6981))
- Raised minimum dependency versions. ([#6952](https://github.com/langchain-ai/deepagents/pull/6952))

## [0.0.9](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.8...deepagents-talon==0.0.9) (2026-10-01)

### Features

- Add a Slack channel adapter, with support for outbound user mentions. ([#6575](https://github.com/langchain-ai/deepagents/pull/6575), [#6602](https://github.com/langchain-ai/deepagents/pull/6602))
- Add sender pairing for DM access and Slack, including DM delivery of pairing codes for Slack mentions. Paired senders are admitted in every chat. ([#6579](https://github.com/langchain-ai/deepagents/pull/6579), [#6582](https://github.com/langchain-ai/deepagents/pull/6582), [#6584](https://github.com/langchain-ai/deepagents/pull/6584), [#6592](https://github.com/langchain-ai/deepagents/pull/6592))
- Add `/model` for per-chat model switching. ([#6577](https://github.com/langchain-ai/deepagents/pull/6577))
- Add cron expressions and `until` expiry for scheduled jobs, run their subagents inline, and deliver results from thread-based jobs to the channel by default. ([#6526](https://github.com/langchain-ai/deepagents/pull/6526), [#6425](https://github.com/langchain-ai/deepagents/pull/6425), [#6632](https://github.com/langchain-ai/deepagents/pull/6632))
- Add opt-in sandboxed execution via `DEEPAGENTS_TALON_SANDBOX`. ([#6574](https://github.com/langchain-ai/deepagents/pull/6574))
- Register chat commands as Discord slash commands and share public thread history by guild channel. ([#6303](https://github.com/langchain-ai/deepagents/pull/6303), [#6606](https://github.com/langchain-ai/deepagents/pull/6606))
- Add approved, one-off `ask_for_help` consultations. ([#6605](https://github.com/langchain-ai/deepagents/pull/6605))
- Batch approvals for concurrent tool calls. ([#6435](https://github.com/langchain-ai/deepagents/pull/6435))
- Add a `/context-doctor` command. ([#6557](https://github.com/langchain-ai/deepagents/pull/6557))
- Add a general-purpose safety preflight skill. ([#6587](https://github.com/langchain-ai/deepagents/pull/6587))
- Support explicitly configured public MCP OAuth clients. ([#6670](https://github.com/langchain-ai/deepagents/pull/6670))

### Bug Fixes

- Retry provider overload and connection errors, including overload errors without a status code. ([#6580](https://github.com/langchain-ai/deepagents/pull/6580), [#6304](https://github.com/langchain-ai/deepagents/pull/6304))
- Transcribe inbound audio attachments, preserve MIME types for downloaded WhatsApp voice messages, and avoid retranscribing voice on background follow-ups. ([#6680](https://github.com/langchain-ai/deepagents/pull/6680), [#6590](https://github.com/langchain-ai/deepagents/pull/6590), [#6682](https://github.com/langchain-ai/deepagents/pull/6682))
- List selectable gateway models and persist model selection across conversations. ([#6595](https://github.com/langchain-ai/deepagents/pull/6595), [#6603](https://github.com/langchain-ai/deepagents/pull/6603))
- Preserve Slack conversation context across threads, include preceding replies when mentioned in a thread, and keep legacy thread archives writable. ([#6665](https://github.com/langchain-ai/deepagents/pull/6665), [#6634](https://github.com/langchain-ai/deepagents/pull/6634), [#6679](https://github.com/langchain-ai/deepagents/pull/6679))
- Allow scheduled jobs to read their origin chat's history and serialize changes to the cron store. ([#6583](https://github.com/langchain-ai/deepagents/pull/6583), [#6688](https://github.com/langchain-ai/deepagents/pull/6688))
- Accept any Slack slash command name and labeled Slack OAuth callbacks, while excluding OAuth callbacks from thread context. ([#6589](https://github.com/langchain-ai/deepagents/pull/6589), [#6593](https://github.com/langchain-ai/deepagents/pull/6593), [#6687](https://github.com/langchain-ai/deepagents/pull/6687))
- Deliver narration before running tools and preserve turn cancellation during typing cleanup. ([#6681](https://github.com/langchain-ai/deepagents/pull/6681), [#6594](https://github.com/langchain-ai/deepagents/pull/6594))
- Index only visible conversation text and persist history-vector deduplication. ([#6358](https://github.com/langchain-ai/deepagents/pull/6358), [#6357](https://github.com/langchain-ai/deepagents/pull/6357))
- Improve subagent research handoffs. ([#6674](https://github.com/langchain-ai/deepagents/pull/6674))
- Store offloaded artifacts in the assistant home. ([#6530](https://github.com/langchain-ai/deepagents/pull/6530))
- Validate archive pagination arguments. ([#6442](https://github.com/langchain-ai/deepagents/pull/6442))
- Declare packages that Talon imports directly as dependencies. ([#6436](https://github.com/langchain-ai/deepagents/pull/6436))

### Performance Improvements

- Reduce transactions when replaying conversation archives. ([#6320](https://github.com/langchain-ai/deepagents/pull/6320))

## [0.0.8](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.7...deepagents-talon==0.0.8) (2026-09-11)

### Features

- Added `send_message` support for progress updates. ([#6264](https://github.com/langchain-ai/deepagents/pull/6264))
- Added targeted conversation deletion. ([#6235](https://github.com/langchain-ai/deepagents/pull/6235))
- Added support for managing tool approvals through `tools.json`. ([#6248](https://github.com/langchain-ai/deepagents/pull/6248))

### Bug Fixes

- Improved MCP reliability and safety by hardening OAuth device-flow and credential handling, preserving refresh tokens, making configuration updates bounded and non-destructive, reporting protocol errors to the model, and preventing URL swaps past the auto-approve guard. ([#6170](https://github.com/langchain-ai/deepagents/pull/6170), [#6172](https://github.com/langchain-ai/deepagents/pull/6172), [#6171](https://github.com/langchain-ai/deepagents/pull/6171), [#6239](https://github.com/langchain-ai/deepagents/pull/6239), [#6173](https://github.com/langchain-ai/deepagents/pull/6173))
- Improved background subagent and conversation reliability, including recoverable start/stop behavior, scheduled-job delivery, clearer orchestration enforcement, preventing one conversation from stalling or outliving the rest, and suppressing results from discarded turns. ([#6166](https://github.com/langchain-ai/deepagents/pull/6166), [#6228](https://github.com/langchain-ai/deepagents/pull/6228), [#6167](https://github.com/langchain-ai/deepagents/pull/6167), [#6168](https://github.com/langchain-ai/deepagents/pull/6168), [#6231](https://github.com/langchain-ai/deepagents/pull/6231))
- Improved indexing and vector maintenance by bounding archive scans, query embeddings, deletion markers, vector rebuilds, and indexing workers, while surfacing indexing failures and resolving import-cycle and PostgreSQL dependency issues. ([#6162](https://github.com/langchain-ai/deepagents/pull/6162), [#6165](https://github.com/langchain-ai/deepagents/pull/6165), [#6163](https://github.com/langchain-ai/deepagents/pull/6163))
- Fixed local voice transcription and embedding retries, and ensured local model downloads persist. ([#6255](https://github.com/langchain-ai/deepagents/pull/6255), [#6137](https://github.com/langchain-ai/deepagents/pull/6137))
- Improved startup, teardown, and provider cleanup by safely unwinding channels that fail mid-start, sharing the optional-driver loader, and closing provider clients. ([#6169](https://github.com/langchain-ai/deepagents/pull/6169), [#6164](https://github.com/langchain-ai/deepagents/pull/6164))

## [0.0.7](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.6...deepagents-talon==0.0.7) (2026-09-07)

### Highlights

- Added Discord channel support, including improved gateway failure reporting after startup. ([#5992](https://github.com/langchain-ai/deepagents/issues/5992), [#6113](https://github.com/langchain-ai/deepagents/issues/6113))
- Added chat-scoped conversation history with configurable storage and optional hybrid search. ([#6105](https://github.com/langchain-ai/deepagents/issues/6105), [#6115](https://github.com/langchain-ai/deepagents/issues/6115), [#6108](https://github.com/langchain-ai/deepagents/issues/6108))
- Added MCP configuration tools, channel-based MCP server authorization, hot reload for MCP configuration, and OAuth/device authentication support for Slack and GitHub MCP integrations. ([#6097](https://github.com/langchain-ai/deepagents/issues/6097), [#6073](https://github.com/langchain-ai/deepagents/issues/6073), [#6084](https://github.com/langchain-ai/deepagents/issues/6084), [#6078](https://github.com/langchain-ai/deepagents/issues/6078), [#6079](https://github.com/langchain-ai/deepagents/issues/6079))
- Added more flexible subagent execution, including background expendable subagents, dcode-style subagents in fork mode, fresh subagents, per-task tool selection, and on-demand subagent configuration reloads. ([#6098](https://github.com/langchain-ai/deepagents/issues/6098), [#6085](https://github.com/langchain-ai/deepagents/issues/6085), [#6129](https://github.com/langchain-ai/deepagents/issues/6129), [#6099](https://github.com/langchain-ai/deepagents/issues/6099))
- Added defensive research defaults and a configuration-hardening self-review skill, with missing research subagent defaults backfilled. ([#6131](https://github.com/langchain-ai/deepagents/issues/6131), [#6136](https://github.com/langchain-ai/deepagents/issues/6136), [#6135](https://github.com/langchain-ai/deepagents/issues/6135))

### New features

- Added a `/help` command. ([#6106](https://github.com/langchain-ai/deepagents/issues/6106))
- Added a `current_time` tool and timezone-aware wall-clock cron schedules. ([#6065](https://github.com/langchain-ai/deepagents/issues/6065), [#6062](https://github.com/langchain-ai/deepagents/issues/6062))
- Added persistent LangGraph checkpoints. ([#6088](https://github.com/langchain-ai/deepagents/issues/6088))
- Added channel debug logging and opt-in agent activity logging. ([#5983](https://github.com/langchain-ai/deepagents/issues/5983), [#5984](https://github.com/langchain-ai/deepagents/issues/5984))
- New messages can now interrupt active turns. ([#6023](https://github.com/langchain-ai/deepagents/issues/6023))
- Long agent turns now keep the typing indicator alive. ([#5993](https://github.com/langchain-ai/deepagents/issues/5993))

### Fixes and improvements

- Improved channel reconnect resilience. ([#6040](https://github.com/langchain-ai/deepagents/issues/6040))
- Improved cron reliability by keeping the ticker alive after failed ticks, and stored cron jobs in a structured, versioned format. ([#6087](https://github.com/langchain-ai/deepagents/issues/6087), [#6086](https://github.com/langchain-ai/deepagents/issues/6086))
- Improved conversation history embeddings and search by correcting token budgets and prompt defaults, making remote embedding settings explicit, keeping search non-blocking, and removing the default Qwen query prefix. ([#6132](https://github.com/langchain-ai/deepagents/issues/6132), [#6133](https://github.com/langchain-ai/deepagents/issues/6133), [#6134](https://github.com/langchain-ai/deepagents/issues/6134))
- Fixed OAuth and MCP integration issues, including TLS hostname normalization, omitted empty optional MCP arguments, persisted OAuth token expiry, secured OAuth discovery, and restarted token refresh. ([#6102](https://github.com/langchain-ai/deepagents/issues/6102), [#6077](https://github.com/langchain-ai/deepagents/issues/6077), [#6090](https://github.com/langchain-ai/deepagents/issues/6090), [#6100](https://github.com/langchain-ai/deepagents/issues/6100))
- Fixed WhatsApp behavior by restoring bridge compatibility, preserving quoted message context and approval loops, handling reactions, and restricting replies to self-chat. ([#5999](https://github.com/langchain-ai/deepagents/issues/5999), [#6025](https://github.com/langchain-ai/deepagents/issues/6025), [#6104](https://github.com/langchain-ai/deepagents/issues/6104), [#6010](https://github.com/langchain-ai/deepagents/issues/6010))
- Treated trailing `[SILENT]` as a suppression marker. ([#6110](https://github.com/langchain-ai/deepagents/issues/6110))

## [0.0.6](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.5...deepagents-talon==0.0.6) (2026-08-28)

### Bug Fixes

- Removed `extract-zip` from the WhatsApp bridge dependency tree. ([#5924](https://github.com/langchain-ai/deepagents/issues/5924))

## [0.0.5](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.4...deepagents-talon==0.0.5) (2026-08-26)

### Bug Fixes

- Migrated MCP discovery to `discover_mcp_config_sources`. ([#5803](https://github.com/langchain-ai/deepagents/issues/5803))

## [0.0.4](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.3...deepagents-talon==0.0.4) (2026-08-24)

### Features

- Require Python 3.12 or greater. ([#5603](https://github.com/langchain-ai/deepagents/issues/5603))

## [0.0.3](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.2...deepagents-talon==0.0.3) (2026-07-06)


### Features

* **sdk:** optional video frame extraction on `read_file` ([#4094](https://github.com/langchain-ai/deepagents/issues/4094)) ([b927147](https://github.com/langchain-ai/deepagents/commit/b927147d026749c6c790bb06c9853515dabf579c))
* **talon:** add Fleet zip import command ([#4493](https://github.com/langchain-ai/deepagents/issues/4493)) ([0289dd0](https://github.com/langchain-ai/deepagents/commit/0289dd0a190e5060e631e840da115dd59c64cf5c))


### Bug Fixes

* **talon:** materialize agents under home ([f2b26a8](https://github.com/langchain-ai/deepagents/commit/f2b26a8915fb70c26d32af6e8240442e5e6118e6))

## [0.0.2](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.0.1...deepagents-talon==0.0.2) (2026-06-30)


### Features

* **talon:** `DEEPAGENTS_TALON_RECURSION_LIMIT` env var ([#4354](https://github.com/langchain-ai/deepagents/issues/4354)) ([82d1eac](https://github.com/langchain-ai/deepagents/commit/82d1eac59a43f096096e86849733aa716adb18fc))
* **talon:** add reaction approval routing ([#4345](https://github.com/langchain-ai/deepagents/issues/4345)) ([3fe8c0c](https://github.com/langchain-ai/deepagents/commit/3fe8c0c35536626f583df08573469506b9529706))
* **talon:** add Telegram channel adapter, CLI wiring, and offset persistence ([#4097](https://github.com/langchain-ai/deepagents/issues/4097)) ([7c87cec](https://github.com/langchain-ai/deepagents/commit/7c87ceca069874db8555705efab3973301baa1cb))
* **talon:** add tool approval env override ([#4349](https://github.com/langchain-ai/deepagents/issues/4349)) ([d26481d](https://github.com/langchain-ai/deepagents/commit/d26481da615881bae4401dfa485ad925945e667a))
* **talon:** audit reaction approval attempts ([#4348](https://github.com/langchain-ai/deepagents/issues/4348)) ([d7895c4](https://github.com/langchain-ai/deepagents/commit/d7895c4f9b996ad6fe194936bbeaa8beea21e913))
* **talon:** ingest Telegram approval reactions ([#4346](https://github.com/langchain-ai/deepagents/issues/4346)) ([437af0b](https://github.com/langchain-ai/deepagents/commit/437af0bf79332b20ae0c1883c3cc4d91a98c2457))


### Bug Fixes

* **talon:** default workspace to current directory ([#4099](https://github.com/langchain-ai/deepagents/issues/4099)) ([5e337ae](https://github.com/langchain-ai/deepagents/commit/5e337ae50a76bc174b752be187e62698a389cbe6))

## Changelog

All notable changes to this project will be documented in this file.
