# Changelog

## [0.1.4](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.1.3...deepagents-talon==0.1.4) (2027-01-01)


### Features

* **talon:** add conversation-scoped goals ([#8881](https://github.com/langchain-ai/deepagents/issues/8881)) ([7607ed7](https://github.com/langchain-ai/deepagents/commit/7607ed71bfa5fea0f74121ac1095bbb4d7e43e35))
* **talon:** add per-conversation privacy mode with `/privacy` ([#8990](https://github.com/langchain-ai/deepagents/issues/8990)) ([6a0cf23](https://github.com/langchain-ai/deepagents/commit/6a0cf233a3b00f1855fbe277c9ae8942f771a246))
* **talon:** guide worker delegation by disclosure and action risk ([#8555](https://github.com/langchain-ai/deepagents/issues/8555)) ([6638a99](https://github.com/langchain-ai/deepagents/commit/6638a997c3f4c962f7f1feb9563d0e17df5d9e20))
* **talon:** highlight owner decisions in `/planner` ([#8583](https://github.com/langchain-ai/deepagents/issues/8583)) ([7bda8e1](https://github.com/langchain-ai/deepagents/commit/7bda8e1e57f2934ddddbcdc05ff8ebd1117c30cc))
* **talon:** improve `/goal` follow-ups and verification ([#8918](https://github.com/langchain-ai/deepagents/issues/8918)) ([9c15c59](https://github.com/langchain-ai/deepagents/commit/9c15c59e2bc71b161576ebadabfc95a43668da07))
* **talon:** let operators manage goals and testing criteria in chat ([#8986](https://github.com/langchain-ai/deepagents/issues/8986)) ([7f9de9f](https://github.com/langchain-ai/deepagents/commit/7f9de9f3b154538d58cff76330bd60fe10d54b70))
* **talon:** make outcome ownership explicit across Main, Planner and workers ([#8557](https://github.com/langchain-ai/deepagents/issues/8557)) ([88312bb](https://github.com/langchain-ai/deepagents/commit/88312bb631aa40884a8be4870c14bb0750942b92))
* **talon:** manage queued goal questions and share answers in chat ([#9024](https://github.com/langchain-ai/deepagents/issues/9024)) ([89bca1d](https://github.com/langchain-ai/deepagents/commit/89bca1d907e1051f1cd3ca4091fab07833e5c462))
* **talon:** recheck missing goal evidence before repeating work ([#8976](https://github.com/langchain-ai/deepagents/issues/8976)) ([8ad68af](https://github.com/langchain-ai/deepagents/commit/8ad68afc89cfcd33f61ea6e568080cd787dab3e9))
* **talon:** resume goals when background checks uncover new evidence ([#8999](https://github.com/langchain-ai/deepagents/issues/8999)) ([6b1e8d2](https://github.com/langchain-ai/deepagents/commit/6b1e8d28821e82946d36a2655c47f0710cf2eea0))
* **talon:** unify worker delegation and simplify tool selection ([#8541](https://github.com/langchain-ai/deepagents/issues/8541)) ([ce3d481](https://github.com/langchain-ai/deepagents/commit/ce3d4814e868823b92fbb59e75ea0b725367464a))


### Bug Fixes

* **talon:** accept `repeat_times=1` for one-shot schedules ([#8513](https://github.com/langchain-ai/deepagents/issues/8513)) ([057492c](https://github.com/langchain-ai/deepagents/commit/057492cc6d9d4c069f2c38ea0504a39209cbdcbb))
* **talon:** accept multi-digit replies to `ask_user` ([#8626](https://github.com/langchain-ai/deepagents/issues/8626)) ([d679caf](https://github.com/langchain-ai/deepagents/commit/d679caf7ba9864528281f88d2cbe75ed3cdb65dd))
* **talon:** anchor Planner goals to the turn opener ([#8455](https://github.com/langchain-ai/deepagents/issues/8455)) ([978a371](https://github.com/langchain-ai/deepagents/commit/978a3717b3d1dd72fa75135677da79d7b0e8a2a4))
* **talon:** avoid duplicate summary requests during compaction ([#8866](https://github.com/langchain-ai/deepagents/issues/8866)) ([e15a816](https://github.com/langchain-ai/deepagents/commit/e15a81605bb053668e22cb2640e3d590b900b10c))
* **talon:** avoid redundant clarification questions ([#8446](https://github.com/langchain-ai/deepagents/issues/8446)) ([01e7011](https://github.com/langchain-ai/deepagents/commit/01e70112db5b928428a1c911a675847659f01eb8))
* **talon:** bound recovery after an empty reply ([#8429](https://github.com/langchain-ai/deepagents/issues/8429)) ([b07213c](https://github.com/langchain-ai/deepagents/commit/b07213c12789e57092e9cfe02e9dc3155664d5eb))
* **talon:** bound Worker output and report failed completions ([#8871](https://github.com/langchain-ai/deepagents/issues/8871)) ([c934d94](https://github.com/langchain-ai/deepagents/commit/c934d94cf374f356670686094dcf87494549240f))
* **talon:** cap inherited worker output and report remote failures ([#8873](https://github.com/langchain-ai/deepagents/issues/8873)) ([a37699e](https://github.com/langchain-ai/deepagents/commit/a37699ea962c71e0491e186f6a738d242ed44739))
* **talon:** carry scoped inputs into Worker follow-ups ([#8937](https://github.com/langchain-ai/deepagents/issues/8937)) ([bce64ec](https://github.com/langchain-ai/deepagents/commit/bce64ec515c4e0bf5136706ede2e508aa665be1d))
* **talon:** cover waiting goals in Planner timer refreshes ([#8496](https://github.com/langchain-ai/deepagents/issues/8496)) ([7fae51c](https://github.com/langchain-ai/deepagents/commit/7fae51c21ef57b1adecfbe734c2da93c4ab2d562))
* **talon:** distinguish MCP login outcomes ([#8525](https://github.com/langchain-ai/deepagents/issues/8525)) ([83d6e87](https://github.com/langchain-ai/deepagents/commit/83d6e87396ea36865eaf304948d41541c4006387))
* **talon:** enable Planner receipts on Home delivery turns ([#8447](https://github.com/langchain-ai/deepagents/issues/8447)) ([5eedf6e](https://github.com/langchain-ai/deepagents/commit/5eedf6e88c854108e5b89bcb063c07b956b1c217))
* **talon:** end an MCP authorization flow when its invocation finishes ([#8449](https://github.com/langchain-ai/deepagents/issues/8449)) ([b1bb797](https://github.com/langchain-ai/deepagents/commit/b1bb7976e27802a770a20a2f2f3be92891b0fd51))
* **talon:** explain how scheduled jobs honor silence requests ([#8935](https://github.com/langchain-ai/deepagents/issues/8935)) ([5791ed1](https://github.com/langchain-ai/deepagents/commit/5791ed1a42ea191679d38cec3d3c2c53a4932c4a))
* **talon:** find locally installed tools in backend shells ([#8427](https://github.com/langchain-ai/deepagents/issues/8427)) ([8a7894a](https://github.com/langchain-ai/deepagents/commit/8a7894a9b373e4c2797397dd79fec4dbd4200460))
* **talon:** give agents and local workers current date context ([#8870](https://github.com/langchain-ai/deepagents/issues/8870)) ([cbb14b9](https://github.com/langchain-ai/deepagents/commit/cbb14b995f0f44f7bd69080b47b60bdc658100b7))
* **talon:** give idle compaction a stable trace name ([#8510](https://github.com/langchain-ai/deepagents/issues/8510)) ([b94d9cf](https://github.com/langchain-ai/deepagents/commit/b94d9cf7f952d8c2eceef9dd6325f22a08ae4efa))
* **talon:** handle MCP schemas without `properties` in tool search ([#8884](https://github.com/langchain-ai/deepagents/issues/8884)) ([94faa37](https://github.com/langchain-ai/deepagents/commit/94faa3734353826af3a1f74b1a0de13ecd8e1304))
* **talon:** handle MCP scope step-up within one login ([#8533](https://github.com/langchain-ai/deepagents/issues/8533)) ([323326a](https://github.com/langchain-ai/deepagents/commit/323326a1c626b247cd94cafe2ac65eebb45debf8))
* **talon:** honor scoped authorization for direct retrieval ([#8509](https://github.com/langchain-ai/deepagents/issues/8509)) ([74d84f5](https://github.com/langchain-ai/deepagents/commit/74d84f571057d0822398723d54b96c0eb63f2dde))
* **talon:** improve worker handoffs, deduplicate wakes and route scheduled receipts ([#8782](https://github.com/langchain-ai/deepagents/issues/8782)) ([ccefd4b](https://github.com/langchain-ai/deepagents/commit/ccefd4bf16aec4c1b0aa89309d72eb021ad6727e))
* **talon:** keep deferred MCP tool definitions cache-stable ([#8521](https://github.com/langchain-ai/deepagents/issues/8521)) ([aff2431](https://github.com/langchain-ai/deepagents/commit/aff24311fe2eaa076bccbc452f3cc6506fb85010))
* **talon:** keep Planner goals snapshots append-only ([#8520](https://github.com/langchain-ai/deepagents/issues/8520)) ([fb2daa7](https://github.com/langchain-ai/deepagents/commit/fb2daa7fa344423e0004c77a1bbb2ab1ee55a19f))
* **talon:** keep recognizable credentials out of memory writes and replies ([#8444](https://github.com/langchain-ai/deepagents/issues/8444)) ([d7f43d6](https://github.com/langchain-ai/deepagents/commit/d7f43d63690854c5f0541ea1aaa2afa8ab5a50fd))
* **talon:** keep watching Codex turns that appear interrupted while running ([#8552](https://github.com/langchain-ai/deepagents/issues/8552)) ([ceeb0d0](https://github.com/langchain-ai/deepagents/commit/ceeb0d0ecdcef371abfff8476cc3e2ddbfb96437))
* **talon:** let Planner relays and receipt-only deliveries end silently ([#8512](https://github.com/langchain-ai/deepagents/issues/8512)) ([968920a](https://github.com/langchain-ai/deepagents/commit/968920ac048c4c1dee907861e53d6be3058f7236))
* **talon:** load remote Workers with dcode’s `load_async_subagents` ([#8865](https://github.com/langchain-ai/deepagents/issues/8865)) ([467abeb](https://github.com/langchain-ai/deepagents/commit/467abebc925c0029f2d56f47072cb2e7c0d1d636))
* **talon:** load shared core memory in Planner ([#8452](https://github.com/langchain-ai/deepagents/issues/8452)) ([bbc3194](https://github.com/langchain-ai/deepagents/commit/bbc3194f91ce6a57067c93f8c1109dd8c2ffadf0))
* **talon:** match ordinary MCP keyword prefixes ([#8454](https://github.com/langchain-ai/deepagents/issues/8454)) ([267b08c](https://github.com/langchain-ai/deepagents/commit/267b08c56b7dc5558c0eed8eccc5be0f981f6dfb))
* **talon:** preserve goal verification evidence under pressure ([#8938](https://github.com/langchain-ai/deepagents/issues/8938)) ([6484b8b](https://github.com/langchain-ai/deepagents/commit/6484b8b1edf52012ab14dc68d431468cc17b43a3))
* **talon:** preserve prompt caching across turns by moving the clock into user messages ([#8877](https://github.com/langchain-ai/deepagents/issues/8877)) ([fef7771](https://github.com/langchain-ai/deepagents/commit/fef7771d4c022d2aacff577db014c94b75ddedc0))
* **talon:** prune stale deferred MCP selections on new operator turns ([#8448](https://github.com/langchain-ai/deepagents/issues/8448)) ([3047d17](https://github.com/langchain-ai/deepagents/commit/3047d173d9b02ffc79d0922afcd223bc84f698c0))
* **talon:** reconcile MCP login status across reloads ([#8532](https://github.com/langchain-ai/deepagents/issues/8532)) ([7ef38db](https://github.com/langchain-ai/deepagents/commit/7ef38db75d529bd70f27f2a6f9f78f7383fd56ba))
* **talon:** report MCP load failure reasons ([#8428](https://github.com/langchain-ai/deepagents/issues/8428)) ([5b7c16a](https://github.com/langchain-ai/deepagents/commit/5b7c16ae80b44eb47602e533f817ba7ff3be5d40))
* **talon:** require usable Worker handoff inputs ([#8872](https://github.com/langchain-ai/deepagents/issues/8872)) ([7187d14](https://github.com/langchain-ai/deepagents/commit/7187d14359520c95cf4a7a130ba38d03372fefa1))
* **talon:** resume filtered session listings after scan exhaustion ([#8869](https://github.com/langchain-ai/deepagents/issues/8869)) ([7da0de3](https://github.com/langchain-ai/deepagents/commit/7da0de3e3104152fd0214d88cb7bfbd655a76cdc))
* **talon:** route background checkpoint writes to the owning conversation ([#8543](https://github.com/langchain-ai/deepagents/issues/8543)) ([f3244a1](https://github.com/langchain-ai/deepagents/commit/f3244a1e0a791ce1a211e4709e36ee70d00c3ba9))
* **talon:** scope external coding handoffs to authorized work ([#8511](https://github.com/langchain-ai/deepagents/issues/8511)) ([70dda9f](https://github.com/langchain-ai/deepagents/commit/70dda9f89ad190aee30aa519b76f71813a9aefdf))
* **talon:** show unavailable MCP servers in discovery ([#8544](https://github.com/langchain-ai/deepagents/issues/8544)) ([7c331f6](https://github.com/langchain-ai/deepagents/commit/7c331f6485264ed5835495abdec9d66c75736d45))
* **talon:** show when conversation history pages are exhausted ([#8934](https://github.com/langchain-ai/deepagents/issues/8934)) ([42dd245](https://github.com/langchain-ai/deepagents/commit/42dd2455db14208773d8294eb1aa2ca04f931084))
* **talon:** swap retiring Baseten DeepSeek V4.1 Flash Fast for Flash 1017 Fast in `/effort` ([#8584](https://github.com/langchain-ai/deepagents/issues/8584)) ([a5655be](https://github.com/langchain-ai/deepagents/commit/a5655be790f77a4be2b8d29fcdba5c422d019e2e))
* **talon:** trace Planner batches independently ([#8545](https://github.com/langchain-ai/deepagents/issues/8545)) ([2e9bee3](https://github.com/langchain-ai/deepagents/commit/2e9bee35251efee3f2632be112898daa76c3aa45))
* **talon:** verify current integration capabilities before denying access ([#8933](https://github.com/langchain-ai/deepagents/issues/8933)) ([d3ddf4f](https://github.com/langchain-ai/deepagents/commit/d3ddf4f50da9f600e5f60886774876cd3a872784))

### Dependencies

- `deepagents`: `>=0.7.49` → `>=0.7.58`
- `deepagents-code`: `>=0.2.21,<1.0.0` → `>=0.2.30,<1.0.0`
- Added `jsonschema` `>=4.20.0`
- `langchain`: `>=1.6.0,<2.0.0` → `>=1.7.1,<2.0.0`
- `langchain-core`: `>=1.9.4,<2.0.0` → `>=1.9.8,<2.0.0`
- `langchain-openai`: `>=1.8.8,<2.0.0` → `>=1.8.11,<2.0.0` (`history-openai` extra)
- `langgraph`: `>=1.3.2,<2.0.0` → `>=1.3.6,<2.0.0`
- `langgraph-checkpoint`: `>=4.3.2,<5.0.0` → `>=4.4.2,<5.0.0`
- `langgraph-checkpoint-postgres`: `>=3.3.0,<3.4.0` → `>=3.3.1,<3.4.0` (`postgres` extra)
- `langgraph-prebuilt`: `>=1.1.3,<2.0.0` → `>=1.2.0,<2.0.0`
- `langgraph-sdk`: `>=0.4.16,<1.0.0` → `>=0.4.17,<1.0.0`
- `langsmith`: `>=0.16.12` → `>=0.18.4`
- Added `referencing` `>=0.28.4`

## [0.1.3](https://github.com/langchain-ai/deepagents/compare/deepagents-talon==0.1.2...deepagents-talon==0.1.3) (2026-12-12)

### ⚠ BREAKING CHANGES

- Remove the `import-fleet` command. Local subagents now load only from the assistant's own `agents/` directory, not from a shared parent `agents/` folder. ([#8052](https://github.com/langchain-ai/deepagents/pull/8052))
- Remove the `/reset-all-history` chat command. Erase a chat's history with `deepagents-talon history reset <channel> <chat> --confirm <channel>:<chat>` while Talon is stopped. ([#8306](https://github.com/langchain-ai/deepagents/pull/8306))
- Rename the context audit command from `/context-doctor` to `/status` (`/talon status` in Slack DMs). The old name is not an alias. ([#8308](https://github.com/langchain-ai/deepagents/pull/8308))

### Features

- Add a persistent Planner for long-running goals, with its own thread and workspace, DM-only `/planner on|off|reset|status` commands, self-scheduled one-shot and recurring wakes, checkpointed background workers, and tool approvals shared with the main agent across Slack, Discord, and Telegram. ([#8215](https://github.com/langchain-ai/deepagents/pull/8215), [#8216](https://github.com/langchain-ai/deepagents/pull/8216), [#8217](https://github.com/langchain-ai/deepagents/pull/8217))
- Defer MCP tool schemas by default and load them on demand by exact name or keyword search. Set `DEEPAGENTS_TALON_DEFER_MCP_TOOLS=0` to restore eager binding. ([#8242](https://github.com/langchain-ai/deepagents/pull/8242), [#8234](https://github.com/langchain-ai/deepagents/pull/8234), [#8240](https://github.com/langchain-ai/deepagents/pull/8240))
- Inspect MCP server status and a read-only tool catalog in one tool, batch MCP configuration changes under one approval, and continue the conversation after MCP edits and logins. ([#8293](https://github.com/langchain-ai/deepagents/pull/8293), [#8274](https://github.com/langchain-ai/deepagents/pull/8274), [#8297](https://github.com/langchain-ai/deepagents/pull/8297), [#8295](https://github.com/langchain-ai/deepagents/pull/8295))
- Add a `send_file` tool for sending attachments to the channel. ([#8019](https://github.com/langchain-ai/deepagents/pull/8019))
- Search, read, and list Planner history in the Home conversation with the same tools used for conversation history. ([#8294](https://github.com/langchain-ai/deepagents/pull/8294))
- Raise the per-invocation step limit from 500 to 5,000 and drop the separate tool-approval round caps. ([#8292](https://github.com/langchain-ai/deepagents/pull/8292))
- Compact idle conversations after 55 minutes. ([#8267](https://github.com/langchain-ai/deepagents/pull/8267))
- Read `AI_GATEWAY_API_KEY` for history embeddings on Vercel AI Gateway. ([#8369](https://github.com/langchain-ai/deepagents/pull/8369))

### Bug Fixes

- Keep deferred MCP tools reliable: preserve selections across turns, expire idle selections, bind small tool sets on the first request, exclude deferred tools from context budgeting, and count active schemas in the context audit. ([#8241](https://github.com/langchain-ai/deepagents/pull/8241), [#8269](https://github.com/langchain-ai/deepagents/pull/8269), [#8270](https://github.com/langchain-ai/deepagents/pull/8270), [#8296](https://github.com/langchain-ai/deepagents/pull/8296), [#8244](https://github.com/langchain-ai/deepagents/pull/8244))
- Bound remote MCP HTTP/SSE timeouts, report runtime MCP login failures and wrapped login timeouts, tell the agent MCP logins run one at a time, and keep the MCP status tool schema stable across reloads. ([#8120](https://github.com/langchain-ai/deepagents/pull/8120), [#8310](https://github.com/langchain-ai/deepagents/pull/8310), [#8309](https://github.com/langchain-ai/deepagents/pull/8309), [#8088](https://github.com/langchain-ai/deepagents/pull/8088), [#8022](https://github.com/langchain-ai/deepagents/pull/8022))
- Make Planner wakes dependable: retry wakes until the turn completes, recover safe one-shot cron failures, and show empty wake and job listings. ([#8276](https://github.com/langchain-ai/deepagents/pull/8276), [#8326](https://github.com/langchain-ai/deepagents/pull/8326), [#8304](https://github.com/langchain-ai/deepagents/pull/8304))
- Improve Planner behavior: place goals before the current turn, preserve prompt caching across goal edits, require evidence for handoffs, verify status before reporting it, narrow tool discovery to the worker's query, pass `ignore_case` through `grep`, and drop stale summarization middleware. ([#8305](https://github.com/langchain-ai/deepagents/pull/8305), [#8272](https://github.com/langchain-ai/deepagents/pull/8272), [#8321](https://github.com/langchain-ai/deepagents/pull/8321), [#8271](https://github.com/langchain-ai/deepagents/pull/8271), [#8319](https://github.com/langchain-ai/deepagents/pull/8319), [#8315](https://github.com/langchain-ai/deepagents/pull/8315), [#8252](https://github.com/langchain-ai/deepagents/pull/8252))
- Download Discord attachments like other channels, stop treating markdown image references as attachments, write inbound attachments atomically, reject ambiguous Slack file URLs, and preserve readable MCP attachments. ([#8017](https://github.com/langchain-ai/deepagents/pull/8017), [#8018](https://github.com/langchain-ai/deepagents/pull/8018), [#8290](https://github.com/langchain-ai/deepagents/pull/8290), [#8064](https://github.com/langchain-ai/deepagents/pull/8064), [#8233](https://github.com/langchain-ai/deepagents/pull/8233))
- Parse chat commands from their first line only, and attach `breakout` only on channels that support it. ([#8020](https://github.com/langchain-ai/deepagents/pull/8020), [#8247](https://github.com/langchain-ai/deepagents/pull/8247))
- Withhold scheduled results after their sender's access is revoked. ([#8053](https://github.com/langchain-ai/deepagents/pull/8053))
- Validate local task tool selections before dispatch, and prefer least-privilege tool scoping over main-versus-subagent restrictions. ([#8273](https://github.com/langchain-ai/deepagents/pull/8273), [#8325](https://github.com/langchain-ai/deepagents/pull/8325))
- Report full local storage in subagent results and suppress unchanged subagent inspections. ([#8238](https://github.com/langchain-ai/deepagents/pull/8238), [#8239](https://github.com/langchain-ai/deepagents/pull/8239))
- Let conversation summaries reuse the agent's cached prompt, leave compaction to the runtime, align the memory cache breakpoint with the one-hour prompt cache, and drop v3-only internal-call metadata from summary calls. ([#8275](https://github.com/langchain-ai/deepagents/pull/8275), [#8246](https://github.com/langchain-ai/deepagents/pull/8246), [#8087](https://github.com/langchain-ai/deepagents/pull/8087), [#8355](https://github.com/langchain-ai/deepagents/pull/8355))
- Close pending model spans when turns are cancelled, and omit middleware inputs from traces. ([#8237](https://github.com/langchain-ai/deepagents/pull/8237), [#8123](https://github.com/langchain-ai/deepagents/pull/8123))
- Bound local model resource use. ([#8254](https://github.com/langchain-ai/deepagents/pull/8254))
- Replace retiring Baseten DeepSeek models with DeepSeek V4.1 Flash 1017 in `/effort`. ([#8010](https://github.com/langchain-ai/deepagents/pull/8010))
- Exclude `orjson` by raising dependency minimums, including the coding agent, LangGraph, and LangSmith. ([#8346](https://github.com/langchain-ai/deepagents/pull/8346), [#8364](https://github.com/langchain-ai/deepagents/pull/8364), [#8341](https://github.com/langchain-ai/deepagents/pull/8341))

### Performance Improvements

- Cache checkpoint appends. ([#8255](https://github.com/langchain-ai/deepagents/pull/8255))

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
