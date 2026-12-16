# 06: Preserve and measure prompt cache reuse across Talon agents

**What to build:** Reduce repeated input processing during multi-turn work. Keep common prefixes reusable for equivalent requests across the Main Agent, Planner, and local Workers while preserving each agent’s tool scope.

**Blocked by:** 02: Make attached tools callable on the first Worker turn

**Status:** ready-for-agent

- [ ] Render identical tool selections in deterministic order with stable schemas, regardless of dispatch order. Keep the same tools through the run. Never expand access to improve cache reuse.
- [ ] Keep reusable instructions stable. Pass changing assignments, Goal identifiers, and artifact locations in messages. Preserve existing conversation prefixes where possible.
- [ ] Enable five-minute Anthropic prompt caching for local Workers. Retain the existing one-hour policy for Main and Planner. Use native automatic caching for OpenAI and Gemini without sending Anthropic options.
- [ ] Expose provider-reported input, cache-read, and cache-write token counts where available, attributable to Main, Planner, or Worker. Distinguish unavailable metrics from zero. Avoid recording prompt or tool payloads.
- [ ] Network-free tests compare outbound requests for reordered tool sets, changing assignments, and repeated turns. Verify provider settings and usage accounting with fixtures.
- [ ] Document how to compare within-run reuse and reuse across fresh Workers on the same model and tool set. Include a changed-tool-set comparison. Report measured hits separately from write costs where available. Live cache hits are not a CI requirement.
