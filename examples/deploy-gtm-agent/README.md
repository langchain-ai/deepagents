# deploy-gtm-agent

A go-to-market strategy agent deployed with `deepagents deploy`. Given a product or feature, it delegates to a market-researcher subagent and a content-writer subagent to produce a full GTM plan with supporting marketing materials.

This example demonstrates delegating to specialized subagents: the agent gathers market research, builds the strategy from the findings, and delegates the supporting marketing content to a second subagent.

## Prerequisites

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | Model access (gpt-5.4-nano) |
| `LANGSMITH_API_KEY` | Required for deploy |

Copy `.env.example` to `.env` and fill in your keys.

## Deploy

```bash
deepagents deploy
```

The subagents defined under `subagents/` are automatically discovered and wired in at deploy time.

## What to try

Once deployed, open the agent in LangSmith and send it prompts like:

- `"We're launching a new Python SDK for AI agents next month — build me a GTM plan"`
- `"Help us position our vector database product against Pinecone and Weaviate"`
- `"We're targeting mid-market engineering teams — what channels should we prioritize?"`

The agent will gather market research, synthesize a strategy, and delegate content briefs to the content-writer subagent.

## Query via SDK

```python
from langgraph_sdk import get_client

client = get_client(url="https://<your-deployment-url>")
thread = await client.threads.create()

async for chunk in client.runs.stream(
    thread["thread_id"], "agent",
    input={"messages": [{"role": "user", "content": "Build a GTM plan for our new Python SDK for AI agents"}]},
    stream_mode="messages",
):
    print(chunk.data, end="", flush=True)
```

Find your deployment URL in LangSmith under **Deployments**. See the [LangGraph SDK docs](https://langchain-ai.github.io/langgraph/concepts/sdk/) for more.

## Structure

```
deploy-gtm-agent/
├── AGENTS.md              # Supervisor agent instructions
├── agent.json             # Deploy config (name, model)
├── .env.example           # Required environment variables
├── skills/
│   └── competitor-analysis/   # Competitor analysis skill
└── subagents/
    ├── content-writer/        # Subagent for marketing content
    │   ├── AGENTS.md
    │   └── agent.json
    └── market-researcher/     # Subagent for market research
        ├── AGENTS.md
        ├── agent.json
        └── skills/
            └── analyze-market/
```

## Resources

- [deepagents deploy docs](https://docs.langchain.com/deepagents/deploy)
- [Subagents docs](https://docs.langchain.com/deepagents/subagents)
- [LangChain Academy](https://academy.langchain.com/) — Comprehensive, free courses on LangChain libraries and products, made by the LangChain team.
- [Code of Conduct](https://github.com/langchain-ai/langchain/?tab=coc-ov-file) — community guidelines and standards
