# deploy-mcp-docs-agent

A documentation research agent deployed with `deepagents deploy`. It answers developer questions about LangChain, LangGraph, and Deep Agents by searching the live docs via MCP before relying on general knowledge.

## Prerequisites

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Claude model access |
| `LANGSMITH_API_KEY` | Required for deploy |

## Deploy

```bash
deepagents deploy
```

MCP servers are now workspace-level resources. Register the LangChain docs server once, then reference it in `tools.json`:

```bash
deepagents mcp-servers add --url https://docs.langchain.com/mcp --name docs-langchain
```

## What to try

Once deployed, open the agent in LangSmith and ask it questions like:

- `"How do I configure memory in Deep Agents?"`
- `"What's the difference between sync and async subagents?"`
- `"Show me how to add an MCP server to deepagents.toml"`
- `"What models are supported for deploy?"`

The agent always searches the docs first and cites the page it found the answer on.

## Query via SDK

```python
from langgraph_sdk import get_client

client = get_client(url="https://<your-deployment-url>")
thread = await client.threads.create()

async for chunk in client.runs.stream(
    thread["thread_id"], "agent",
    input={"messages": [{"role": "user", "content": "How do I add an MCP server to deepagents.toml?"}]},
    stream_mode="messages",
):
    print(chunk.data, end="", flush=True)
```

Find your deployment URL in LangSmith under **Deployments**. See the [LangGraph SDK docs](https://langchain-ai.github.io/langgraph/concepts/sdk/) for more.

## Search team decisions locally

To query an authenticated MCP server from the local SDK, use a Loom test namespace that contains a saved decision. Set these environment variables in your shell. [Loom MCP setup](https://github.com/ClickHouse/loom/blob/main/docs/features/integrations/mcp-clients.md)

| Variable | Value |
|----------|-------|
| `LOOM_BASE_URL` | Base URL of your Loom server, e.g. `https://loom.example.org` |
| `LOOM_API_KEY` | A [viewer token](https://github.com/ClickHouse/loom/blob/main/docs/guides/tokens-and-grants.md) scoped to that namespace |
| `ANTHROPIC_API_KEY` | API key for the example's default model |

From this directory, run the script with a question about your saved decision.

```bash
uv run recall_decision.py "Which release branch did we agree to support?"
```

The script passes only `loom_search` from the server's read-only toolset to the agent. The MCP session stays open while the agent calls the tool and uses the result to answer.

## Structure

```
deploy-mcp-docs-agent/
├── AGENTS.md           # Agent instructions and answer format
├── agent.json          # Deploy config (name, model)
└── recall_decision.py  # Local SDK example for an authenticated server
```

## Resources

- [deepagents deploy docs](https://docs.langchain.com/deepagents/deploy)
- [MCP server docs](https://docs.langchain.com/deepagents/mcp)
- [LangChain Academy](https://academy.langchain.com/) — Comprehensive, free courses on LangChain libraries and products, made by the LangChain team.
- [Code of Conduct](https://github.com/langchain-ai/langchain/?tab=coc-ov-file) — community guidelines and standards
