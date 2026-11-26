# /// script
# requires-python = ">=3.11"
# dependencies = ["deepagents>=0.7.41,<0.8", "langchain-mcp-adapters>=0.3.2,<0.4"]
# ///
"""Ask a question about a team decision saved in Loom."""

import argparse
import asyncio
import os

from deepagents import create_deep_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools


async def recall_decision(question: str, *, model: str) -> str:
    """Answer a question using decisions visible to the configured Loom token."""
    base_url = os.environ["LOOM_BASE_URL"].rstrip("/")
    client = MultiServerMCPClient(
        {
            "loom": {
                "transport": "streamable_http",
                "url": f"{base_url}/mcp?toolset=readonly",
                "headers": {"Authorization": f"Bearer {os.environ['LOOM_API_KEY']}"},
            }
        }
    )
    async with client.session("loom") as session:
        tools = await load_mcp_tools(session)
        search = next((tool for tool in tools if tool.name == "loom_search"), None)
        if search is None:
            msg = "Loom did not advertise loom_search. Check the endpoint and token."
            raise RuntimeError(msg)

        agent = create_deep_agent(
            model=model,
            tools=[search],
            system_prompt=(
                "Search the saved decisions with loom_search. Cite the matching record "
                "when available. If no record answers the question, say so."
            ),
        )
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": question}]}
        )
        return result["messages"][-1].text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="A question about a saved decision.")
    parser.add_argument(
        "--model",
        default="anthropic:claude-sonnet-5-5",
        help="Tool-calling model in provider:model format.",
    )
    args = parser.parse_args()
    print(asyncio.run(recall_decision(args.question, model=args.model)))
