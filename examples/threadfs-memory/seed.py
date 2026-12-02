"""Load LongMemEval-S haystacks into a local Agent Server: one thread per session.

Each thread gets metadata `{question_id, session_id, session_date}` and its messages are written
with `update_state` (no model runs). Every message carries the session date as
`additional_kwargs.timestamp`, which threadfs shows in its `thread.md` headings.
Questions that already have threads are skipped, so re-running is cheap.
"""

import argparse
import asyncio
from pathlib import Path

from langgraph_sdk import get_client
from langgraph_sdk.client import LangGraphClient

from data import DATA_PATH, load_questions, sessions

GRAPH_ID = "store"
TYPES = {"user": "human", "assistant": "ai"}


async def seed_question(client: LangGraphClient, question: dict) -> int:
    """Create the question's session threads unless they exist; return how many were created."""
    qid = question["question_id"]
    if await client.threads.search(metadata={"question_id": qid}, limit=1):
        return 0
    for sid, date, turns in sessions(question):
        thread = await client.threads.create(metadata={"question_id": qid, "session_id": sid, "session_date": date}, graph_id=GRAPH_ID)
        messages = [{"type": TYPES[t["role"]], "content": t["content"], "additional_kwargs": {"timestamp": date}} for t in turns]
        await client.threads.update_state(thread["thread_id"], {"messages": messages}, as_node="noop")
    return len(question["haystack_sessions"])


async def main() -> None:
    """Seed the selected questions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:2024")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question-types", nargs="*")
    args = parser.parse_args()
    client = get_client(url=args.url)
    questions = load_questions(args.data, args.limit, args.question_types)
    limit = asyncio.Semaphore(8)

    async def seed(question: dict) -> int:
        async with limit:
            return await seed_question(client, question)

    created = await asyncio.gather(*(seed(q) for q in questions))
    print(f"{len(questions)} questions, {sum(created)} threads created")


if __name__ == "__main__":
    asyncio.run(main())
