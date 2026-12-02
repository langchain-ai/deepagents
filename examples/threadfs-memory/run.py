"""Run one arm of the experiment on LongMemEval-S and print a summary table.

    uv run python run.py --arm grep --model anthropic:claude-sonnet-5-5 --limit 20

Results go to results/<arm>-<model>.jsonl, one line per question; questions already there are
skipped, so an interrupted run resumes. `--summary` prints the table for an existing file.
"""

import argparse
import asyncio
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage

from arms import execute_only, run_agent, run_full
from data import DATA_PATH, load_questions
from fake import fake_model
from judge import judge

MODELS = {"sonnet": "anthropic:claude-sonnet-5-5", "opus": "anthropic:claude-opus-5-5"}
# USD per million input / output tokens, from Anthropic's pricing page.
PRICES = {"anthropic:claude-sonnet-5-5": (2.0, 10.0), "anthropic:claude-opus-5-5": (4.0, 20.0)}
RESULTS = Path(__file__).parent / "results"


async def answer(arm: str, model: str, question: dict) -> list[BaseMessage]:
    """Run the arm on one question and return the messages it produced."""
    llm = fake_model(arm, question) if model == "fake" else model
    if arm == "full":
        return await run_full(llm, question)
    with tempfile.TemporaryDirectory() as workdir:
        return await run_agent(llm, arm, question, Path(workdir))


async def evaluate(arm: str, model: str, judge_model: str, question: dict) -> dict:
    """Answer and grade one question; return its result row."""
    start = time.monotonic()
    messages = await answer(arm, model, question)
    seconds = time.monotonic() - start
    ai = [m for m in messages if isinstance(m, AIMessage)]
    response = ai[-1].text
    if model == "fake":
        correct = str(question["answer"]).lower() in response.lower()
    else:
        correct = await judge(judge_model, question, response)
    usage = [m.usage_metadata or {} for m in ai]
    tokens_in, tokens_out = sum(u.get("input_tokens", 0) for u in usage), sum(u.get("output_tokens", 0) for u in usage)
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "question": question["question"],
        "answer": str(question["answer"]),
        "response": response,
        "correct": correct,
        "tool_calls": sum(len(m.tool_calls) for m in ai),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost": (tokens_in * price_in + tokens_out * price_out) / 1e6,
        "seconds": round(seconds, 1),
    }


def summarize(rows: list[dict]) -> str:
    """A markdown table: accuracy per question type, then averages per question."""
    by_type = defaultdict(list)
    for row in rows:
        by_type[row["question_type"]].append(row)
    lines = ["| question type | n | accuracy |", "| --- | --- | --- |"]
    for qtype, group in sorted(by_type.items()):
        lines.append(f"| {qtype} | {len(group)} | {sum(r['correct'] for r in group) / len(group):.1%} |")
    n = len(rows) or 1
    lines.append(f"| **all** | {len(rows)} | **{sum(r['correct'] for r in rows) / n:.1%}** |")
    lines.append("")
    lines.append(
        f"per question: {sum(r['tool_calls'] for r in rows) / n:.1f} tool calls, "
        f"{sum(r['input_tokens'] for r in rows) / n:,.0f} in / {sum(r['output_tokens'] for r in rows) / n:,.0f} out tokens, "
        f"${sum(r['cost'] for r in rows) / n:.3f}, {sum(r['seconds'] for r in rows) / n:.1f}s"
    )
    return "\n".join(lines)


async def run(args: argparse.Namespace, path: Path) -> None:
    """Evaluate every question not yet in `path`, `args.concurrency` at a time, appending as they finish."""
    done = {json.loads(line)["question_id"] for line in path.read_text().splitlines()} if path.exists() else set()
    questions = [q for q in load_questions(args.data, args.limit, args.question_types) if q["question_id"] not in done]
    if args.arm != "full" and args.model != "fake":
        execute_only(args.model)
    limit = asyncio.Semaphore(args.concurrency)

    async def one(question: dict) -> None:
        async with limit:
            row = await evaluate(args.arm, args.model, args.judge, question)
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{row['question_id']}: {'ok' if row['correct'] else 'wrong'} ({row['tool_calls']} calls, {row['seconds']}s)")

    await asyncio.gather(*(one(q) for q in questions))


def main() -> None:
    """Parse arguments, run the arm, print the summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=["grep", "sql", "full"], required=True)
    parser.add_argument("--model", default="sonnet", help="sonnet, opus, fake, or any provider:model")
    parser.add_argument("--judge", default="openai:gpt-4o-2024-08-06", help="LongMemEval's judge model")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--limit", type=int, help="number of questions, spread evenly across types")
    parser.add_argument("--question-types", nargs="*")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--summary", action="store_true", help="only print the summary of existing results")
    args = parser.parse_args()
    args.model = MODELS.get(args.model, args.model)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{args.arm}-{args.model.replace(':', '_')}.jsonl"
    if not args.summary:
        asyncio.run(run(args, path))
    print(summarize([json.loads(line) for line in path.read_text().splitlines()]))


if __name__ == "__main__":
    main()
