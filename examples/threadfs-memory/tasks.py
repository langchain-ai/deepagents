"""Write LongMemEval-S questions as Harbor tasks, one directory per question.

    uv run python tasks.py --limit 20     # -> tasks/<question_id>/

The trial sandbox gets only the question (instruction.md) and, through its environment, the
question id and how to reach the Agent Server. The gold answer is in tests/, which Harbor uploads
for the verifier after the agent has finished, and in task.toml's [metadata], which stays on the
host and becomes the LangSmith example's metadata.
"""

import argparse
import json
import shutil
from pathlib import Path

from data import DATA_PATH, load_questions

HERE = Path(__file__).parent

TASK_TOML = """schema_version = "1.4"

[metadata]
question_id = {question_id}
question_type = {question_type}
answer = {answer}

[environment]
network_mode = "public"

[environment.env]
QUESTION_ID = {question_id}
THREADS_URL = "${{THREADS_URL}}"
THREADS_TOKEN = "${{THREADS_TOKEN}}"

[agent]
timeout_sec = 900.0

[verifier]
timeout_sec = 120.0

[verifier.env]
OPENAI_API_KEY = "${{OPENAI_API_KEY}}"
JUDGE_MODEL = "gpt-4o-2024-08-06"
"""


def write_task(question: dict, out: Path) -> None:
    """Write one question's Harbor task directory."""
    task = out / question["question_id"]
    (task / "environment").mkdir(parents=True, exist_ok=True)  # the trial runs on the `infra.py snapshot` image
    (task / "instruction.md").write_text(f"Current Date: {question['question_date']}\nQuestion: {question['question']}\n")
    fields = {key: json.dumps(str(question[key])) for key in ("question_id", "question_type", "answer")}
    (task / "task.toml").write_text(TASK_TOML.format(**fields))
    shutil.copytree(HERE / "judge", task / "tests", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    keys = ("question_id", "question_type", "question", "answer")
    (task / "tests" / "question.json").write_text(json.dumps({key: str(question[key]) for key in keys}))


def main() -> None:
    """Write the selected questions as tasks."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question-types", nargs="*")
    parser.add_argument("--out", type=Path, default=HERE / "tasks")
    args = parser.parse_args()
    questions = load_questions(args.data, args.limit, args.question_types)
    for question in questions:
        write_task(question, args.out)
    print(f"wrote {len(questions)} tasks to {args.out}")


if __name__ == "__main__":
    main()
