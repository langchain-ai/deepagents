"""LongMemEval's answer check, run by Harbor's verifier in the trial sandbox after the agent finishes.

The prompts are copied verbatim from `src/evaluation/evaluate_qa.py` in
https://github.com/xiaowu0162/LongMemEval (MIT, (c) 2024 Di Wu): the judge answers yes/no at
temperature 0, and question ids ending in `_abs` are abstention questions. Standard library only.
The judge is the first of the harness's JUDGE_MODELS (LongMemEval's own is gpt-4o-2024-08-06);
reasoning models get their default temperature and token budget, which they require.
Writes /logs/verifier/reward.json: `reward` (1 if correct) and the agent's `tool_calls`.
"""

import json
import os
import re
import urllib.request
from pathlib import Path

# Keyed by question type; single-session-user, single-session-assistant and multi-session use "default".
TEMPLATES = {
    "default": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "temporal-reasoning": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "knowledge-update": "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "single-session-preference": "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only.",
    "abstention": "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only.",
}


def judge_prompt(question: dict, response: str) -> str:
    """The LongMemEval answer-check prompt for a question and a model response."""
    if question["question_id"].endswith("_abs"):
        key = "abstention"
    else:
        key = question["question_type"] if question["question_type"] in TEMPLATES else "default"
    return TEMPLATES[key].format(question["question"], question["answer"], response)


def ask_judge(prompt: str) -> str:
    """One chat completion from the judge model (OpenAI)."""
    model = (
        re.split(r"[\s,]+", os.environ.get("JUDGE_MODELS", "").strip())[0] or "gpt-4o-2024-08-06"
    )
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if not model.startswith(("o1", "o3", "o4")) and "gpt-5" not in model:
        body |= {"temperature": 0, "max_tokens": 10}
    base_url = (os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
    request = urllib.request.Request(  # noqa: S310  # https judge endpoint from the harness
        f"{base_url}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310
        return json.load(response)["choices"][0]["message"]["content"]


def answer_text(messages: list) -> str:
    """The final AI message's text: content blocks (reasoning, annotations) reduced to their text, as the essay's grader sees it."""
    ai = [m for m in messages if isinstance(m, dict) and m.get("type") == "ai"]
    content = ai[-1].get("content", "") if ai else ""
    if isinstance(content, list):
        return "".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


def main() -> None:
    """Grade the agent's answer and count its tool calls."""
    question = json.loads(Path("/tests/question.json").read_text())
    messages = json.loads(Path("/logs/agent/result.json").read_text()).get("messages", [])
    response = answer_text(messages)
    correct = (
        ask_judge(judge_prompt(question, response)).strip().lower().startswith("yes")
    )  # as the essay's grader
    tool_calls = sum(len(m.get("tool_calls") or []) for m in messages if isinstance(m, dict))
    Path("/logs/verifier/reward.json").write_text(
        json.dumps({"reward": int(correct), "tool_calls": tool_calls})
    )


if __name__ == "__main__":
    main()
