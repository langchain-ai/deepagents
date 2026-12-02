"""LongMemEval's answer check, with its prompts copied verbatim.

From `src/evaluation/evaluate_qa.py` in https://github.com/xiaowu0162/LongMemEval (MIT, (c) 2024 Di Wu):
the judge answers yes/no at temperature 0, and questions whose id ends in `_abs` are abstention questions.
"""

from langchain.chat_models import init_chat_model

# Keyed by question type; single-session-user, single-session-assistant and multi-session use "default".
TEMPLATES = {
    "default": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. "
        "Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. "
        "If the response only contains a subset of the information required by the answer, answer no. "
        "\n\n"
        "Question: {}\n\n"
        "Correct Answer: {}\n\n"
        "Model Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "temporal-reasoning": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. "
        "Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. "
        "If the response only contains a subset of the information required by the answer, answer no. "
        "In addition, do not penalize off-by-one errors for the number of days. "
        "If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. "
        "\n\n"
        "Question: {}\n\n"
        "Correct Answer: {}\n\n"
        "Model Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "knowledge-update": (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. "
        "Otherwise, answer no. "
        "If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\n"
        "Question: {}\n\n"
        "Correct Answer: {}\n\n"
        "Model Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "single-session-preference": (
        "I will give you a question, a rubric for desired personalized response, and a response from a model. "
        "Please answer yes if the response satisfies the desired response. "
        "Otherwise, answer no. "
        "The model does not need to reflect all the points in the rubric. "
        "The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\n"
        "Question: {}\n\n"
        "Rubric: {}\n\n"
        "Model Response: {}\n\n"
        "Is the model response correct? Answer yes or no only."
    ),
    "abstention": (
        "I will give you an unanswerable question, an explanation, and a response from a model. "
        "Please answer yes if the model correctly identifies the question as unanswerable. "
        "The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\n"
        "Question: {}\n\n"
        "Explanation: {}\n\n"
        "Model Response: {}\n\n"
        "Does the model correctly identify the question as unanswerable? Answer yes or no only."
    ),
}


def judge_prompt(question: dict, response: str) -> str:
    """The LongMemEval answer-check prompt for a question and a model response."""
    if question["question_id"].endswith("_abs"):
        key = "abstention"
    else:
        key = question["question_type"] if question["question_type"] in TEMPLATES else "default"
    return TEMPLATES[key].format(question["question"], question["answer"], response)


async def judge(model: str, question: dict, response: str) -> bool:
    """Whether the judge model says the response answers the question."""
    llm = init_chat_model(model, temperature=0, max_tokens=10)
    verdict = await llm.ainvoke(judge_prompt(question, response))
    return "yes" in verdict.text.lower()
