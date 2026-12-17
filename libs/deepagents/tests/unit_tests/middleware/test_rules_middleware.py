"""Unit tests for `RulesMiddleware`; network-free, using fake models."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from langchain_core.decisions import (
    BaseDecisionModel,
    ClassifierResponse,
    NoulAnswer,
    Question,
    State,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field

from deepagents import Rule, RuleFiring, RulesMiddleware, create_deep_agent, load_rules
from deepagents.middleware.rules import RULES_MESSAGE_SOURCE
from tests.unit_tests.chat_model import GenericFakeChatModel

if TYPE_CHECKING:
    from pathlib import Path

    from langchain_core.runnables import RunnableConfig


class StubDecisionModel(BaseDecisionModel):
    """Deterministic decision model that answers from a configured table."""

    model: str = "stub"
    probabilities: dict[str, float] = Field(default_factory=dict)
    calls: list[dict[str, Any]] = Field(default_factory=list, exclude=True)

    @property
    def _provider(self) -> str:
        return "stub"

    def _classify(self, state: State, questions: dict[str, Question]) -> ClassifierResponse:
        self.calls.append({"state": state, "questions": dict(questions)})
        return ClassifierResponse(
            model=self.model,
            answers={name: NoulAnswer(type="noul", noul=self.probabilities.get(name, 0.0)) for name in questions},
        )


def _run(
    middleware: RulesMiddleware[Any, Any],
    messages: list[AIMessage],
    *,
    thread_id: str = "rules-test",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run an agent with one middleware and return its result and final state."""
    model = GenericFakeChatModel(messages=iter(messages))
    agent = create_deep_agent(model=model, middleware=[middleware], checkpointer=InMemorySaver())
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
    result = agent.invoke({"messages": [HumanMessage(content="do it")]}, config=config)
    return result, agent.get_state(config).values


def _firings(state: dict[str, Any]) -> list[RuleFiring]:
    """Return the recorded firings, treating an absent log as empty."""
    return state.get("_rules_firings") or []


class TestRegexRules:
    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            ("run print(1) now", 1),
            ("printouts are fine", 0),
            ("a clean answer", 0),
            ("print(2) and print(3)", 1),
        ],
    )
    def test_regex_rule_fires_once_on_matching_text(self, content: str, expected: int) -> None:
        middleware = RulesMiddleware(
            rules=[Rule(name="no-debug-prints", scope="text", condition=r"\bprint\(", action="remind")],
        )
        _, state = _run(middleware, [AIMessage(content=content)])
        assert len(_firings(state)) == expected

    def test_remind_appends_message_naming_rule(self) -> None:
        middleware = RulesMiddleware(
            rules=[Rule(name="no-debug-prints", scope="text", condition=r"\bprint\(", action="remind")],
        )
        result, state = _run(middleware, [AIMessage(content="print(1)")])

        reminders = [
            message
            for message in result["messages"]
            if isinstance(message, HumanMessage) and message.additional_kwargs.get("lc_source") == RULES_MESSAGE_SOURCE
        ]
        assert len(reminders) == 1
        assert reminders[0].name == RULES_MESSAGE_SOURCE
        assert "no-debug-prints" in str(reminders[0].content)
        assert result["messages"][-1] is reminders[0]
        assert _firings(state)[0]["action"] == "remind"


class TestJudgeRules:
    def test_two_questions_share_one_judge_call(self) -> None:
        stub = StubDecisionModel(probabilities={"no-secrets": 0.9, "no-pii": 0.2})
        middleware = RulesMiddleware(
            rules=[
                Rule(name="no-secrets", scope="text", question="Does this output leak a secret?", action="remind"),
                Rule(name="no-pii", scope="text", question="Does this output contain personal data?", action="remind"),
            ],
            decision_model=stub,
        )
        _, state = _run(middleware, [AIMessage(content="here is the answer")])

        assert len(stub.calls) == 1
        assert set(stub.calls[0]["questions"]) == {"no-secrets", "no-pii"}
        assert stub.calls[0]["state"] == {"scope": "text", "content": "here is the answer"}
        assert [(firing["rule_name"], firing["verdict"]) for firing in _firings(state)] == [("no-secrets", "judged_yes")]
        assert _firings(state)[0]["model_asked"] is True

    def test_regex_prefilter_skips_the_judge(self) -> None:
        stub = StubDecisionModel(probabilities={"no-secrets": 0.9})
        middleware = RulesMiddleware(
            rules=[
                Rule(
                    name="no-secrets",
                    scope="text",
                    condition="secret",
                    question="Does this output leak a secret?",
                    action="remind",
                )
            ],
            decision_model=stub,
        )
        _, state = _run(middleware, [AIMessage(content="a harmless sentence")])

        assert stub.calls == []
        assert _firings(state) == []


class TestBlockRules:
    def test_tool_block_stops_the_tool_and_returns_an_error(self) -> None:
        executed: list[str] = []

        @tool
        def delete_file(file_path: str) -> str:
            """Delete a file."""
            executed.append(file_path)
            return "deleted"

        call = {"name": "delete_file", "args": {"file_path": "/repo/keep.txt"}, "id": "call_delete", "type": "tool_call"}
        stub = StubDecisionModel(probabilities={"no-protected-delete": 0.95})
        middleware = RulesMiddleware(
            rules=[
                Rule(
                    name="no-protected-delete",
                    scope="delete_file(*.txt)",
                    question="Is a protected file being deleted?",
                    action="block",
                )
            ],
            decision_model=stub,
        )
        model = GenericFakeChatModel(messages=iter([AIMessage(content="", tool_calls=[call]), AIMessage(content="done")]))
        agent = create_deep_agent(model=model, tools=[delete_file], middleware=[middleware], checkpointer=InMemorySaver())
        config: RunnableConfig = {"configurable": {"thread_id": "rules-tool-block"}}
        result = agent.invoke({"messages": [HumanMessage(content="do it")]}, config=config)

        assert executed == []
        tool_messages = [message for message in result["messages"] if isinstance(message, ToolMessage)]
        assert len(tool_messages) == 1
        assert tool_messages[0].status == "error"
        assert "no-protected-delete" in str(tool_messages[0].content)
        assert len(stub.calls) == 1
        state = agent.get_state(config).values
        assert [(firing["rule_name"], firing["action"]) for firing in _firings(state)] == [("no-protected-delete", "block")]

    def test_text_block_replaces_the_reply_with_a_refusal(self) -> None:
        stub = StubDecisionModel(probabilities={"no-secrets": 0.9})
        middleware = RulesMiddleware(
            rules=[Rule(name="no-secrets", scope="text", question="Does this leak a secret?", action="block")],
            decision_model=stub,
        )
        result, state = _run(middleware, [AIMessage(content="the secret is hunter2")])

        last_ai = next(message for message in reversed(result["messages"]) if isinstance(message, AIMessage))
        assert "no-secrets" in str(last_ai.content)
        assert "secret is hunter2" not in str(last_ai.content)
        assert [firing["action"] for firing in _firings(state)] == ["block"]


class TestFiringLog:
    def test_log_and_callback_record_one_entry_per_firing(self) -> None:
        received: list[RuleFiring] = []
        stub = StubDecisionModel(probabilities={"judged-rule": 0.8})
        middleware = RulesMiddleware(
            rules=[
                Rule(name="regex-rule", scope="text", condition="secret", action="remind"),
                Rule(name="judged-rule", scope="text", question="Is this risky?", action="remind"),
            ],
            decision_model=stub,
            on_firing=received.append,
        )
        _, state = _run(middleware, [AIMessage(content="a secret appears")])

        firings = _firings(state)
        assert len(firings) == 2
        assert [firing["rule_name"] for firing in firings] == ["regex-rule", "judged-rule"]
        assert received == firings
        assert all(firing["timestamp"].endswith("Z") for firing in firings)


class TestLoader:
    def test_loads_a_json_array(self, tmp_path: Path) -> None:
        path = tmp_path / "rules.json"
        path.write_text(
            json.dumps(
                [
                    {"name": "no-debug-prints", "scope": "text", "condition": r"\bprint\(", "action": "remind"},
                    {"name": "no-secrets", "scope": "text", "question": "Does this leak a secret?", "action": "block"},
                ]
            ),
            encoding="utf-8",
        )

        rules = load_rules(path)

        assert rules == [
            Rule(name="no-debug-prints", scope="text", condition=r"\bprint\(", action="remind"),
            Rule(name="no-secrets", scope="text", question="Does this leak a secret?", action="block"),
        ]

    @pytest.mark.parametrize(
        ("payload", "error"),
        [
            ("[{", ValueError),
            ('{"rules": []}', TypeError),
            ('[{"name": "x", "scope": "text"}]', ValueError),
            ('[{"name": "x", "scope": "text", "condition": ""}]', ValueError),
            ('[{"name": "x", "scope": "text", "condition": "("}]', ValueError),
        ],
    )
    def test_rejects_malformed_files(self, tmp_path: Path, payload: str, error: type[Exception]) -> None:
        path = tmp_path / "rules.json"
        path.write_text(payload, encoding="utf-8")

        with pytest.raises(error):
            load_rules(path)
