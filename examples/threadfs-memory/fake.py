"""A scripted model for `--model fake`: proves the pipeline without API keys.

It makes one `execute` call that searches the arm's data for the gold answer verbatim, then answers
with what the call printed (the answer if it was found, nothing otherwise). Its "accuracy" therefore measures whether the answer text is reachable
through the arm (threadfs mount or SQLite file), not model quality.
"""

import shlex

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeModel(BaseChatModel):
    """Calls `command` once, then answers with the tool output."""

    command: str

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages: list[BaseMessage], *_args: object, **_kwargs: object) -> ChatResult:
        if isinstance(messages[-1], ToolMessage):
            message = AIMessage(str(messages[-1].content))
        elif self.command:
            call = {"name": "execute", "args": {"command": self.command}, "id": "call_1", "type": "tool_call"}
            message = AIMessage("", tool_calls=[call])
        else:
            message = AIMessage("I can't tell from the history.")
        return ChatResult(generations=[ChatGeneration(message=message)])

    def bind_tools(self, *_args: object, **_kwargs: object) -> "FakeModel":
        """Ignore the tools; the script already knows its call."""
        return self


def fake_model(arm: str, question: dict) -> FakeModel:
    """The scripted model for one question and arm."""
    needle = str(question["answer"])
    if arm == "grep":
        return FakeModel(command=f"grep -rhoF -m1 {shlex.quote(needle)} threads | head -n1")
    if arm == "sql":
        quoted = needle.replace("'", "''")
        sql = f"SELECT '{quoted}' FROM messages WHERE instr(content, '{quoted}') LIMIT 1"
        return FakeModel(command=f"sqlite3 -readonly threads.sqlite {shlex.quote(sql)}")
    return FakeModel(command="")
