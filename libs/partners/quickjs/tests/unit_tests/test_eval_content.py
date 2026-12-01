"""An eval whose final value is an image reaches the model as an image block."""

from __future__ import annotations

import base64
import struct
import zlib
from typing import TYPE_CHECKING, Any

import pytest
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.subagents import CompiledSubAgent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt
from pydantic import Field

from langchain_quickjs import CodeInterpreterMiddleware, _format as format_module
from tests._common import FakeChatModel

if TYPE_CHECKING:
    from pathlib import Path

# A 1x1 transparent PNG.
_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA"
    "60e6kgAAAABJRU5ErkJggg=="
)
_PNG_B64 = base64.b64encode(_PNG).decode()


class _RecordingModel(FakeChatModel):
    requests: list[list[BaseMessage]] = Field(default_factory=list)

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.requests.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def _script(code: str) -> _RecordingModel:
    return _RecordingModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "eval",
                            "args": {"code": code},
                            "id": "call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="Done."),
            ]
        )
    )


def _eval_message(result: dict[str, Any]) -> ToolMessage:
    [message] = [
        m for m in result["messages"] if isinstance(m, ToolMessage) and m.name == "eval"
    ]
    return message


def _run(code: str, tmp_path: Path) -> ToolMessage:
    (tmp_path / "a.png").write_bytes(_PNG)
    middleware = CodeInterpreterMiddleware(ptc=["read_file"])
    agent = create_deep_agent(
        model=_script(code),
        middleware=[middleware],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
    )
    result = agent.invoke({"messages": [HumanMessage(content="go")]})
    return _eval_message(result)


def _image(message: ToolMessage) -> dict[str, Any]:
    assert isinstance(message.content, list)
    [image] = [
        b for b in message.content if isinstance(b, dict) and b["type"] == "image"
    ]
    return image


# The first bytes of a JPEG; the format is all `eval` checks.
_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + bytes(8)


def _png_of_size(size: int) -> bytes:
    """An uncompressed RGB PNG of about `size` bytes, like a real screenshot."""
    width = 512
    rows = b"".join(
        b"\x00" + bytes(range(256)) * 6 for _ in range(size // (width * 3) + 1)
    )
    header = struct.pack(">IIBBBBB", width, len(rows) // (width * 3 + 1), 8, 2, 0, 0, 0)

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data)
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 0))
        + chunk(b"IEND", b"")
    )


def _model_sees(
    code: str, tmp_path: Path, **model_fields: Any
) -> tuple[ToolMessage, list[dict[str, Any]]]:
    """Run `code` with `fs`; return the eval message the model's next request holds."""
    (tmp_path / "a.png").write_bytes(_PNG)
    (tmp_path / "screenshot.png").write_bytes(_png_of_size(300_000))
    (tmp_path / "photo.png").write_bytes(_JPEG)
    (tmp_path / "notes.png").write_text("not an image")
    model = _script(code)
    for name, value in model_fields.items():
        setattr(model, name, value)
    agent = create_deep_agent(
        model=model,
        middleware=[CodeInterpreterMiddleware(fs=True)],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
    )
    agent.invoke({"messages": [HumanMessage(content="go")]})
    [message] = [m for m in model.requests[1] if isinstance(m, ToolMessage)]
    return message, [
        b for b in message.content_blocks if b["type"] not in {"text", "non_standard"}
    ]


def test_image_read_through_fs_reaches_the_next_model_request(tmp_path: Path) -> None:
    message, [image] = _model_sees(
        '({type: "image", base64: await fs.readFile("/screenshot.png", "base64")})',
        tmp_path,
    )

    expected = base64.b64encode(_png_of_size(300_000)).decode()
    assert image == {"type": "image", "base64": expected, "mime_type": "image/png"}
    assert "<result>[image/png]</result>" in message.text


def test_image_mime_type_comes_from_the_bytes(tmp_path: Path) -> None:
    code = """({
      type: "image",
      base64: await fs.readFile("/photo.png", "base64"),
      mime_type: "image/png",
    })"""

    _, [image] = _model_sees(code, tmp_path)

    assert image["mime_type"] == "image/jpeg"


def test_data_that_is_not_an_image_stays_text(tmp_path: Path) -> None:
    message, blocks = _model_sees(
        '({type: "image", base64: await fs.readFile("/notes.png", "base64")})',
        tmp_path,
    )

    assert blocks == []
    assert "not a PNG, JPEG, GIF, or WebP image" in message.text


@pytest.mark.parametrize("data", ["é", "not base64!"])
def test_invalid_base64_stays_text(data: str, tmp_path: Path) -> None:
    message = _run(f'({{type: "image", base64: "{data}"}})', tmp_path)

    assert isinstance(message.content, str)
    assert "Image not shown" in message.content


def test_a_model_without_tool_message_images_gets_a_placeholder(
    tmp_path: Path,
) -> None:
    message, blocks = _model_sees(
        '({type: "image", base64: await fs.readFile("/a.png", "base64")})',
        tmp_path,
        profile={"image_tool_message": False},
    )

    assert blocks == []
    assert "<result>[image/png]</result>" in message.text
    assert _PNG_B64 not in message.text


def test_read_file_image_as_final_value_reaches_model(tmp_path: Path) -> None:
    message = _run(
        'console.log("loaded"); await tools.readFile({file_path: "/a.png"})',
        tmp_path,
    )

    assert isinstance(message.content, list)
    header = message.content[0]
    assert isinstance(header, dict)
    assert header["type"] == "text"
    assert "<stdout>\nloaded\n</stdout>" in header["text"]
    assert "<result>[image/png]</result>" in header["text"]
    image = _image(message)
    assert image["base64"] == _PNG_B64
    assert image["mime_type"] == "image/png"


def test_json_stringify_opts_out_to_text(tmp_path: Path) -> None:
    message = _run(
        'JSON.stringify(await tools.readFile({file_path: "/a.png"}))', tmp_path
    )

    assert isinstance(message.content, str)
    assert _PNG_B64 in message.content


def test_mixed_caption_and_block_keeps_order(tmp_path: Path) -> None:
    message = _run(
        'const [img] = await tools.readFile({file_path: "/a.png"}); ["a pixel", img]',
        tmp_path,
    )

    assert isinstance(message.content, list)
    header, caption, image = message.content
    assert isinstance(header, dict)
    assert "<result>[text] [image/png]</result>" in header["text"]
    assert caption == {"type": "text", "text": "a pixel"}
    assert isinstance(image, dict)
    assert image["type"] == "image"


@pytest.mark.parametrize(
    "code",
    [
        '({type: "image", mime_type: "image/png"})',
        '({type: "image", base64: 42})',
        '["a", "b"]',
        "[]",
        '[{type: "image", base64: "AAAA"}, 1]',
    ],
)
def test_non_content_value_stays_text(code: str, tmp_path: Path) -> None:
    message = _run(code, tmp_path)

    assert isinstance(message.content, str)
    assert "<result>" in message.content


def test_oversized_images_fall_back_to_text_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(format_module, "MAX_CONTENT_BLOCK_BYTES", 100)

    message = _run(
        '[{type: "image", base64: "A".repeat(500), mime_type: "image/png"}]',
        tmp_path,
    )

    assert isinstance(message.content, str)
    assert "Images not shown: 500 bytes" in message.content
    assert "AAAA" not in message.content


def _approval_subagent() -> CompiledSubAgent:
    def ask(state: MessagesState) -> dict[str, Any]:
        decision = interrupt("approve?")
        return {"messages": [AIMessage(content=decision)]}

    graph = StateGraph(MessagesState)
    graph.add_node("ask", ask)
    graph.add_edge(START, "ask")
    graph.add_edge("ask", END)
    return CompiledSubAgent(
        name="approver", description="Ask for approval.", runnable=graph.compile()
    )


async def test_image_survives_interrupt_and_resume(tmp_path: Path) -> None:
    """Resume re-executes the eval, which rebuilds the same image block."""
    (tmp_path / "a.png").write_bytes(_PNG)
    middleware = CodeInterpreterMiddleware(ptc=["read_file"])
    code = (
        'const img = await tools.readFile({file_path: "/a.png"});\n'
        'await task({description: "ok?", subagentType: "approver"});\n'
        "img"
    )
    agent = create_deep_agent(
        model=_script(code),
        middleware=[middleware],
        backend=FilesystemBackend(root_dir=tmp_path, virtual_mode=True),
        subagents=[_approval_subagent()],
        checkpointer=InMemorySaver(),
    )
    config = RunnableConfig(configurable={"thread_id": "image-resume"})
    await agent.ainvoke({"messages": [HumanMessage(content="go")]}, config)
    snapshot = await agent.aget_state(config)
    assert len(snapshot.interrupts) == 1
    result = await agent.ainvoke(
        Command(resume={snapshot.interrupts[0].id: "approved"}), config
    )

    message = _eval_message(result)
    assert _image(message)["base64"] == _PNG_B64
