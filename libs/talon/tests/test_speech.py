from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import pytest

from deepagents_talon import speech
from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import ChannelMessage
from deepagents_talon.media import build_inbound_text
from deepagents_talon.speech import (
    DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL,
    LocalParakeetVoiceTranscriber,
    OpenAIVoiceTranscriber,
    build_voice_transcriber,
    transcribe_voice_message,
)

if TYPE_CHECKING:
    from pathlib import Path


def _config(env: dict[str, str], tmp_path: Path) -> TalonConfig:
    return TalonConfig.from_env({"AGENT_ASSISTANT_ID": "test", **env}, base_home=tmp_path)


def test_build_voice_transcriber_uses_default_local_model(tmp_path: Path) -> None:
    transcriber = build_voice_transcriber(
        _config({"DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_ENABLED": "true"}, tmp_path)
    )

    assert isinstance(transcriber, LocalParakeetVoiceTranscriber)
    assert transcriber.model == DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL
    assert transcriber.device == "cpu"


def test_build_voice_transcriber_supports_legacy_speech_env(tmp_path: Path) -> None:
    transcriber = build_voice_transcriber(
        _config({"SPEECH_ENABLED": "true", "SPEECH_DEVICE": "cuda"}, tmp_path)
    )

    assert isinstance(transcriber, LocalParakeetVoiceTranscriber)
    assert transcriber.model == DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL
    assert transcriber.device == "cuda"


def test_build_voice_transcriber_uses_explicit_local_model(tmp_path: Path) -> None:
    transcriber = build_voice_transcriber(
        _config(
            {
                "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_ENABLED": "true",
                "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_MODEL": "nvidia/parakeet-tdt-0.6b-v3",
                "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_DEVICE": "cuda",
            },
            tmp_path,
        )
    )

    assert isinstance(transcriber, LocalParakeetVoiceTranscriber)
    assert transcriber.model == "nvidia/parakeet-tdt-0.6b-v3"
    assert transcriber.device == "cuda"


def test_build_voice_transcriber_preserves_openai_model_override(tmp_path: Path) -> None:
    transcriber = build_voice_transcriber(
        _config(
            {
                "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_ENABLED": "true",
                "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_MODEL": "gpt-4o-transcribe",
            },
            tmp_path,
        )
    )

    assert isinstance(transcriber, OpenAIVoiceTranscriber)
    assert transcriber.model == "gpt-4o-transcribe"


async def test_transcribe_voice_message_transcribes_video() -> None:
    class Transcriber:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe(self, message: ChannelMessage) -> str | None:  # noqa: ARG002
            self.calls += 1
            return "transcribed"

    transcriber = Transcriber()
    message = ChannelMessage(
        conversation_id="chat",
        text="video",
        metadata={"media_type": "video", "media_path": "clip.mp4"},
    )

    updated = await transcribe_voice_message(transcriber, message)

    assert transcriber.calls == 1
    assert "transcribed" in updated.text


@pytest.mark.parametrize("media_type", ["voice", "audio"])
@pytest.mark.parametrize("text", ["", "caption"])
async def test_transcribe_voice_message_transcribes_audio_document(
    media_type: str, text: str
) -> None:
    class Transcriber:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe(self, message: ChannelMessage) -> str | None:  # noqa: ARG002
            self.calls += 1
            return "transcribed"

    transcriber = Transcriber()
    message = ChannelMessage(
        conversation_id="chat",
        text=text,
        metadata={
            "media_type": media_type,
            "media_path": "song.mp3",
            "media_mime_types": ["audio/mpeg"],
        },
    )

    updated = await transcribe_voice_message(transcriber, message)

    assert transcriber.calls == 1
    assert updated.text == (f"{text}\n\ntranscribed" if text else "transcribed")
    assert updated.metadata == {**message.metadata, "voice_transcribed": True}


@pytest.mark.parametrize("result", [RuntimeError("ASR unavailable"), "", "  "])
async def test_failed_voice_transcription_produces_inbound_notice(
    result: RuntimeError | str,
) -> None:
    transcriber = Mock()
    transcriber.transcribe = (
        AsyncMock(side_effect=result)
        if isinstance(result, RuntimeError)
        else AsyncMock(return_value=result)
    )
    message = ChannelMessage(
        conversation_id="chat",
        text="",
        metadata={"media_type": "voice", "voice_path": "note.ogg"},
    )

    updated = await transcribe_voice_message(transcriber, message)

    assert "Ask the user to resend or type it." in build_inbound_text(
        updated.text, dict(updated.metadata)
    )


async def test_transcribe_voice_message_ignores_plain_document() -> None:
    class Transcriber:
        def __init__(self) -> None:
            self.calls = 0

        async def transcribe(self, message: ChannelMessage) -> str | None:  # noqa: ARG002
            self.calls += 1
            return "transcribed"

    transcriber = Transcriber()
    message = ChannelMessage(
        conversation_id="chat",
        text="doc",
        metadata={"media_type": "document", "media_path": "report.pdf"},
    )

    updated = await transcribe_voice_message(transcriber, message)

    assert updated == message
    assert transcriber.calls == 0


def test_local_pipeline_uses_talon_home_cache(tmp_path: Path, monkeypatch) -> None:
    config = TalonConfig.from_env({"DEEPAGENTS_TALON_HOME": str(tmp_path)})
    download = Mock(return_value=str(tmp_path / "snapshot"))
    pipeline = Mock()
    modules = {
        "huggingface_hub": SimpleNamespace(snapshot_download=download),
        "transformers": SimpleNamespace(pipeline=pipeline, AutoModel=Mock(), AutoProcessor=Mock()),
    }
    monkeypatch.setattr(speech.importlib, "import_module", modules.__getitem__)
    monkeypatch.setattr(speech, "_local_pipelines", {})

    speech._load_local_pipeline(DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL, "cpu", config)

    download.assert_called_once_with(
        repo_id=DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL,
        cache_dir=str(tmp_path / "cache" / "models" / "huggingface"),
        token=False,
        allow_patterns=["*.json", "*.safetensors"],
    )
    for loader in (modules["transformers"].AutoModel, modules["transformers"].AutoProcessor):
        loader.from_pretrained.assert_called_once_with(
            download.return_value, local_files_only=True, trust_remote_code=False
        )
