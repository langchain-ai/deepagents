"""Optional inbound voice transcription for Talon channels.

Talon is an experimental runtime and is subject to change or removal at any time.
"""

from __future__ import annotations

import asyncio
import gc
import importlib
import logging
import subprocess
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol, cast

from deepagents_talon._flags import basic_flag_enabled
from deepagents_talon._idle import IdleTimer, seconds_setting
from deepagents_talon.channels.base import ASR_ELIGIBLE_MEDIA_TYPES
from deepagents_talon.config import TalonConfig
from deepagents_talon.interfaces import ChannelMessage

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
_DEFAULT_LOCAL_VOICE_DEVICE = "cpu"
# Transformers reads only config/processor/tokenizer JSON and safetensors weights
# (including sharded indexes). Parakeet repos also ship `.nemo` and `.gguf` copies
# of the same weights, which would triple the download.
_LOCAL_VOICE_MODEL_FILES = ("*.json", "*.safetensors")
type _PipelineKey = tuple[str, str, Path]
_local_pipelines: dict[_PipelineKey, tuple[_LocalSpeechPipeline, IdleTimer]] = {}
_local_model_lock = threading.Lock()


class VoiceTranscriber(Protocol):
    """Turn channel voice payloads into text."""

    async def transcribe(self, message: ChannelMessage) -> str | None:
        """Return transcribed text for a voice message.

        Args:
            message: Inbound channel message.

        Returns:
            Transcribed text, or `None` when the message cannot be transcribed.
        """


class _LocalSpeechPipeline(Protocol):
    def __call__(self, audio_path: str, /) -> object:
        """Transcribe one audio path."""


@dataclass(frozen=True, slots=True)
class LocalParakeetVoiceTranscriber:
    """Voice transcriber backed by local NVIDIA Parakeet ASR through Transformers.

    Args:
        model: Hugging Face model identifier to load.
        device: Inference device for the local model.
        config: Talon home configuration; defaults to the process environment.
    """

    model: str = DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL
    device: str = _DEFAULT_LOCAL_VOICE_DEVICE
    config: TalonConfig = field(default_factory=TalonConfig.from_env, kw_only=True)

    async def transcribe(self, message: ChannelMessage) -> str | None:
        """Transcribe the local audio path in message metadata.

        Args:
            message: Inbound channel message with `voice_path` or `media_path`.

        Returns:
            Transcribed text, or `None` when local transcription is unavailable.
        """
        path = _voice_path(message)
        if path is None:
            return None
        if not path.is_file():
            logger.warning("Voice transcription skipped because media file is missing: %s", path)
            return None
        text = await _transcribe_local(
            path, model=self.model, device=self.device, config=self.config
        )
        return text or None


@dataclass(frozen=True, slots=True)
class OpenAIVoiceTranscriber:
    """Voice transcriber backed by the optional OpenAI SDK.

    Args:
        model: Audio transcription model identifier configured by the operator.
    """

    model: str

    async def transcribe(self, message: ChannelMessage) -> str | None:
        """Transcribe the local audio path in message metadata.

        Args:
            message: Inbound channel message with `voice_path` or `media_path`.

        Returns:
            Transcribed text, or `None` when the SDK or media file is unavailable.
        """
        path = _voice_path(message)
        if path is None:
            return None

        try:
            module = importlib.import_module("openai")
        except ImportError:
            logger.warning("Voice transcription requested, but the OpenAI SDK is not installed")
            return None

        if not path.is_file():
            logger.warning("Voice transcription skipped because media file is missing: %s", path)
            return None

        client = module.AsyncOpenAI()
        with path.open("rb") as audio:
            transcript = await client.audio.transcriptions.create(model=self.model, file=audio)
        text = getattr(transcript, "text", None)
        return text if isinstance(text, str) and text else None


def build_voice_transcriber(config: TalonConfig) -> VoiceTranscriber | None:
    """Build the configured voice transcriber, if enabled.

    Args:
        config: Talon runtime configuration.

    Returns:
        A transcriber when voice transcription is enabled and configured,
        otherwise `None`.
    """
    enabled = _first_config_value(
        config,
        "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_ENABLED",
        "SPEECH_ENABLED",
    )
    if not basic_flag_enabled(enabled):
        return None
    model = _first_config_value(config, "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_MODEL")
    if not model or _is_local_voice_model(model):
        device = _first_config_value(
            config,
            "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_DEVICE",
            "SPEECH_DEVICE",
            default=_DEFAULT_LOCAL_VOICE_DEVICE,
        )
        return LocalParakeetVoiceTranscriber(
            model=model or DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL,
            device=device,
            config=config,
        )
    return OpenAIVoiceTranscriber(model=model)


async def transcribe_voice_message(
    transcriber: VoiceTranscriber | None,
    message: ChannelMessage,
) -> ChannelMessage:
    """Append transcribed voice text or mark a failed voice note."""
    if transcriber is None or not _is_voice_message(message):
        return message

    try:
        text = await transcriber.transcribe(message)
    except Exception:
        logger.exception("Voice transcription failed")
        text = None

    if not text or not text.strip():
        if _voice_path(message) is not None and message.metadata.get("media_type") != "video":
            return replace(
                message, metadata={**message.metadata, "voice_transcription_failed": True}
            )
        return message
    content = text if not message.text.strip() else f"{message.text}\n\n{text}"
    return ChannelMessage(
        conversation_id=message.conversation_id,
        text=content,
        sender_id=message.sender_id,
        message_id=message.message_id,
        metadata={**message.metadata, "voice_transcribed": True},
    )


def _is_voice_message(message: ChannelMessage) -> bool:
    if "voice_path" in message.metadata:
        return True
    media_type = message.metadata.get("media_type")
    return isinstance(media_type, str) and media_type in ASR_ELIGIBLE_MEDIA_TYPES


def _voice_path(message: ChannelMessage) -> Path | None:
    value = message.metadata.get("voice_path") or message.metadata.get("media_path")
    if isinstance(value, str) and value:
        return Path(value).expanduser()
    if isinstance(value, Path):
        return value.expanduser()
    return None


def _first_config_value(config: TalonConfig, *keys: str, default: str = "") -> str:
    for key in keys:
        value = config.env.get(key)
        if value:
            return value
    return default


def _is_local_voice_model(model: str) -> bool:
    return model == DEFAULT_LOCAL_VOICE_TRANSCRIPTION_MODEL or model.startswith("nvidia/parakeet")


async def _transcribe_local(path: Path, *, model: str, device: str, config: TalonConfig) -> str:
    return await asyncio.to_thread(
        _transcribe_local_sync, path, model=model, device=device, config=config
    )


def _transcribe_local_sync(path: Path, *, model: str, device: str, config: TalonConfig) -> str:
    wav_path: Path | None = None
    try:
        wav_path = _convert_to_wav(path)
        return _run_local_pipeline(wav_path, model=model, device=device, config=config)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.warning("Voice transcription failed for %s: %s", path, exc)
        return ""
    finally:
        if wav_path is not None:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                logger.debug("Could not delete temporary voice transcription file: %s", wav_path)


def _run_local_pipeline(path: Path, *, model: str, device: str, config: TalonConfig) -> str:
    key = (model, device, config.huggingface_cache_dir)
    seconds = seconds_setting(
        config.env, "DEEPAGENTS_TALON_VOICE_TRANSCRIPTION_IDLE_TTL_SECONDS", 600
    )
    with _local_model_lock:
        if key not in _local_pipelines:
            pipeline = _load_local_pipeline(model, device, config)
            _local_pipelines[key] = (pipeline, IdleTimer(_local_model_lock, lambda: _evict(key)))
        pipeline, idle = _local_pipelines[key]
        try:
            return _pipeline_text(pipeline(str(path)))
        finally:
            idle.touch(seconds)


def _evict(key: _PipelineKey) -> None:
    del _local_pipelines[key]
    gc.collect()


def _load_local_pipeline(model: str, device: str, config: TalonConfig) -> _LocalSpeechPipeline:
    cache = config.huggingface_cache_dir
    try:
        module = importlib.import_module("transformers")
        hub = importlib.import_module("huggingface_hub")
    except ImportError as exc:
        msg = (
            "Local voice transcription dependencies are missing. Install the `media` "
            "extra and ensure ffmpeg is on PATH."
        )
        raise ImportError(msg) from exc

    logger.info("Loading local voice transcription model %s on device=%s", model, device)
    snapshot = hub.snapshot_download(
        repo_id=model,
        cache_dir=str(cache),
        token=False,
        allow_patterns=list(_LOCAL_VOICE_MODEL_FILES),
    )
    local_model = module.AutoModel.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    processor = module.AutoProcessor.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    loaded = module.pipeline(
        "automatic-speech-recognition",
        model=local_model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        device=device,
    )
    logger.info("Local voice transcription model %s ready on device=%s", model, device)
    return loaded


def _pipeline_text(result: object) -> str:
    if isinstance(result, Mapping):
        values = cast("Mapping[str, object]", result)
        text = values.get("text")
        return text.strip() if isinstance(text, str) else ""
    text = getattr(result, "text", None)
    return text.strip() if isinstance(text, str) else str(result).strip()


def _convert_to_wav(path: Path) -> Path:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    output = Path(tmp_path)
    try:
        proc = subprocess.run(  # noqa: S603  # ffmpeg receives local media paths only
            [  # noqa: S607  # use ffmpeg from PATH, matching the local example workflow
                "ffmpeg",
                "-y",
                "-i",
                str(path),
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "wav",
                str(output),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except FileNotFoundError as exc:
        msg = "ffmpeg not found on PATH; install ffmpeg to enable voice transcription."
        raise RuntimeError(msg) from exc
    except subprocess.TimeoutExpired as exc:
        msg = f"ffmpeg timed out while converting {path}"
        raise RuntimeError(msg) from exc

    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace")
        msg = f"ffmpeg conversion failed with exit code {proc.returncode}: {stderr}"
        raise RuntimeError(msg)
    return output
