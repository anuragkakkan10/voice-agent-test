"""Google Cloud Text-to-Speech provider.

Uses the async gRPC client (`TextToSpeechAsyncClient`) for both the
bidirectional `StreamingSynthesize` RPC (text goes in incrementally, audio
comes out incrementally - this is what lets the bot start speaking
sentence 1 while the LLM is still generating sentence 3) and the one-shot
`synthesize_speech` call used to pre-render filler phrases at startup.

No per-call background thread: see google_stt.py's docstring for why a
thread-per-call design doesn't scale to thousands of concurrent calls per
process. The async client runs everything as plain asyncio tasks instead,
matching the ElevenLabs provider's task-based pattern.
"""
from __future__ import annotations

import asyncio
import io
import logging
import wave
from typing import Any, AsyncIterator, Mapping, Optional

from google.cloud import texttospeech_v1beta1 as tts

from ...config import settings
from .base import TTSProvider, TTSStream

logger = logging.getLogger(__name__)

_SENTINEL = object()


def _resolve_voice(overrides: Mapping[str, Any]) -> str:
    """`overrides["voice_name"]` (see params.py) is just the Chirp3-HD
    personality name (e.g. "Puck") - it always pairs with the server's
    configured language_code, since a Chirp3-HD voice is locale+name
    (e.g. "en-US-Chirp3-HD-Puck")."""
    voice_name = overrides.get("voice_name")
    if not voice_name:
        return settings.google_tts_voice
    return f"{settings.language_code}-Chirp3-HD-{voice_name}"


class GoogleTTSStream(TTSStream):
    def __init__(
        self,
        *,
        client: "tts.TextToSpeechAsyncClient",
        sample_rate: int,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._client = client
        self._streaming_config = tts.StreamingSynthesizeConfig(
            voice=tts.VoiceSelectionParams(
                name=_resolve_voice(overrides or {}),
                language_code=settings.language_code,
            ),
            streaming_audio_config=tts.StreamingAudioConfig(
                audio_encoding=tts.AudioEncoding.PCM,
                sample_rate_hertz=sample_rate,
            ),
        )
        self._text_q: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
        self._audio_q: "asyncio.Queue" = asyncio.Queue()
        self._closed = False
        self._aborted = False
        self._task = asyncio.get_event_loop().create_task(self._run())

    async def _requests(self):
        yield tts.StreamingSynthesizeRequest(streaming_config=self._streaming_config)
        while True:
            text = await self._text_q.get()
            if text is None or self._aborted:
                return
            yield tts.StreamingSynthesizeRequest(
                input=tts.StreamingSynthesisInput(text=text)
            )

    async def _run(self) -> None:
        try:
            responses = await self._client.streaming_synthesize(requests=self._requests())
            async for response in responses:
                if self._aborted:
                    break
                await self._audio_q.put(response.audio_content)
        except Exception:
            if not self._aborted:
                logger.exception("Google TTS streaming_synthesize failed")
        finally:
            await self._audio_q.put(_SENTINEL)

    async def send_text(self, text: str) -> None:
        if text.strip() and not self._closed:
            await self._text_q.put(text)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._text_q.put(None)

    async def abort(self) -> None:
        self._aborted = True
        await self.close()

    async def audio_chunks(self) -> AsyncIterator[bytes]:
        while True:
            chunk = await self._audio_q.get()
            if chunk is _SENTINEL:
                return
            yield chunk


class GoogleTTSProvider(TTSProvider):
    def __init__(self) -> None:
        self._client = tts.TextToSpeechAsyncClient()

    def start_stream(self, *, sample_rate: int, overrides: Mapping[str, Any] | None = None) -> TTSStream:
        return GoogleTTSStream(client=self._client, sample_rate=sample_rate, overrides=overrides)

    async def synthesize(self, text: str, *, sample_rate: int) -> bytes:
        # Always the configured default voice, deliberately: this only
        # renders the cached filler phrases (app/audio/filler.py), which are
        # cached per TTS *provider name*, not per voice - so a call using a
        # non-default `voice_name` override will briefly hear a filler in
        # the default voice before the response switches to its chosen one.
        response = await self._client.synthesize_speech(
            input=tts.SynthesisInput(text=text),
            voice=tts.VoiceSelectionParams(
                name=settings.google_tts_voice,
                language_code=settings.language_code,
            ),
            audio_config=tts.AudioConfig(
                audio_encoding=tts.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
            ),
        )
        # synthesize_speech (unlike the streaming RPC) wraps LINEAR16 output
        # in a WAV container - strip the header so callers get the same
        # headerless raw PCM16 shape as the streaming path.
        return _strip_wav_header(response.audio_content)


def _strip_wav_header(wav_bytes: bytes) -> bytes:
    with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
        return reader.readframes(reader.getnframes())
