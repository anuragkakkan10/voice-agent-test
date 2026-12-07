"""ElevenLabs streaming TTS provider - the 3rd-party TTS swap-in that
proves the TTSProvider interface isn't Google-shaped.

Talks directly to ElevenLabs' `stream-input` websocket. Requires
ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID. Reference implementation -
build on it as needed, it hasn't seen production traffic.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, AsyncIterator, Mapping, Optional
from urllib.parse import urlencode

import websockets

from .base import TTSProvider, TTSStream

logger = logging.getLogger(__name__)

_SENTINEL = object()


class ElevenLabsTTSStream(TTSStream):
    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str,
        model_id: str,
        sample_rate: int,
        text_normalization: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        overrides = overrides or {}
        # apply_text_normalization is a query param on the socket URL, not a
        # field in the initial message - per ElevenLabs' docs it's one of
        # "auto" (default) / "on" / "off", and "on" needs an Enterprise plan
        # for eleven_flash_v2_5 (our default model_id), so "auto" is the only
        # value safe to default to.
        params = {
            "model_id": model_id,
            "output_format": f"pcm_{sample_rate}",
            "apply_text_normalization": overrides.get("text_normalization", text_normalization),
        }
        self._url = f"wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?{urlencode(params)}"
        self._api_key = api_key
        self._voice_settings = {
            "stability": overrides.get("stability", 0.5),
            "similarity_boost": overrides.get("similarity_boost", 0.8),
            "speed": overrides.get("speed", 1.0),
        }
        self._text_q: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
        self._audio_q: "asyncio.Queue" = asyncio.Queue()
        self._aborted = False
        self._task = asyncio.get_event_loop().create_task(self._run())

    async def _run(self) -> None:
        try:
            async with websockets.connect(self._url) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "text": " ",
                            "voice_settings": self._voice_settings,
                            # Hyphenated per ElevenLabs' InitializeConnection
                            # schema - "xi_api_key" (underscore) is not a
                            # recognized field and silently fails to auth.
                            "xi-api-key": self._api_key,
                        }
                    )
                )

                async def sender() -> None:
                    while True:
                        text = await self._text_q.get()
                        if self._aborted:
                            return
                        if text is None:
                            await ws.send(json.dumps({"text": ""}))
                            return
                        await ws.send(json.dumps({"text": text + " "}))

                async def receiver() -> None:
                    async for raw in ws:
                        if self._aborted:
                            return
                        data = json.loads(raw)
                        if data.get("audio"):
                            await self._audio_q.put(base64.b64decode(data["audio"]))
                        if data.get("isFinal"):
                            return

                await asyncio.gather(sender(), receiver())
        except Exception:
            if not self._aborted:
                logger.exception("ElevenLabs TTS stream failed")
        finally:
            await self._audio_q.put(_SENTINEL)

    async def send_text(self, text: str) -> None:
        if text.strip():
            await self._text_q.put(text)

    async def close(self) -> None:
        await self._text_q.put(None)

    async def abort(self) -> None:
        self._aborted = True
        await self._text_q.put(None)

    async def audio_chunks(self) -> AsyncIterator[bytes]:
        while True:
            chunk = await self._audio_q.get()
            if chunk is _SENTINEL:
                return
            yield chunk


class ElevenLabsTTSProvider(TTSProvider):
    def __init__(self, *, api_key: str, voice_id: str, model_id: str, text_normalization: str = "auto") -> None:
        if not api_key or not voice_id:
            raise ValueError(
                "ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID are required when TTS_PROVIDER=elevenlabs"
            )
        if text_normalization not in ("auto", "on", "off"):
            raise ValueError(
                f"Invalid ELEVENLABS_TEXT_NORMALIZATION={text_normalization!r}: must be 'auto', 'on', or 'off'"
            )
        self._api_key = api_key
        self._voice_id = voice_id
        self._model_id = model_id
        self._text_normalization = text_normalization

    def start_stream(self, *, sample_rate: int, overrides: Mapping[str, Any] | None = None) -> TTSStream:
        return ElevenLabsTTSStream(
            api_key=self._api_key,
            voice_id=self._voice_id,
            model_id=self._model_id,
            sample_rate=sample_rate,
            text_normalization=self._text_normalization,
            overrides=overrides,
        )

    async def synthesize(self, text: str, *, sample_rate: int) -> bytes:
        stream = self.start_stream(sample_rate=sample_rate)
        await stream.send_text(text)
        await stream.close()
        chunks = [chunk async for chunk in stream.audio_chunks()]
        return b"".join(chunks)
