"""Sarvam AI streaming TTS provider - Indian-language voices, wired up the
same way as the ElevenLabs provider: a direct websocket connection, no
vendor SDK, reference implementation only (hasn't seen production traffic).

Talks to Sarvam's `/text-to-speech/ws` endpoint. Requires SARVAM_API_KEY.
Pinned to the `bulbul:v3` model (see config.py) - `bulbul:v2` was retired
server-side (a live call now gets a 400 "Model 'bulbul:v2' has been
deprecated"), and v3 doesn't support pitch/loudness at all, which is why
those aren't exposed as ParamSpecs here (unlike Sarvam's v2 docs, which do
support them - the two model versions genuinely have different knobs, not
just different defaults).

Protocol summary (api.sarvam.ai/text-to-speech/ws):
    connect:  wss://api.sarvam.ai/text-to-speech/ws?model=...&send_completion_event=true
              header "Api-Subscription-Key: <key>"
    client -> server (JSON text frames):
        {"type": "config", "data": {"speaker", "language_code", "pace",
            "speech_sample_rate", "output_audio_codec",
            "enable_preprocessing": false}}
        {"type": "text", "data": {"text": "..."}}
        {"type": "flush"}   -- force-synthesize whatever text is buffered
    server -> client (JSON text frames):
        {"type": "audio", "data": {"audio": "<base64>", ...}}
        {"type": "event", "data": {"event_type": "final", ...}}  -- this
            flush's audio is fully drained (only sent when
            send_completion_event=true)
        {"type": "error", "data": {"message": "...", "code": ...}}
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


class SarvamTTSStream(TTSStream):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        speaker: str,
        language_code: str,
        sample_rate: int,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        overrides = overrides or {}
        params = {"model": model, "send_completion_event": "true"}
        self._url = f"wss://api.sarvam.ai/text-to-speech/ws?{urlencode(params)}"
        self._api_key = api_key
        self._config = {
            "speaker": overrides.get("speaker", speaker),
            "language_code": overrides.get("language_code", language_code),
            "pace": overrides.get("pace", 1.0),
            "speech_sample_rate": sample_rate,
            "output_audio_codec": "linear16",  # raw PCM16 - matches our TTSStream contract, no container to strip
            "enable_preprocessing": False,
        }
        self._text_q: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
        self._audio_q: "asyncio.Queue" = asyncio.Queue()
        self._closed = False
        self._aborted = False
        self._task = asyncio.get_event_loop().create_task(self._run())

    async def _run(self) -> None:
        try:
            async with websockets.connect(
                self._url,
                additional_headers={"Api-Subscription-Key": self._api_key},
            ) as ws:
                await ws.send(json.dumps({"type": "config", "data": self._config}))

                async def sender() -> None:
                    while True:
                        text = await self._text_q.get()
                        # Set by receiver() below on a server-sent error: the
                        # connection is already dead/dying at that point, so
                        # a send here would just raise ConnectionClosed - and
                        # since a live call keeps streaming LLM sentences in
                        # long after the error (close() hasn't been called
                        # yet), sender() would otherwise block on the queue
                        # indefinitely and then blow up on the next one.
                        if self._aborted:
                            return
                        if text is None:
                            await ws.send(json.dumps({"type": "flush"}))
                            return
                        await ws.send(json.dumps({"type": "text", "data": {"text": text}}))

                async def receiver() -> None:
                    async for raw in ws:
                        if self._aborted:
                            return
                        msg = json.loads(raw)
                        msg_type = msg.get("type")
                        if msg_type == "audio":
                            await self._audio_q.put(base64.b64decode(msg["data"]["audio"]))
                        elif msg_type == "event" and msg.get("data", {}).get("event_type") == "final":
                            return
                        elif msg_type == "error":
                            logger.error("Sarvam TTS error: %s", msg.get("data"))
                            self._aborted = True
                            await self._text_q.put(None)  # wake sender() up so it sees _aborted and stops
                            return

                await asyncio.gather(sender(), receiver())
        except Exception:
            if not self._aborted:
                logger.exception("Sarvam TTS stream failed")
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


class SarvamTTSProvider(TTSProvider):
    def __init__(self, *, api_key: str, model: str, speaker: str, language_code: str) -> None:
        if not api_key:
            raise ValueError("SARVAM_API_KEY is required when TTS_PROVIDER=sarvam")
        self._api_key = api_key
        self._model = model
        self._speaker = speaker
        self._language_code = language_code

    def start_stream(self, *, sample_rate: int, overrides: Mapping[str, Any] | None = None) -> TTSStream:
        return SarvamTTSStream(
            api_key=self._api_key,
            model=self._model,
            speaker=self._speaker,
            language_code=self._language_code,
            sample_rate=sample_rate,
            overrides=overrides,
        )

    async def synthesize(self, text: str, *, sample_rate: int) -> bytes:
        stream = self.start_stream(sample_rate=sample_rate)
        await stream.send_text(text)
        await stream.close()
        chunks = [chunk async for chunk in stream.audio_chunks()]
        return b"".join(chunks)
