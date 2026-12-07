"""Deepgram streaming STT provider - proof that the STTProvider interface
is genuinely swappable, not just a Google-shaped abstraction.

Talks directly to Deepgram's `/v1/listen` realtime websocket (no SDK
dependency, just `websockets`), so it's easy to read end-to-end. Requires
DEEPGRAM_API_KEY. Not as battle-tested as the Google path - treat as a
reference implementation to build on.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, AsyncIterator, Mapping, Optional
from urllib.parse import urlencode

import websockets

from .base import STTProvider, STTStream, TranscriptEvent

logger = logging.getLogger(__name__)

_SENTINEL = object()


class DeepgramSTTStream(STTStream):
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        sample_rate: int,
        language: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        overrides = overrides or {}
        params = {
            "model": overrides.get("model", model),
            "encoding": "linear16",
            "sample_rate": sample_rate,
            "channels": 1,
            "language": language,
            "interim_results": "true",
            "punctuate": "true",
            "smart_format": "true" if overrides.get("smart_format", False) else "false",
            "endpointing": str(int(overrides.get("endpointing_ms", 300))),
        }
        self._url = f"wss://api.deepgram.com/v1/listen?{urlencode(params)}"
        self._api_key = api_key
        self._audio_q: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()
        self._event_q: "asyncio.Queue" = asyncio.Queue()
        self._task = asyncio.get_event_loop().create_task(self._run())

    async def _run(self) -> None:
        try:
            async with websockets.connect(
                self._url,
                additional_headers={"Authorization": f"Token {self._api_key}"},
            ) as ws:
                async def sender() -> None:
                    while True:
                        chunk = await self._audio_q.get()
                        if chunk is None:
                            await ws.send(json.dumps({"type": "CloseStream"}))
                            return
                        await ws.send(chunk)

                async def receiver() -> None:
                    async for raw in ws:
                        data = json.loads(raw)
                        if data.get("type") != "Results":
                            continue
                        alt = data["channel"]["alternatives"][0]
                        if not alt.get("transcript"):
                            continue
                        await self._event_q.put(
                            TranscriptEvent(
                                text=alt["transcript"],
                                is_final=bool(data.get("is_final")),
                            )
                        )

                await asyncio.gather(sender(), receiver())
        except Exception:
            logger.exception("Deepgram STT stream failed")
        finally:
            await self._event_q.put(_SENTINEL)

    async def send_audio(self, chunk: bytes) -> None:
        await self._audio_q.put(chunk)

    async def close(self) -> None:
        await self._audio_q.put(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            evt = await self._event_q.get()
            if evt is _SENTINEL:
                return
            yield evt


class DeepgramSTTProvider(STTProvider):
    def __init__(self, *, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required when STT_PROVIDER=deepgram")
        self._api_key = api_key
        self._model = model

    def start_stream(
        self, *, sample_rate: int, language: str, overrides: Mapping[str, Any] | None = None
    ) -> STTStream:
        return DeepgramSTTStream(
            api_key=self._api_key,
            model=self._model,
            sample_rate=sample_rate,
            language=language,
            overrides=overrides,
        )
