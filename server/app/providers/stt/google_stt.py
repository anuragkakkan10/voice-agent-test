"""Google Cloud Speech-to-Text v2 streaming provider (Chirp models).

Uses the async gRPC client (`SpeechAsyncClient`) directly on the event
loop - no per-call background thread. A thread-per-call design (spawning
one OS thread to bridge a synchronous client into asyncio) caps out in the
hundreds of concurrent calls per process: each thread costs a multi-MB
stack and adds scheduler/GIL contention, long before CPU or memory would
otherwise be the limit. The async client lets thousands of concurrent
streams run as plain asyncio tasks instead, matching the Deepgram
provider's task-based pattern.

v2 (unlike v1) scopes recognition to a `Recognizer` resource path and a
specific location - Chirp models aren't served from the `global` location.
Chirp 3 specifically is only GA in the "us"/"eu" *multi-region* locations
(not per-zone regions like "us-central1" - confirmed live: that 400s with
'The model "chirp_3" does not exist in the location named "us-central1"'),
so this uses its own `settings.google_stt_location` (default "us"),
deliberately kept separate from `google_cloud_location` (which is used for
Vertex AI/Gemini and expects a per-zone region instead). `recognizers/_`
is the implicit, config-carrying recognizer that lets us skip pre-creating
a named Recognizer resource.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Mapping, Optional

from google.api_core.client_options import ClientOptions
from google.cloud import speech_v2 as speech

from ...config import settings
from .base import STTProvider, STTStream, TranscriptEvent

logger = logging.getLogger(__name__)

_SENTINEL = object()


class GoogleSTTStream(STTStream):
    def __init__(
        self,
        *,
        client: "speech.SpeechAsyncClient",
        recognizer: str,
        sample_rate: int,
        language: str,
        overrides: Mapping[str, Any] | None = None,
    ) -> None:
        overrides = overrides or {}
        self._client = client
        self._recognizer = recognizer
        recognition_config = speech.RecognitionConfig(
            explicit_decoding_config=speech.ExplicitDecodingConfig(
                encoding=speech.ExplicitDecodingConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=sample_rate,
                audio_channel_count=1,
            ),
            language_codes=[language],
            model=overrides.get("model", "chirp_3"),
            features=speech.RecognitionFeatures(
                enable_automatic_punctuation=overrides.get("punctuation", True),
            ),
        )
        self._streaming_config = speech.StreamingRecognitionConfig(
            config=recognition_config,
            streaming_features=speech.StreamingRecognitionFeatures(interim_results=True),
        )
        self._audio_q: "asyncio.Queue[Optional[bytes]]" = asyncio.Queue()
        self._event_q: "asyncio.Queue" = asyncio.Queue()
        self._closed = False
        self._task = asyncio.get_event_loop().create_task(self._run())

    async def _requests(self):
        # The first request must carry the recognizer + config alone; every
        # request after that must carry audio and nothing else.
        yield speech.StreamingRecognizeRequest(
            recognizer=self._recognizer,
            streaming_config=self._streaming_config,
        )
        while True:
            chunk = await self._audio_q.get()
            if chunk is None:
                return
            yield speech.StreamingRecognizeRequest(audio=chunk)

    async def _run(self) -> None:
        try:
            responses = await self._client.streaming_recognize(requests=self._requests())
            async for response in responses:
                for result in response.results:
                    if not result.alternatives:
                        continue
                    evt = TranscriptEvent(
                        text=result.alternatives[0].transcript,
                        is_final=result.is_final,
                    )
                    await self._event_q.put(evt)
        except Exception:
            logger.exception("Google STT streaming_recognize failed")
        finally:
            await self._event_q.put(_SENTINEL)

    async def send_audio(self, chunk: bytes) -> None:
        if not self._closed:
            await self._audio_q.put(chunk)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._audio_q.put(None)

    async def events(self) -> AsyncIterator[TranscriptEvent]:
        while True:
            evt = await self._event_q.get()
            if evt is _SENTINEL:
                return
            yield evt


class GoogleSTTProvider(STTProvider):
    def __init__(self) -> None:
        location = settings.google_stt_location
        client_options = (
            ClientOptions(api_endpoint=f"{location}-speech.googleapis.com")
            if location != "global"
            else None
        )
        self._client = speech.SpeechAsyncClient(client_options=client_options)
        self._recognizer = (
            f"projects/{settings.google_cloud_project}/locations/{location}/recognizers/_"
        )

    def start_stream(
        self, *, sample_rate: int, language: str, overrides: Mapping[str, Any] | None = None
    ) -> STTStream:
        return GoogleSTTStream(
            client=self._client,
            recognizer=self._recognizer,
            sample_rate=sample_rate,
            language=language,
            overrides=overrides,
        )
