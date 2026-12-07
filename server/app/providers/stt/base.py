"""Provider-agnostic streaming STT interface.

Any STT vendor (Google, Deepgram, Navana, ...) is wrapped behind this same
shape so the pipeline (app/session.py) never needs to know which one is
in use. A stream is a long-lived, full-duplex object: audio bytes go in
via `send_audio`, transcript events come out via `events()`, independently
and concurrently - which is what lets the pipeline keep listening for
barge-in while the bot is speaking.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, AsyncIterator, Mapping


@dataclass
class TranscriptEvent:
    text: str
    is_final: bool


class STTStream(ABC):
    """One open speech-recognition session for the lifetime of a call."""

    @abstractmethod
    async def send_audio(self, chunk: bytes) -> None:
        """Push one chunk of raw PCM16 mono audio (little-endian) into the stream."""

    @abstractmethod
    async def close(self) -> None:
        """Signal end of audio input and let the provider flush final results."""

    @abstractmethod
    def events(self) -> AsyncIterator[TranscriptEvent]:
        """Async-iterate transcript events (interim and final) as they arrive."""


class STTProvider(ABC):
    """Factory for STTStream instances. One provider instance is reused across calls."""

    @abstractmethod
    def start_stream(
        self, *, sample_rate: int, language: str, overrides: Mapping[str, Any] | None = None
    ) -> STTStream:
        """`overrides` carries per-call tuning knobs (already validated/coerced
        against this provider's `ParamSpec`s in `app/providers/params.py`),
        e.g. recognition model or punctuation - keyed by `ParamSpec.key`, not
        by the `stt_<key>` query param name. Empty/None means "use this
        provider's configured defaults"."""
