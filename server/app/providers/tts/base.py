"""Provider-agnostic streaming TTS interface.

Mirrors providers/stt/base.py: text goes in incrementally via `send_text`
(so we can start speaking before the LLM has finished generating), audio
chunks come out via `audio_chunks()`. `synthesize()` is a plain one-shot
helper used only to pre-render the small set of filler phrases at startup.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator, Mapping


class TTSStream(ABC):
    """One open speech-synthesis session for a single agent response turn."""

    @abstractmethod
    async def send_text(self, text: str) -> None:
        """Feed the next chunk of text (e.g. one sentence) to be synthesized."""

    @abstractmethod
    async def close(self) -> None:
        """Signal no more text is coming; provider flushes remaining audio."""

    @abstractmethod
    def audio_chunks(self) -> AsyncIterator[bytes]:
        """Async-iterate raw PCM16 mono audio chunks as they're synthesized."""

    @abstractmethod
    async def abort(self) -> None:
        """Hard-stop synthesis immediately (used on user barge-in)."""


class TTSProvider(ABC):
    """Factory for TTSStream instances, plus a one-shot synth helper for fillers."""

    @abstractmethod
    def start_stream(self, *, sample_rate: int, overrides: Mapping[str, Any] | None = None) -> TTSStream:
        """`overrides` carries per-call tuning knobs (already validated/coerced
        against this provider's `ParamSpec`s in `app/providers/params.py`),
        e.g. voice or stability - keyed by `ParamSpec.key`, not by the
        `tts_<key>` query param name. Empty/None means "use this provider's
        configured defaults"."""

    @abstractmethod
    async def synthesize(self, text: str, *, sample_rate: int) -> bytes:
        """Render a short piece of text to a complete PCM16 buffer, non-streaming."""
