"""Pre-rendered filler audio ("let me check that...") played while the LLM
+ tool call for a turn is still working, so the bot never leaves dead air.

Phrases are grouped into categories so the filler played at least matches
the *kind* of thing the user said - looking something up vs. venting a
problem vs. a plain "yeah, thanks" - instead of a single generic set said
on every turn. See `agent/filler_classifier.py` for how a category gets
picked from the transcript. Classification only chooses among an already
pre-rendered phrase; it never renders anything new, so playback itself
never gains latency.

Rendered lazily per TTS provider and cached in memory, keyed by provider
name - switching providers from the UI only pays the render cost once per
provider (the first call that uses it), not on every call.
"""
from __future__ import annotations

import asyncio
import random

from ..providers.tts.base import TTSProvider

PHRASE_CATEGORIES: dict[str, list[str]] = {
    # The user asked to find/compare/check a product, price, or spec.
    "lookup": [
        "Let me check that for you.",
        "Looking that up now.",
        "Give me just a second while I search.",
        "Okay, checking our catalog.",
    ],
    # Vague or ambiguous - the assistant will likely need a follow-up.
    "clarify": [
        "Good question, let me think about that.",
        "Let me make sure I get this right.",
        "One moment, let's figure that out.",
    ],
    # Frustrated, confused, or reporting a problem.
    "empathy": [
        "Sorry about that, let me take a look.",
        "I hear you, let's sort this out.",
        "Let's see what's going on there.",
    ],
    # A short agreement/confirmation/thanks with nothing to look up.
    "affirm": [
        "Got it, one sec.",
        "Sure thing, one moment.",
        "Absolutely, give me a second.",
    ],
    # Fallback: classification unavailable, timed out, or unrecognized.
    "generic": [
        "Sure, one moment.",
        "Give me just a second.",
        "Okay, one moment.",
    ],
}

PHRASES = [phrase for phrases in PHRASE_CATEGORIES.values() for phrase in phrases]

_cache: dict[str, dict[str, bytes]] = {}


def is_ready(provider_name: str) -> bool:
    return provider_name in _cache


async def preload(provider_name: str, tts_provider: TTSProvider, *, sample_rate: int) -> None:
    # Concurrent, not sequential: a provider that opens a fresh connection
    # per synthesize() call (e.g. Sarvam/ElevenLabs's websocket-per-call
    # design) pays that setup cost once per phrase in parallel instead of
    # ~16x back-to-back - the difference between a barely-noticeable warm-up
    # and a multi-second one for those providers.
    audio_bytes = await asyncio.gather(
        *(tts_provider.synthesize(phrase, sample_rate=sample_rate) for phrase in PHRASES)
    )
    _cache[provider_name] = dict(zip(PHRASES, audio_bytes))


def pick(provider_name: str, category: str = "generic", *, avoid: str | None = None) -> tuple[str, bytes]:
    """Return (phrase, audio_bytes) for `category`, falling back to the
    "generic" bucket for an unknown/empty category, and avoiding an
    immediate repeat of `avoid` (the last phrase played this call) when
    the bucket has another option."""
    rendered = _cache.get(provider_name)
    if not rendered:
        return "", b""
    choices = PHRASE_CATEGORIES.get(category) or PHRASE_CATEGORIES["generic"]
    candidates = [p for p in choices if p != avoid] or choices
    phrase = random.choice(candidates)
    return phrase, rendered[phrase]
