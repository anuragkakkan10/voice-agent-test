"""Fast, latency-bounded classification of the user's utterance into a
filler-phrase category (see `audio/filler.py`), so the filler played
during LLM/TTS latency at least reacts to what the user said instead of
being generic every time.

This is a raw `google-genai` call, not routed through the ADK `Runner` -
no tools, no conversation history, no thinking tokens, single-word output.
It's a side call raced against a short timeout from `session.py`, so it
must be as fast as possible and must never be the slow path for a turn:
any failure or slow response just falls back to "generic".
"""
from __future__ import annotations

import logging

from google.genai import types

from ..config import settings
from ..genai_client import client as _client

logger = logging.getLogger(__name__)

CATEGORIES = ("lookup", "clarify", "empathy", "affirm", "generic")

_SYSTEM_INSTRUCTION = (
    "Classify the customer's message to a voice shopping assistant. Reply "
    "with exactly one word, no punctuation, from this set: "
    f"{', '.join(CATEGORIES)}.\n"
    "- lookup: asking to find, compare, or check a product, price, or spec\n"
    "- clarify: vague or ambiguous - a follow-up question will likely be needed\n"
    "- empathy: frustrated, confused, or reporting a problem\n"
    "- affirm: a short agreement, confirmation, or thanks with nothing to look up\n"
    "- generic: anything else\n"
)


async def classify(user_text: str) -> str:
    """Best-effort category label for `user_text` (see `CATEGORIES`).
    Falls back to "generic" on any error, timeout, or unrecognized output -
    callers race this against a short timeout, so it must never block."""
    try:
        response = await _client.aio.models.generate_content(
            model=settings.filler_classifier_model,
            contents=user_text,
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                max_output_tokens=6,
                temperature=0.0,
                thinking_config=types.ThinkingConfig(thinking_budget=0),
            ),
        )
        label = (response.text or "").strip().lower()
        return label if label in CATEGORIES else "generic"
    except Exception:
        logger.exception("Filler classification failed; falling back to generic")
        return "generic"
