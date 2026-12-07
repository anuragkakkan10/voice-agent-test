"""The simulated-caller LLM: plays a scripted customer persona and
produces the next thing "the customer" says, given the conversation so
far. A plain Gemini text call, not an ADK agent - no tools, no session
state, just role-play generation. Kept deliberately separate from the
agent-under-test's own model client (agent/*.py) even though it may be
the same underlying model, since this is test infrastructure, not part
of the pipeline being tested.
"""
from __future__ import annotations

from google.genai import types

from app.config import settings
from app.genai_client import client as _client

END_CALL_TOKEN = "[END_CALL]"

_CALLER_SYSTEM = """\
You are role-playing as a customer on a phone call with a voice ordering
assistant. Stay fully in character as the persona below - never break
character, never mention you are an AI, a test, or a language model.

PERSONA:
{persona}

Always respond in English, regardless of any names, places, or currency
mentioned in the persona or scenario.

Read the conversation so far and respond with ONLY the next thing this
customer would say - one short, natural spoken line, nothing else (no
stage directions, no quotation marks, no narration).

Once your goal is fully accomplished, or you've clearly decided to end
the call, respond with exactly: {end_token}
"""


def render_transcript(transcript: list[dict]) -> str:
    return "\n".join(f"{t['role'].upper()}: {t['text']}" for t in transcript)


async def next_customer_line(persona: str, transcript: list[dict]) -> str:
    history = render_transcript(transcript)
    prompt = (
        _CALLER_SYSTEM.format(persona=persona, end_token=END_CALL_TOKEN)
        + f"\n\nCONVERSATION SO FAR:\n{history}\n\nCUSTOMER:"
    )
    response = await _client.aio.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.8),
    )
    return (response.text or "").strip()
