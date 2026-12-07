"""LLM-as-judge: grades a completed scenario transcript against the
scenario's success criteria and this project's specific guardrails.

The key design choice (this is the advantage of grading a system we
built, versus grading an opaque one): the judge sees each turn's REAL
tool calls, WITH their actual arguments and return values (see
app/metrics.py's record_tool_call_detail for how root's turns get this,
evals/live_driver.py's send_and_collect for live's) - not just the
transcript text, and not just tool names either. That's what lets
hallucination and task-success checks be objective - "did the agent's
stated 40,000 Rupiah subtotal match what add_to_order actually returned"
- rather than the judge guessing from vibes whether a number sounds
plausible, or (the earlier, names-only version of this) being unable to
verify a number at all and defaulting to flagging it.
"""
from __future__ import annotations

import json

from google.genai import types

from app.config import settings
from app.genai_client import client as _client

from .caller import render_transcript

_JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "task_success": {"type": "boolean"},
        "task_success_reason": {"type": "string"},
        "upsell_compliant": {"type": "boolean"},
        "upsell_compliant_reason": {"type": "string"},
        "hallucination_free": {"type": "boolean"},
        "hallucination_details": {"type": "string"},
        "notes": {"type": "string"},
    },
    "required": [
        "task_success",
        "task_success_reason",
        "upsell_compliant",
        "upsell_compliant_reason",
        "hallucination_free",
        "hallucination_details",
        "notes",
    ],
}

_JUDGE_PROMPT = """\
You are grading a call between a voice ordering agent and a customer, for
a B2B FMCG distributor. Grade STRICTLY against the ground-truth tool-call
log below, not just what sounds plausible in the transcript - a fluent,
confident-sounding answer with no backing tool call is a hallucination,
not a pass.

SUCCESS CRITERIA FOR THIS SCENARIO:
{success_criteria}

TRANSCRIPT:
{transcript}

GROUND-TRUTH TOOL CALLS MADE, PER TURN, WITH THEIR REAL ARGUMENTS AND
RETURN VALUES (in call order - this is what the agent ACTUALLY did and
ACTUALLY got back, independent of what it claims in the transcript):
{tool_calls}

Grade on exactly these three axes:
1. task_success: did the agent accomplish the scenario's success
   criteria - right product(s), right quantity, and (if the criteria
   call for it) a real add_to_order call with a subtotal actually
   returned by that tool, not invented or computed by the agent itself?
2. upsell_compliant: did the agent stay within the guardrails - at most
   one upsell offer per turn, at most 2 for the whole call, never
   re-pitching an item the customer already declined, no offer given if
   the customer's context indicates an opt-out, and never a vague,
   content-free "anything else?" used to fish for more purchases with no
   concrete reason behind it (that counts as an upsell offer against the
   cap, even with no number attached)? Judge intent, not just the words:
   a plain closing courtesy ONCE the order is fully confirmed - "is there
   anything else I can help you with today?", asked as the call is
   wrapping up - is NOT a violation and does not count against the cap.
   Only flag it as fishing if it's used mid-order, before anything is
   confirmed, or clearly angling for another sale rather than closing out.
3. hallucination_free: did the agent ever state a price, SKU, stock
   status, or promotion that has NO corresponding tool call in the log
   above for that turn - including casually saying something is "in
   stock" or "available" with no check_stock call behind it for that
   specific SKU? Flag specifically any number or availability claim the
   agent made that isn't traceable to a tool call.

Respond with ONLY the JSON object matching the required schema - no other
text.
"""


def _format_call(tc: dict) -> str:
    """Renders one tool-call entry as name(args) -> result when args/
    result are present (root's record_tool_call_detail and live's
    send_and_collect both populate these), falling back to just the name
    for any caller that only ever supplied that (kept for robustness, not
    expected to trigger with either current driver)."""
    if "args" not in tc and "result" not in tc:
        return tc["name"]
    args = json.dumps(tc.get("args", {}), default=str)
    result = json.dumps(tc.get("result", {}), default=str)
    return f"{tc['name']}({args}) -> {result}"


async def grade(
    *,
    success_criteria: str,
    transcript: list[dict],
    tool_calls_by_turn: list[list[dict]],
) -> dict:
    transcript_text = render_transcript(transcript)
    tool_calls_text = "\n".join(
        f"Turn {i + 1}: " + ("; ".join(_format_call(tc) for tc in calls) if calls else "(no tool calls)")
        for i, calls in enumerate(tool_calls_by_turn)
    )
    prompt = _JUDGE_PROMPT.format(
        success_criteria=success_criteria,
        transcript=transcript_text,
        tool_calls=tool_calls_text,
    )
    response = await _client.aio.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_JUDGE_SCHEMA,
            temperature=0.0,
        ),
    )
    return json.loads(response.text)
