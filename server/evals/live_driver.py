"""Drives agent/runtime.py's live_runner (the REAL Live/native-audio
model) with TEXT input via LiveRequestQueue.send_content(), instead of
real microphone audio - avoids synthesizing the simulated caller's
speech into audio. Confirmed live: gemini-live-2.5-flash-native-audio
refuses response_modalities=['TEXT'] outright ("Text output is not
supported for native audio output model"), so its audio-generation cost
is unavoidable - this only saves the *input* side.

One continuous run_live() session spans the whole scenario, matching how
a real call actually works - reopening a fresh live connection per turn
would risk losing the model's own conversational context, unlike
run_agent_turn's request/response shape where ADK's SessionService
reloads history on every call regardless.

Turn boundaries are inherently fuzzy for this model (see live_session.py:
turn_complete fires per short segment - e.g. right before a tool call -
not per full answer, and this model reports no reliable interaction_status
to disambiguate). live_session.py has to solve that under real-time
constraints; this is an offline batch eval, so a simple quiet-period
heuristic is safe and much simpler: after sending a customer line, keep
collecting events until QUIET_PERIOD_S passes with nothing new, or
MAX_TURN_WAIT_S total elapses.

CONFIRMED LIVE: that quiet-period wait must NOT be implemented as
`asyncio.wait_for(event_iter.__anext__(), timeout=...)` directly on the
run_live() generator - wait_for cancels the wrapped call on timeout, and
cancelling an in-flight __anext__() on this generator tears down the
ENTIRE underlying live connection ("Root node ... was cancelled"), not
just "no event yet." Every turn after the first then saw the generator
already exhausted (StopAsyncIteration instantly) and got an empty reply.
Fix: a background task continuously pumps run_live()'s events into a
plain asyncio.Queue, and only that queue's .get() is ever wrapped in
wait_for - cancelling a queue read is always safe, and the underlying
generator is never left waiting on us between turns.

Tool calls are read directly off each event's get_function_calls(), NOT
via app/metrics.py's record_tool_call()/current_turn contextvar. Tried
that first: _pump_task runs forever in its own asyncio Task (started
once in __init__, serving every turn), and ADK's internal tool dispatch
spawns its own child tasks INSIDE that task's context - current_turn.set()
called from send_and_collect (a different task) has no effect there, and
even re-asserting it every loop iteration inside _pump itself couldn't
be gotten to run reliably before ADK's internal task creation for a given
event (timing not under this code's control). Reading get_function_calls()
straight off the event stream this method already consumes has no such
race - confirmed live it reliably shows each function call as its own
event, independent of any contextvar plumbing. The cost: no per-tool
duration_ms here (that only exists inside wings_tools.py's timing
wrapper, which still isn't attributed correctly for this driver) - only
which tools ran, which is all evals/judge.py actually needs.
"""
from __future__ import annotations

import asyncio
import contextlib

from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types

from app.agent.runtime import live_runner
from app.config import settings
from app.metrics import TurnMetrics


def _collapse_exact_repeat(text: str) -> str:
    """Confirmed live: this model can produce two separate transcription
    segments (each growing incrementally and cleanly WITHIN itself, so
    the dedup in send_and_collect's loop doesn't catch it) whose CONTENT
    fully restates the same sentence(s) - observed consistently as the
    whole reply being exactly two identical halves back-to-back with no
    separator. Collapses that specific, confirmed pattern; leaves
    anything else (including a genuinely different repeated word/phrase)
    untouched rather than guessing at general dedup."""
    n = len(text)
    if n > 0 and n % 2 == 0 and text[: n // 2] == text[n // 2 :]:
        return text[: n // 2]
    return text

# How long to wait for the FIRST event of a turn before giving up -
# generous, since a cold live connection (or a tool-call round trip) can
# take several seconds before anything arrives at all. Confirmed live:
# using QUIET_PERIOD_S here too caused a slow-starting turn's answer (and
# its tool call) to arrive AFTER this method had already given up and
# reset current_turn - record_tool_call found nothing to attach to and
# silently dropped it, and the answer itself got folded into whatever
# turn was "current" by the time it landed (visibly: a later turn's
# reply contained the answer to an earlier, apparently-empty turn).
INITIAL_WAIT_S = 15.0
# How long to wait for the NEXT event once this turn has already started
# producing output - safe to be much tighter here, since "gone quiet
# after actually speaking" is a real signal, unlike "hasn't started yet."
QUIET_PERIOD_S = 2.0
MAX_TURN_WAIT_S = 30.0

_STREAM_ENDED = object()


class LiveScenarioDriver:
    """One instance per scenario - wraps one continuous run_live() session."""

    def __init__(self, user_id: str, session_id: str) -> None:
        assert live_runner is not None, "live target requires AGENT_RUNTIME=wings"
        self._queue = LiveRequestQueue()
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(language_code=settings.language_code),
        )
        self._events: asyncio.Queue = asyncio.Queue()
        self._pump_task = asyncio.create_task(
            self._pump(user_id=user_id, session_id=session_id, run_config=run_config)
        )
        # Session-cumulative token counters as of the end of the PREVIOUS
        # turn - see send_and_collect's usage_metadata handling for why
        # this exists.
        self._cumulative_prompt_tokens = 0
        self._cumulative_total_tokens = 0

    async def _pump(self, *, user_id: str, session_id: str, run_config: RunConfig) -> None:
        """Runs for the whole scenario, not per turn - continuously drains
        run_live()'s events into a plain queue (see module docstring for
        why this has to be a persistent background task, and why tool
        calls are read directly off events rather than through this
        task's own context)."""
        try:
            async for event in live_runner.run_live(
                user_id=user_id,
                session_id=session_id,
                live_request_queue=self._queue,
                run_config=run_config,
            ):
                await self._events.put(event)
        except Exception as exc:  # noqa: BLE001 - surfaced to the consumer, not swallowed
            await self._events.put(exc)
        finally:
            await self._events.put(_STREAM_ENDED)

    async def send_and_collect(
        self,
        customer_text: str,
        turn: TurnMetrics,
        tool_call_detail: list[dict] | None = None,
    ) -> str:
        """Sends one customer text turn, returns the agent's full reply
        text (concatenated across however many turn_complete segments it
        took to say it), and records every tool call made along the way
        directly onto turn.tool_calls (see module docstring for why this
        reads events.get_function_calls() rather than going through
        app/metrics.py's usual current_turn contextvar path).

        If tool_call_detail is passed, also appends {name, args, result}
        for evals/judge.py - paired by FunctionCall/FunctionResponse.id,
        matching wings_tools.py's record_tool_call_detail's shape for the
        root target so judge.py can treat both the same way. A call whose
        response never arrives before this turn ends (e.g. the model
        hangs on one) is silently dropped from tool_call_detail but still
        recorded name-only in turn.tool_calls - a known gap, not handled."""
        self._queue.send_content(types.Content(role="user", parts=[types.Part(text=customer_text)]))

        pending_calls: dict[str, dict] = {}
        reply_buf = ""
        segment_buf = ""
        seen_any_event = False
        # Latest cumulative prompt/total seen this turn, seeded from
        # where the previous turn left off - see the usage_metadata
        # handling below for why these need delta math, not raw values.
        latest_cumulative_prompt = self._cumulative_prompt_tokens
        latest_cumulative_total = self._cumulative_total_tokens
        turn_output_tokens = 0
        turn_thoughts_tokens = 0
        loop = asyncio.get_event_loop()
        deadline = loop.time() + MAX_TURN_WAIT_S
        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            per_wait_timeout = QUIET_PERIOD_S if seen_any_event else INITIAL_WAIT_S
            try:
                item = await asyncio.wait_for(self._events.get(), timeout=min(per_wait_timeout, remaining))
            except asyncio.TimeoutError:
                break
            seen_any_event = True

            if item is _STREAM_ENDED:
                # Put back for any later send_and_collect call (or
                # aclose) to also see the stream is over.
                await self._events.put(_STREAM_ENDED)
                break
            if isinstance(item, Exception):
                await self._events.put(_STREAM_ENDED)
                raise item
            event = item

            if event.usage_metadata is not None:
                # CONFIRMED LIVE (3-turn diagnostic): prompt_token_count
                # and total_token_count grow monotonically ACROSS THE
                # WHOLE SESSION (e.g. 1425 -> 1711 -> 1910 over 3 turns) -
                # they're session-cumulative, not per-turn, so a later
                # turn's raw value would overstate that turn's own usage
                # by however much came before it. candidates_token_count
                # (output) does the opposite - it DECREASED turn over
                # turn in the same test (217 -> 129 -> 89), consistent
                # with it being a per-generation-cycle count instead, not
                # cumulative. So: delta the cumulative fields against
                # where the previous turn left off; sum the per-cycle
                # fields across however many generation cycles happen
                # within this one logical turn (a turn can span several,
                # per the turn_complete-fires-per-segment behavior
                # documented elsewhere in this file).
                um = event.usage_metadata
                if um.prompt_token_count is not None:
                    latest_cumulative_prompt = um.prompt_token_count
                if um.total_token_count is not None:
                    latest_cumulative_total = um.total_token_count
                if um.candidates_token_count is not None:
                    turn_output_tokens += um.candidates_token_count
                if um.thoughts_token_count is not None:
                    turn_thoughts_tokens += um.thoughts_token_count

            for fc in event.get_function_calls() or []:
                turn.tool_calls.append(
                    {"name": fc.name, "duration_ms": None, "started_at_s": None, "ok": True}
                )
                if tool_call_detail is not None:
                    pending_calls[fc.id] = {"name": fc.name, "args": dict(fc.args or {})}

            if tool_call_detail is not None:
                for fr in event.get_function_responses() or []:
                    entry = pending_calls.pop(fr.id, {"name": fr.name, "args": {}})
                    entry["result"] = fr.response
                    tool_call_detail.append(entry)

            if event.output_transcription is not None:
                text = event.output_transcription.text or ""
                if text and text != segment_buf:
                    new_part = text[len(segment_buf):] if text.startswith(segment_buf) else text
                    segment_buf = text
                    reply_buf += new_part
                    turn.mark_first_llm_token()
                    turn.reply_text_len += len(new_part)

            # Deliberately NOT resetting segment_buf on turn_complete,
            # unlike live_session.py: that reset exists there to frame
            # each real-time audio segment for client playback, a
            # concern this eval driver doesn't have - it only wants
            # ONE clean, complete reply per customer turn. Confirmed live
            # that this model can resend overlapping/identical text
            # across a turn_complete boundary within what's still
            # logically one answer (e.g. paused for a tool call, then
            # continued) - resetting here caused that repeat to be
            # treated as entirely new text and duplicated in reply_buf.
            # Leaving segment_buf alone lets the same text != segment_buf
            # dedup check above catch an exact repeat across that
            # boundary too, while a genuinely new segment (different
            # text, doesn't start with segment_buf) still falls through
            # to the startswith-fallback branch and gets appended
            # correctly.

        turn.prompt_tokens = max(0, latest_cumulative_prompt - self._cumulative_prompt_tokens)
        turn.total_tokens = max(0, latest_cumulative_total - self._cumulative_total_tokens)
        turn.output_tokens = turn_output_tokens or None
        turn.thoughts_tokens = turn_thoughts_tokens or None
        self._cumulative_prompt_tokens = latest_cumulative_prompt
        self._cumulative_total_tokens = latest_cumulative_total

        return _collapse_exact_repeat(reply_buf.strip())

    async def aclose(self) -> None:
        self._queue.close()
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self._pump_task, timeout=5.0)
        if not self._pump_task.done():
            self._pump_task.cancel()
