"""Structured, per-turn latency + barge-in metrics for the voice pipeline.

Plain JSON log lines via the standard `logging` module - no metrics
backend/exporter, matching the rest of this project's dependency-free
approach. A bare JSON object per line is also what lets Cloud Logging
(this app's Cloud Run deployment) auto-parse these into structured,
queryable fields with zero extra config - hence the dedicated logger with
its own unprefixed formatter below, instead of going through
`logging.basicConfig`'s default `"%(levelname)s:%(name)s:%(message)s"`
(which would wrap the JSON in non-JSON text and break that parsing).

Two kinds of log line, keyed by `event`:
- "call_started" / "call_ended": one per call (a VoiceSession's lifetime).
- "turn": one per user turn - from the moment STT finalizes the user's
  utterance (`t_start`) through to either the response finishing
  playback or being cut off by a barge-in. Covers the latency breakdown
  a voice agent needs: LLM time-to-first-token and total generation
  time, the derived TTS-only contribution, the overall time-to-first-
  response-audio (the number that actually matters for perceived
  latency), total turn duration, and barge-in details.

Deliberately logs text *lengths*, never the actual transcript/reply
content - this is call metadata, not a transcript store.
"""
from __future__ import annotations

import contextvars
import json
import logging
import time
import uuid
from dataclasses import dataclass, field

logger = logging.getLogger("voice_metrics")
logger.propagate = False
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)


def _emit(event: str, **fields) -> None:
    logger.info(json.dumps({"event": event, **fields}, default=str))


def log_call_started(
    *, call_id: str, stt_provider: str, tts_provider: str, pipeline: str = "custom"
) -> None:
    _emit(
        "call_started",
        call_id=call_id,
        stt_provider=stt_provider,
        tts_provider=tts_provider,
        pipeline=pipeline,
    )


def log_call_ended(
    *,
    call_id: str,
    duration_s: float,
    turn_count: int,
    barge_in_count: int,
    pipeline: str = "custom",
) -> None:
    _emit(
        "call_ended",
        call_id=call_id,
        duration_s=round(duration_s, 3),
        turn_count=turn_count,
        barge_in_count=barge_in_count,
        pipeline=pipeline,
    )


@dataclass
class TurnMetrics:
    """One user turn's latency breakdown. Call the `mark_*` methods at
    the right points in session.py as the turn progresses, then exactly
    one terminal `finish()` call (idempotent if called more than once,
    since a barge-in and the normal completion path can race) - that's
    what actually emits the "turn" log line."""

    call_id: str
    turn_index: int
    stt_provider: str
    tts_provider: str
    finalized_by: str  # "is_final" | "silence_timeout" | "live_input_transcription"
    user_text_len: int

    # "custom" (session.py's STT/TTS+turn-taking pipeline), "live"
    # (live_session.py's Runner.run_live() pipeline), or "eval-text" (a
    # scripted scenario run via evals/run_scenarios.py, bypassing STT/TTS/
    # audio entirely) - lets all three land in the same log stream,
    # filterable/comparable on identical fields.
    pipeline: str = "custom"
    # Which evals/scenarios/*.yaml scenario this turn belongs to, if any -
    # None for a real call. Lets evals/report_latency.py break latency
    # down per scenario, not just per pipeline.
    scenario: str | None = None

    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    t_start: float = field(default_factory=time.monotonic)
    t_first_llm_token: float | None = None
    t_llm_done: float | None = None
    t_first_audio: float | None = None

    reply_text_len: int = 0
    barged_in: bool = False
    barge_in_at_s: float | None = None
    # One entry per agent-tool call made while producing this turn's
    # response (see wings_agent.py) - populated via record_tool_call()
    # below, not appended to directly, so any agent's tools can report
    # into it without session.py knowing anything about that agent's
    # tool set. started_at_s (relative to t_start) plus duration_ms is
    # what lets a later reader tell whether two tool calls actually
    # overlapped (ran in parallel) or were sequential.
    tool_calls: list[dict] = field(default_factory=list)
    # Token usage for this turn's LLM calls - set via record_llm_usage()
    # below (or written directly by evals/live_driver.py, which can't use
    # that contextvar-based path - see its module docstring for why).
    # None until an event with usage_metadata is seen; Gemini's streaming
    # usage_metadata is cumulative-so-far per event, not a per-event
    # delta, so the last value observed already IS the turn's total -
    # record_llm_usage overwrites rather than accumulates. This is what
    # lets a real $/minute cost be computed from actual measured usage
    # instead of guessing from text lengths (see the per-minute cost
    # comparison discussion this was added for).
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    thoughts_tokens: int | None = None
    total_tokens: int | None = None
    _finished: bool = False

    def mark_first_llm_token(self) -> None:
        if self.t_first_llm_token is None:
            self.t_first_llm_token = time.monotonic()

    def mark_llm_done(self) -> None:
        self.t_llm_done = time.monotonic()

    def mark_first_audio(self) -> None:
        if self.t_first_audio is None:
            self.t_first_audio = time.monotonic()

    def mark_barge_in(self) -> None:
        self.barged_in = True
        self.barge_in_at_s = self._elapsed(time.monotonic())

    def _elapsed(self, t: float | None) -> float | None:
        return round(t - self.t_start, 3) if t is not None else None

    def finish(self, *, error: str | None = None) -> None:
        if self._finished:
            return
        self._finished = True
        llm_ttft_s = self._elapsed(self.t_first_llm_token)
        response_ttfa_s = self._elapsed(self.t_first_audio)
        tts_component_s = (
            round(response_ttfa_s - llm_ttft_s, 3)
            if llm_ttft_s is not None and response_ttfa_s is not None
            else None
        )
        _emit(
            "turn",
            call_id=self.call_id,
            turn_id=self.turn_id,
            turn_index=self.turn_index,
            pipeline=self.pipeline,
            scenario=self.scenario,
            stt_provider=self.stt_provider,
            tts_provider=self.tts_provider,
            finalized_by=self.finalized_by,
            user_text_len=self.user_text_len,
            reply_text_len=self.reply_text_len,
            llm_ttft_s=llm_ttft_s,
            llm_total_s=self._elapsed(self.t_llm_done),
            prompt_tokens=self.prompt_tokens,
            output_tokens=self.output_tokens,
            thoughts_tokens=self.thoughts_tokens,
            total_tokens=self.total_tokens,
            tts_component_s=tts_component_s,
            response_ttfa_s=response_ttfa_s,
            turn_total_s=self._elapsed(time.monotonic()),
            barged_in=self.barged_in,
            barge_in_at_s=self.barge_in_at_s,
            tool_calls=self.tool_calls,
            error=error,
        )


# Holds the in-flight turn's TurnMetrics for the duration of session.py's
# _respond_to(), so an agent's tool implementations (e.g. wings_tools.py)
# can report their own timing without run_agent_turn's seam needing a
# metrics parameter - keeps the seam identical across every agent
# implementation. asyncio.Task creation snapshots the current contextvars,
# so this also propagates correctly into tasks ADK spawns to run multiple
# function calls in parallel (see google.adk.flows.llm_flows.functions).
current_turn: contextvars.ContextVar["TurnMetrics | None"] = contextvars.ContextVar(
    "current_turn", default=None
)


def record_llm_usage(
    *,
    prompt_tokens: int | None,
    output_tokens: int | None,
    thoughts_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    """Call whenever an LLM response event carries usage_metadata (see
    google.genai.types.GenerateContentResponseUsageMetadata). OVERWRITES
    the current turn's token counts rather than accumulating - Gemini's
    streaming usage_metadata is cumulative-so-far per event, not a
    per-event delta, so the last event of a turn already reports its
    total. A no-op outside a turn (same as record_tool_call)."""
    turn = current_turn.get()
    if turn is None:
        return
    turn.prompt_tokens = prompt_tokens
    turn.output_tokens = output_tokens
    turn.thoughts_tokens = thoughts_tokens
    turn.total_tokens = total_tokens


def record_tool_call(name: str, *, duration_s: float, ok: bool) -> None:
    """Call from within an agent tool implementation, after a datastore
    call completes, to attribute its latency to the current turn. A no-op
    if called outside of a turn (e.g. during create_call_session)."""
    turn = current_turn.get()
    if turn is None:
        return
    turn.tool_calls.append(
        {
            "name": name,
            "duration_ms": round(duration_s * 1000, 1),
            "started_at_s": round(time.monotonic() - turn.t_start - duration_s, 3),
            "ok": ok,
        }
    )


# Eval-only companion to current_turn/record_tool_call above: when armed
# by evals/run_scenarios.py, agent tools additionally record their full
# arguments and return value here, for evals/judge.py's grading. Kept
# deliberately separate from TurnMetrics.tool_calls (which feeds the
# production "turn" JSON log line, and is logged length/timing-only by
# design - see this module's docstring) so this can never leak real call
# content (prices, SKUs, customer specifics) into production logs - it
# stays None, a no-op, on every real call; nothing arms it outside evals/.
eval_tool_detail: contextvars.ContextVar["list[dict] | None"] = contextvars.ContextVar(
    "eval_tool_detail", default=None
)


def record_tool_call_detail(name: str, *, args: dict, result: object) -> None:
    """Eval-only: appends full call detail to whatever evals/
    run_scenarios.py armed via eval_tool_detail. A no-op if nothing armed
    it (i.e. on every real call)."""
    sink = eval_tool_detail.get()
    if sink is None:
        return
    sink.append({"name": name, "args": args, "result": result})
