"""The Gemini Live API pipeline: an alternative to session.py's VoiceSession,
selected per-call via /ws/call?pipeline=live (see main.py). Talks to the
exact same agent (same tools, same instruction) as the custom pipeline -
see agent/runtime.py's live_runner - but drives it through ADK's
Runner.run_live() instead of Runner.run_async(), so audio in, turn-taking,
and barge-in are all handled natively by the Live model itself instead of
by our own STT providers + turn-taking state machine.

Audio OUT is off: RunConfig requests response_modalities=[TEXT], so the
model replies with text instead of synthesized speech - no
voice_config/speech_config needed. CONFIRMED LIVE both ways now:
gemini-live-2.5-flash (Vertex's half-cascade model) returns real
synthesized audio when response_modalities=[AUDIO] + speech_config are
requested instead - this file was briefly flipped to that shape to verify
it, then reverted back to TEXT since text-only output is what this
pipeline is for. If audio output is ever wanted again, that earlier
version is straightforward to restore: response_modalities=[AUDIO],
speech_config (language_code + voice_config), read event.output_transcription
instead of event.content.parts for reply text, and forward
event.content.parts[].inline_data.data as binary frames framed by
audio_start/audio_end (same wire shape as session.py's).

Getting to a working TEXT connection at all took two rounds of
live-confirmed findings, both about *which* Live model/location this talks
to rather than this file's own logic:

  1. response_modalities=[TEXT] 400s with "1007 ... Text output is not
     supported for native audio output model." against any native-audio
     Live model - a hard API constraint, not a config mistake.
     gemini-live-2.5-flash is Vertex's half-cascade model and DOES support
     TEXT, but it's only served at the `global` endpoint - a *regional*
     location (e.g. us-central1) apparently routes to a native-audio
     deployment instead, which is what produced the 1007 above.
  2. An earlier attempt at gemini-live-2.5-flash + a regional location got
     a *different* error (1008 policy-violation, "not enabled on this
     project") and concluded the model just wasn't available here,
     switching LIVE_MODEL to gemini-live-2.5-flash-native-audio instead -
     which meant (1) applied unconditionally and TEXT was a dead end. The
     1008 turned out to be the same location bug as (1), not a real
     access restriction: gemini-live-2.5-flash + GOOGLE_LIVE_LOCATION=global
     (see config.py) connects fine.

Because this is the real half-cascade text mode (not an audio-discard
workaround), `event.output_transcription` never arrives (nothing gets
synthesized to transcribe) - the agent's reply text instead comes through
`event.content.parts[].text`, consumed with the exact same partial/
final-fallback convention already used by agent/wings_agent.py's
run_agent_turn for the non-Live SSE path (confirmed against the installed
ADK's GeminiLlmConnection.receive(): partial=True parts are per-message
deltas taken as-is; a partial=False part only appears as a same-turn
fallback when no partials preceded it).

This is genuinely new, unverified-against-a-real-call territory (ADK's own
docs call run_live "experimental"), unlike session.py which has been
battle-tested against real calls this session. Comments below flag the
specific event-shape assumptions worth double-checking against a real
call's logs before trusting them.

Wire protocol (audio_start/audio_end/binary response-audio frames from
session.py's protocol are intentionally absent here - this pipeline never
sends response audio):

    Client -> server:
        binary frames  = raw PCM16 mono mic audio (INPUT_SAMPLE_RATE_HZ)
        {"type": "call_end"}
        {"type": "text_input", "text": "..."}  = typed input, an alternative
            to speaking - injected into the same live session as a normal
            text turn (LiveRequestQueue.send_content, not send_realtime),
            so Gemini replies to it exactly as it would a spoken utterance.
            Known gap: unlike session.py's text_input (which goes through
            the same _finalize_turn() as a spoken turn), a typed turn here
            doesn't get a TurnMetrics/current_turn the way
            event.input_transcription.finished normally starts one - the
            reply still streams back correctly, it just isn't captured in
            per-turn metrics yet.

    Server -> client:
        {"type": "final_transcript", "text": "..."}
        {"type": "agent_text_delta", "text": "..."}
        {"type": "interrupt"}
        {"type": "error", "message": "..."}

Turn-taking and barge-in are NOT reimplemented here: Gemini Live's own
voice-activity detection decides when the user's utterance is done
(surfaced as `event.input_transcription` with `finished=True`) and
whether the user talked over the model (`event.interrupted=True`) - both
of `session.py`'s custom is_final/silence-timeout/BARGE_IN_MIN_CHARS logic
and its playback-lag tail-window tracking are specific to a pipeline that
paces streamed TTS audio against real-time playback; there's no audio
output here at all, so there's no equivalent gap to bridge.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import uuid

from fastapi import WebSocket, WebSocketDisconnect
from google.adk.agents.live_request_queue import LiveRequestQueue
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.genai import types

from .agent.runtime import create_call_session, live_runner
from .config import settings
from .metrics import TurnMetrics, current_turn, log_call_ended, log_call_started

logger = logging.getLogger(__name__)


class LiveVoiceSession:
    def __init__(self, ws: WebSocket, *, user_id: str | None = None) -> None:
        self._ws = ws
        self._user_id = user_id or f"user-{uuid.uuid4()}"
        self._session_id = f"call-{uuid.uuid4()}"

        self._call_start = time.monotonic()
        self._turn_count = 0
        self._barge_in_count = 0
        self._current_turn: TurnMetrics | None = None

        # Holds the user-transcript stream's current full text-so-far,
        # overwritten (not appended to) on every event - CONFIRMED live
        # that input_transcription is not a pure incremental fragment
        # (unlike ADK's SSE partials - see LEARNINGS.md): a short
        # utterance's complete text arrived twice, identical, across two
        # events. Overwriting converges to the latest value either way.
        self._input_buf = ""
        # Per-generation-segment state for the event.content.parts[].text
        # handling in _event_loop - see that method for why partial vs.
        # non-partial text needs different treatment.
        self._saw_partial_output = False
        self._final_text_fallback = ""
        self._output_log_buf = ""

        # Token usage tracking - see the usage_metadata handling in
        # _event_loop for why this needs delta math, not raw values:
        # prompt/total_token_count are cumulative for the WHOLE session
        # (this call spans many turns over one persistent live
        # connection), not per-turn, while candidates/thoughts_token_count
        # are per-generation-cycle and need summing across however many
        # cycles happen within one logical turn instead.
        self._cumulative_prompt_tokens = 0  # baseline: value as of the end of the previous turn
        self._cumulative_total_tokens = 0  # baseline: value as of the end of the previous turn
        self._latest_cumulative_prompt = 0  # newest raw value seen, updated on every event
        self._latest_cumulative_total = 0  # newest raw value seen, updated on every event
        self._turn_output_tokens = 0  # summed across this turn's generation cycles so far
        self._turn_thoughts_tokens = 0  # summed across this turn's generation cycles so far

    async def run(self) -> None:
        assert live_runner is not None, "LiveVoiceSession requires agent.runtime.live_runner"

        self._session_id = await create_call_session(self._user_id, self._session_id)
        log_call_started(
            call_id=self._session_id,
            stt_provider="gemini_live",
            tts_provider="gemini_live",
            pipeline="live",
        )

        live_request_queue = LiveRequestQueue()
        run_config = RunConfig(
            streaming_mode=StreamingMode.BIDI,
            response_modalities=[types.Modality.TEXT],
            # input_audio_transcription/output_audio_transcription default
            # to enabled (RunConfig's own default_factory) - left unset
            # here rather than re-specified, so final_transcript keeps
            # working without extra config. output_audio_transcription is a
            # no-op under TEXT-only responses (nothing gets synthesized to
            # transcribe) but harmless to leave at its default.
        )

        try:
            await asyncio.gather(
                self._recv_loop(live_request_queue),
                self._event_loop(live_request_queue, run_config),
            )
        except WebSocketDisconnect:
            pass
        finally:
            self._finish_current_turn()
            with contextlib.suppress(Exception):
                live_request_queue.close()
            log_call_ended(
                call_id=self._session_id,
                duration_s=time.monotonic() - self._call_start,
                turn_count=self._turn_count,
                barge_in_count=self._barge_in_count,
                pipeline="live",
            )

    # ---- inbound: client audio/control -> Live model ----

    async def _recv_loop(self, live_request_queue: LiveRequestQueue) -> None:
        while True:
            message = await self._ws.receive()
            if message["type"] == "websocket.disconnect":
                live_request_queue.close()
                return
            data = message.get("bytes")
            if data is not None:
                live_request_queue.send_realtime(
                    types.Blob(
                        data=data,
                        mime_type=f"audio/pcm;rate={settings.input_sample_rate}",
                    )
                )
                continue
            text = message.get("text")
            if text:
                await self._handle_client_json(text, live_request_queue)

    async def _handle_client_json(self, raw: str, live_request_queue: LiveRequestQueue) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        msg_type = msg.get("type")
        if msg_type == "call_end":
            live_request_queue.close()
        elif msg_type == "text_input":
            text = msg.get("text")
            if text:
                # Gemini Live's input isn't audio-only - send_content() (as
                # opposed to send_realtime(), used for audio blobs above)
                # injects a normal turn into the same live session, same
                # shape as agent/wings_agent.py's run_agent_turn's own
                # Content construction. partial=False marks it a complete
                # turn, same as finishing a spoken utterance.
                live_request_queue.send_content(
                    types.Content(role="user", parts=[types.Part(text=text)]),
                    partial=False,
                )

    # ---- outbound: Live model events -> client wire protocol ----

    async def _event_loop(self, live_request_queue: LiveRequestQueue, run_config: RunConfig) -> None:
        async for event in live_runner.run_live(
            user_id=self._user_id,
            session_id=self._session_id,
            live_request_queue=live_request_queue,
            run_config=run_config,
        ):
            if event.usage_metadata is not None:
                # CONFIRMED LIVE (see evals/live_driver.py's identical
                # comment for the 3-turn diagnostic that found this):
                # prompt/total_token_count grow monotonically across the
                # WHOLE session, not per turn; candidates/thoughts are
                # per-generation-cycle instead. self._latest_cumulative_*
                # just tracks the newest raw value seen; _finish_current_turn
                # turns that into this turn's own delta and advances the
                # baseline.
                um = event.usage_metadata
                if um.prompt_token_count is not None:
                    self._latest_cumulative_prompt = um.prompt_token_count
                if um.total_token_count is not None:
                    self._latest_cumulative_total = um.total_token_count
                if um.candidates_token_count is not None:
                    self._turn_output_tokens += um.candidates_token_count
                if um.thoughts_token_count is not None:
                    self._turn_thoughts_tokens += um.thoughts_token_count

            # Barge-in: Gemini Live's own VAD detected the user talking
            # over the model - forward the same {"type": "interrupt"}
            # app.js already handles from the custom pipeline, and close
            # out whatever turn was in flight as barged-in.
            if event.interrupted:
                if self._current_turn is not None:
                    self._current_turn.mark_barge_in()
                    self._barge_in_count += 1
                self._finish_current_turn(error="barged_in")
                await self._send_json({"type": "interrupt"})

            if event.input_transcription is not None:
                # OVERWRITE, not append: confirmed live that `.text` isn't
                # a pure incremental fragment - a short utterance's
                # complete text arrived twice, identical, across two
                # events (one presumably mid-transcription, one at
                # `finished=True`), and `+=` duplicated it verbatim in the
                # on-screen caption ("I want to buy noodles and
                # toothpaste.I want to buy noodles and toothpaste."). This
                # also naturally handles genuine incremental growth
                # correctly (each new value simply replaces the old), and
                # collapses an exact repeat to a no-op.
                text = event.input_transcription.text or ""
                if text:
                    self._input_buf = text
                if event.input_transcription.finished:
                    await self._finalize_user_turn()

            if event.content and event.content.parts:
                # Same convention as agent/wings_agent.py's run_agent_turn
                # (non-Live SSE path): partial=True parts are per-message
                # deltas, sent to the client as-is. A partial=False part is
                # only a same-turn fallback for when the connection had to
                # flush a merged block without ever sending partials for it
                # (see GeminiLlmConnection.receive()) - guarded by
                # _saw_partial_output so a normal turn (which does stream
                # partials) never gets that text sent twice.
                for part in event.content.parts:
                    if getattr(part, "thought", False):
                        continue
                    text_val = getattr(part, "text", None)
                    if not text_val:
                        continue
                    if event.partial:
                        self._saw_partial_output = True
                        # Logged here (only for text actually sent to the
                        # client), not unconditionally for every part seen -
                        # a normal turn gets both these partial deltas AND a
                        # non-partial flush of the same merged text at
                        # turn_complete (see GeminiLlmConnection.receive()),
                        # and logging both would show the reply twice even
                        # though the _saw_partial_output guard below already
                        # keeps the client from getting it twice.
                        self._output_log_buf += text_val
                        if self._current_turn is not None:
                            self._current_turn.mark_first_llm_token()
                            self._current_turn.reply_text_len += len(text_val)
                        await self._send_json({"type": "agent_text_delta", "text": text_val})
                    else:
                        self._final_text_fallback += text_val

            if event.turn_complete:
                if not self._saw_partial_output and self._final_text_fallback:
                    text_val = self._final_text_fallback
                    self._output_log_buf += text_val
                    if self._current_turn is not None:
                        self._current_turn.mark_first_llm_token()
                        self._current_turn.reply_text_len += len(text_val)
                    await self._send_json({"type": "agent_text_delta", "text": text_val})
                # Debug aid only - deliberately NOT in metrics.py, which
                # exists specifically to never log transcript content (see
                # its module docstring). This is plain app logging for
                # iterating on this still-experimental pipeline, same
                # spirit as logging tool-call URLs via httpx's own logger.
                if self._output_log_buf.strip():
                    logger.info("AGENT: %s", self._output_log_buf.strip())
                # A new generation segment (e.g. after a tool-call pause)
                # starts its own partial/final tracking from scratch.
                self._saw_partial_output = False
                self._final_text_fallback = ""
                self._output_log_buf = ""
                # Deliberately NOT finishing the metrics turn here. Tried
                # gating on event.interaction_status (IN_PROGRESS vs IDLE)
                # first, per RunConfig's documented guidance for models
                # that report it - confirmed live that this model doesn't
                # report it (stays None), so that check was a no-op and
                # every turn_complete was still being treated as terminal.
                # And empirically, this model's turn_complete fires per
                # short generation *segment*, including an essentially
                # empty segment right as it decides to call a tool, with
                # no reliable signal distinguishing that from "actually
                # done." Closing the turn here was resetting current_turn
                # before the tool call or its eventual spoken answer
                # arrived - tool_calls came back empty on every turn
                # despite real get_price/search_products calls firing, and
                # several turns logged reply_text_len=0 with the real
                # answer misattributed to whatever turn started next. See
                # _finalize_user_turn (closes the previous turn when the
                # next one starts) and the barge-in branch above for the
                # two boundaries this now actually relies on.

    async def _finalize_user_turn(self) -> None:
        text, self._input_buf = self._input_buf.strip(), ""
        if not text:
            return
        # Debug aid only - see the matching AGENT: log in _event_loop.
        logger.info("USER: %s", text)
        # Defensive: a new user utterance finalizing while the previous
        # turn is still IN_PROGRESS (talking over a tool-call pause, not a
        # real barge-in) would otherwise silently drop that turn's
        # metrics when current_turn gets overwritten below.
        if self._current_turn is not None:
            self._finish_current_turn()
        await self._send_json({"type": "final_transcript", "text": text})
        self._turn_count += 1
        turn = TurnMetrics(
            call_id=self._session_id,
            turn_index=self._turn_count,
            stt_provider="gemini_live",
            tts_provider="gemini_live",
            finalized_by="live_input_transcription",
            user_text_len=len(text),
            pipeline="live",
        )
        self._current_turn = turn
        current_turn.set(turn)

    def _finish_current_turn(self, *, error: str | None = None) -> None:
        if self._current_turn is None:
            return
        self._current_turn.prompt_tokens = max(
            0, self._latest_cumulative_prompt - self._cumulative_prompt_tokens
        )
        self._current_turn.total_tokens = max(
            0, self._latest_cumulative_total - self._cumulative_total_tokens
        )
        self._current_turn.output_tokens = self._turn_output_tokens or None
        self._current_turn.thoughts_tokens = self._turn_thoughts_tokens or None
        self._cumulative_prompt_tokens = self._latest_cumulative_prompt
        self._cumulative_total_tokens = self._latest_cumulative_total
        self._turn_output_tokens = 0
        self._turn_thoughts_tokens = 0

        self._current_turn.finish(error=error)
        # set(None) rather than a Token-based reset(): this can be called
        # from run()'s own task (the finally block, at call teardown) as
        # well as from _event_loop's task - a Token from .set() in one
        # asyncio Task cannot be .reset() from another (confirmed live:
        # "Token ... was created in a different Context" crashed the
        # teardown path). set() has no such restriction.
        current_turn.set(None)
        self._current_turn = None
        self._saw_partial_output = False
        self._final_text_fallback = ""
        self._output_log_buf = ""

    # ---- helpers ----

    async def _send_json(self, payload: dict) -> None:
        with contextlib.suppress(Exception):
            await self._ws.send_json(payload)
