"""The voice pipeline itself: STT -> LLM -> text output, full-duplex, with
barge-in interruption. This is the core of the whole project - everything
else (providers, agent, client) exists to support this.

TTS output is disabled: `_respond_to` streams the agent's reply straight to
the client as `agent_text_delta` text frames and never opens a TTS stream.
The `tts_provider`/`tts_provider_name`/`tts_overrides` constructor params
and the TTSProvider plumbing in providers/factory.py + providers/params.py
are left intact and dormant rather than ripped out, same precedent as
filler audio below - both are trivial to re-enable (re-add
`_ensure_tts_stream`/`forward_tts_audio` around the LLM loop in
`_respond_to`) if audio output comes back.

Filler audio (a short phrase played while the LLM/TTS is still working) is
also disabled - see app/audio/filler.py and app/agent/filler_classifier.py,
still intact but currently unused.

Wire protocol with the client, over one WebSocket per call:

Client -> server:
    binary frames  = raw PCM16 mono mic audio chunks (INPUT_SAMPLE_RATE_HZ)
    {"type": "call_end"}  = client hung up
    {"type": "text_input", "text": "..."}  = typed input, an alternative to
        speaking - skips STT/the silence-timeout watchdog entirely and goes
        straight through the same _finalize_turn() path STT's `is_final`
        triggers, so it's indistinguishable from a spoken turn to
        everything downstream (the agent, barge-in, metrics). Voice and
        text can be mixed turn-by-turn within one call.

Server -> client (JSON text frames unless noted):
    {"type": "final_transcript", "text": "..."}
        A user utterance was finalized and is being sent to the agent.
    {"type": "agent_text_delta", "text": "..."}
        Incremental agent reply text - the only form the reply takes now.
    {"type": "interrupt"}
        The user barged in - client must stop showing the in-flight reply.
    {"type": "error", "message": "..."}

Turn-taking relies on the STT provider's own `is_final` flag as the primary
signal (real endpointing, works across vendors), with a silence-timeout
fallback in case a provider is slow to finalize or interim-only. Barge-in
detection reuses the exact same transcript stream: a *finalized*,
long-enough transcript that arrives while the bot is still generating a
reply is treated as an interruption, cancelling the in-flight agent task
and telling the client to stop showing it immediately - interim
(non-final) fragments are deliberately ignored for this, to avoid cutting
the bot off on noise/echo/a false start before the STT has actually
committed to what the user said.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
from typing import Any, Mapping

from fastapi import WebSocket, WebSocketDisconnect

from .agent.runtime import create_call_session, run_agent_turn
from .config import settings
from .metrics import TurnMetrics, current_turn, log_call_ended, log_call_started
from .providers.stt.base import STTProvider, TranscriptEvent
from .providers.tts.base import TTSProvider

logger = logging.getLogger(__name__)

_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


def _split_complete_sentences(buf: str) -> tuple[list[str], str]:
    """Split off complete sentences from a growing text buffer, keeping any
    trailing incomplete fragment for the next call."""
    if not buf:
        return [], buf
    parts = _SENTENCE_END_RE.split(buf)
    if len(parts) == 1:
        return [], buf
    *complete, remainder = parts
    return [p.strip() for p in complete if p.strip()], remainder


class VoiceSession:
    def __init__(
        self,
        ws: WebSocket,
        stt_provider: STTProvider,
        tts_provider: TTSProvider,
        *,
        stt_provider_name: str,
        tts_provider_name: str,
        stt_overrides: Mapping[str, Any] | None = None,
        tts_overrides: Mapping[str, Any] | None = None,
        user_id: str | None = None,
    ) -> None:
        self._ws = ws
        self._tts_provider = tts_provider
        self._stt_provider_name = stt_provider_name
        self._tts_provider_name = tts_provider_name
        # Per-call vendor tuning knobs (voice, model, stability, ...) coming
        # from the client's /providers-driven settings UI - see
        # app/providers/params.py. STT's are applied once here since its
        # stream lives for the whole call. tts_provider/tts_overrides are
        # currently unused (TTS output is disabled - see module docstring)
        # but kept so re-enabling it is a small, localized change.
        self._tts_overrides = tts_overrides
        # A caller-supplied identity (e.g. a shop_id, for an agent that
        # keys real customer data off it - see main.py's ?shop_id= and
        # agent/wings_agent.py) - falls back to a random per-call id for
        # agents with no notion of customer identity (the default
        # product-search example agent).
        self._user_id = user_id or f"user-{uuid.uuid4()}"
        self._session_id = f"call-{uuid.uuid4()}"
        self._stt_stream = stt_provider.start_stream(
            sample_rate=settings.input_sample_rate,
            language=settings.language_code,
            overrides=stt_overrides,
        )

        self._turn_text = ""
        self._silence_task: asyncio.Task | None = None
        self._response_task: asyncio.Task | None = None
        self._bot_speaking = False

        # --- metrics (see app/metrics.py) ---
        self._call_start = time.monotonic()
        self._turn_count = 0
        self._barge_in_count = 0
        self._current_turn: TurnMetrics | None = None

    async def run(self) -> None:
        self._session_id = await create_call_session(self._user_id, self._session_id)
        log_call_started(
            call_id=self._session_id,
            stt_provider=self._stt_provider_name,
            tts_provider=self._tts_provider_name,
        )
        try:
            await asyncio.gather(self._recv_loop(), self._transcript_loop())
        except WebSocketDisconnect:
            pass
        finally:
            await self._teardown()
            log_call_ended(
                call_id=self._session_id,
                duration_s=time.monotonic() - self._call_start,
                turn_count=self._turn_count,
                barge_in_count=self._barge_in_count,
            )

    async def _teardown(self) -> None:
        if self._silence_task:
            self._silence_task.cancel()
        if self._response_task and not self._response_task.done():
            self._response_task.cancel()
        with contextlib.suppress(Exception):
            await self._stt_stream.close()

    # ---- inbound: client audio/control -> STT ----

    async def _recv_loop(self) -> None:
        # On disconnect we must proactively close the STT stream ourselves:
        # `run()` awaits this loop and `_transcript_loop` together, and
        # `_transcript_loop` only returns once the STT stream closes - so
        # without this, a client hangup would deadlock `run()` forever.
        while True:
            message = await self._ws.receive()
            if message["type"] == "websocket.disconnect":
                await self._stt_stream.close()
                return
            data = message.get("bytes")
            if data is not None:
                await self._stt_stream.send_audio(data)
                continue
            text = message.get("text")
            if text:
                await self._handle_client_json(text)

    async def _handle_client_json(self, raw: str) -> None:
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        msg_type = msg.get("type")
        if msg_type == "call_end":
            await self._stt_stream.close()
        elif msg_type == "text_input":
            text = msg.get("text")
            if text:
                await self._handle_text_input(text)

    # ---- typed text input -> same finalize path STT's is_final triggers ----

    async def _handle_text_input(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # Same barge-in gate as a finalized STT transcript (evt.is_final in
        # _handle_transcript below) - typed input while the bot is replying
        # is just as much an interruption as speaking over it.
        if self._bot_speaking and len(text) >= settings.barge_in_min_chars:
            await self._interrupt()
        if self._silence_task:
            self._silence_task.cancel()
            self._silence_task = None
        self._turn_text = text
        await self._finalize_turn(reason="text_input")

    # ---- STT transcript events -> turn-taking + barge-in ----

    async def _transcript_loop(self) -> None:
        async for evt in self._stt_stream.events():
            await self._handle_transcript(evt)

    async def _handle_transcript(self, evt: TranscriptEvent) -> None:
        text = evt.text.strip()
        if not text:
            return

        # Gated on is_final, not any interim fragment: reacting to partial,
        # still-forming transcripts risked barging in on noise/echo/false
        # starts. Waiting for the STT to actually finalize the utterance
        # trades a bit of responsiveness for not cutting the bot off on
        # something the user didn't really say.
        if evt.is_final and self._bot_speaking and len(text) >= settings.barge_in_min_chars:
            await self._interrupt()

        self._turn_text = text
        self._arm_silence_timeout()

        if evt.is_final:
            await self._finalize_turn(reason="is_final")

    def _arm_silence_timeout(self) -> None:
        if self._silence_task:
            self._silence_task.cancel()
        self._silence_task = asyncio.create_task(self._silence_watchdog())

    async def _silence_watchdog(self) -> None:
        try:
            await asyncio.sleep(settings.silence_timeout_s)
            await self._finalize_turn(reason="silence_timeout")
        except asyncio.CancelledError:
            pass

    async def _finalize_turn(self, *, reason: str) -> None:
        text, self._turn_text = self._turn_text.strip(), ""
        if not text:
            return
        await self._send_json({"type": "final_transcript", "text": text})
        self._turn_count += 1
        turn = TurnMetrics(
            call_id=self._session_id,
            turn_index=self._turn_count,
            stt_provider=self._stt_provider_name,
            tts_provider=self._tts_provider_name,
            finalized_by=reason,
            user_text_len=len(text),
        )
        self._current_turn = turn
        self._response_task = asyncio.create_task(self._respond_to(text, turn))

    async def _interrupt(self) -> None:
        if self._response_task and not self._response_task.done():
            if self._current_turn:
                self._current_turn.mark_barge_in()
            self._barge_in_count += 1
            self._response_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._response_task
        self._bot_speaking = False
        await self._send_json({"type": "interrupt"})

    # ---- LLM -> client text ----
    # Filler audio while waiting on this is temporarily disabled - see the
    # module docstring.

    async def _respond_to(self, user_text: str, turn: TurnMetrics) -> None:
        self._bot_speaking = True
        # Scopes this turn's TurnMetrics to the current asyncio context for
        # the duration of the turn, so an agent's tool implementations can
        # report their own latency into it (see metrics.record_tool_call)
        # without run_agent_turn's signature needing to carry it.
        turn_token = current_turn.set(turn)
        try:
            async for delta in run_agent_turn(self._user_id, self._session_id, user_text):
                turn.mark_first_llm_token()
                turn.reply_text_len += len(delta)
                await self._send_json({"type": "agent_text_delta", "text": delta})
            turn.mark_llm_done()
            turn.finish()
        except asyncio.CancelledError:
            turn.finish(error="barged_in" if turn.barged_in else "cancelled")
            raise
        except Exception as exc:
            logger.exception("Error while generating agent response")
            await self._send_json({"type": "error", "message": "Something went wrong generating a response."})
            turn.finish(error=str(exc))
        finally:
            current_turn.reset(turn_token)
            self._bot_speaking = False
            self._response_task = None

    # ---- helpers ----

    async def _send_json(self, payload: dict) -> None:
        with contextlib.suppress(Exception):
            await self._ws.send_json(payload)
