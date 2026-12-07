from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .agent.runtime import live_runner
from .config import settings
from .live_session import LiveVoiceSession
from .providers.factory import (
    available_stt_providers,
    available_tts_providers,
    get_stt_provider,
    get_tts_provider,
)
from .providers.params import STT_PARAM_SPECS, TTS_PARAM_SPECS, resolve_overrides
from .providers.stt.base import STTProvider
from .providers.tts.base import TTSProvider
from .session import VoiceSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLIENT_DIR = Path(__file__).resolve().parent.parent.parent / "client"

app = FastAPI(title="Voice Commerce Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Provider instances are constructed once per name and reused across calls -
# providers are stateless factories (each call gets its own STTStream /
# TTSStream), so caching by name is both simpler and cheaper than
# constructing new vendor clients every time a call picks a provider.
_stt_providers: dict[str, STTProvider] = {}
_tts_providers: dict[str, TTSProvider] = {}

# Every active call holds open STT/TTS/LLM streams and consumes real memory
# and upstream provider quota. Capping concurrency and refusing new calls
# past that cap (instead of accepting unboundedly and degrading everyone,
# or crashing) is what keeps one hot instance from taking the whole
# provider quota down with it - see settings.max_concurrent_calls.
_active_calls = 0
_shutting_down = False


def _cached_stt_provider(name: str) -> STTProvider:
    if name not in _stt_providers:
        _stt_providers[name] = get_stt_provider(name)
    return _stt_providers[name]


def _cached_tts_provider(name: str) -> TTSProvider:
    if name not in _tts_providers:
        _tts_providers[name] = get_tts_provider(name)
    return _tts_providers[name]


@app.on_event("shutdown")
async def _drain_active_calls() -> None:
    """On SIGTERM (rolling deploy / scale-down), stop accepting new calls
    immediately but give in-flight ones a chance to finish on their own
    before the process exits - otherwise every call on this instance gets
    hard-dropped mid-sentence on every routine deploy."""
    global _shutting_down
    _shutting_down = True
    loop = asyncio.get_event_loop()
    deadline = loop.time() + settings.shutdown_drain_timeout_s
    while _active_calls > 0 and loop.time() < deadline:
        await asyncio.sleep(0.5)
    if _active_calls:
        logger.warning(
            "Shutting down with %d call(s) still active after %.0fs drain timeout",
            _active_calls, settings.shutdown_drain_timeout_s,
        )


@app.get("/healthz")
async def healthz() -> dict:
    return {
        "status": "ok" if not _shutting_down else "draining",
        "stt_provider": settings.stt_provider,
        "tts_provider": settings.tts_provider,
        "active_calls": _active_calls,
        "max_concurrent_calls": settings.max_concurrent_calls,
    }


@app.get("/providers")
async def providers() -> dict:
    """Powers the pipeline selector and the STT/TTS dropdowns (and their
    per-provider settings panel) in the browser client - only ever lists
    vendors/pipelines that are actually usable on this server. `params` is
    the declarative ParamSpec list per provider (app/providers/params.py)
    the client uses to render matching controls without any
    provider-specific UI code."""
    return {
        "pipeline": {
            # "live" needs an in-process agent (AGENT_RUNTIME=wings) - see
            # /ws/call's own check below and agent/runtime.py's live_runner.
            "available": ["custom"] + (["live"] if live_runner is not None else []),
            "default": settings.voice_pipeline,
        },
        "stt": {
            "available": available_stt_providers(),
            "default": settings.stt_provider,
            "params": {name: [p.to_json() for p in specs] for name, specs in STT_PARAM_SPECS.items()},
        },
        "tts": {
            "available": available_tts_providers(),
            "default": settings.tts_provider,
            "params": {name: [p.to_json() for p in specs] for name, specs in TTS_PARAM_SPECS.items()},
        },
    }


async def _reject(ws: WebSocket, message: str, *, code: int = 1008) -> None:
    """Accept then immediately close with an error - a WebSocket must be
    accepted before it can send a close reason as a JSON frame the client
    can actually read, rather than a bare protocol-level close."""
    await ws.accept()
    await ws.send_json({"type": "error", "message": message})
    await ws.close(code=code)


async def _run_call(ws: WebSocket, session_factory, description: str) -> None:
    global _active_calls
    await ws.accept()
    _active_calls += 1
    logger.info("Call connected (%s, active=%d)", description, _active_calls)
    try:
        await session_factory().run()
    finally:
        _active_calls -= 1
        logger.info("Call ended (active=%d)", _active_calls)


@app.websocket("/ws/call")
async def call_endpoint(ws: WebSocket) -> None:
    # Checked first, before any provider work: a full instance should
    # refuse instantly, not spend cycles validating providers for a call
    # it's about to reject anyway.
    if _shutting_down or _active_calls >= settings.max_concurrent_calls:
        await _reject(ws, "Server is at capacity, please retry shortly.", code=1013)  # 1013 = Try Again Later
        return

    # Which pipeline drives this call - session.py's custom STT/TTS+turn-
    # taking pipeline, or live_session.py's Gemini Live API pipeline. Per-
    # call, like stt/tts below, so both can be A/B'd from one running
    # server without a restart - see config.py's VOICE_PIPELINE for the
    # server-wide default.
    pipeline = (ws.query_params.get("pipeline") or settings.voice_pipeline).lower()
    if pipeline not in ("custom", "live"):
        await _reject(ws, f"Unknown pipeline {pipeline!r} - expected 'custom' or 'live'.")
        return
    if pipeline == "live" and live_runner is None:
        await _reject(
            ws,
            "pipeline=live needs an in-process agent (AGENT_RUNTIME=wings) - "
            "it isn't available under AGENT_RUNTIME=agent_engine.",
        )
        return

    # Only meaningful for an agent that keys real data off caller identity
    # (see agent/wings_agent.py) - None otherwise, which both session
    # classes fall back to a random per-call id for.
    shop_id = ws.query_params.get("shop_id") or None

    if pipeline == "live":
        await _run_call(ws, lambda: LiveVoiceSession(ws, user_id=shop_id), "pipeline=live")
        return

    stt_name = (ws.query_params.get("stt") or settings.stt_provider).lower()
    tts_name = (ws.query_params.get("tts") or settings.tts_provider).lower()

    if stt_name not in available_stt_providers() or tts_name not in available_tts_providers():
        await _reject(ws, f"Requested provider not available (stt={stt_name!r}, tts={tts_name!r}).")
        return

    stt_provider = _cached_stt_provider(stt_name)
    tts_provider = _cached_tts_provider(tts_name)

    # `stt_<key>`/`tts_<key>` query params, coerced/validated against
    # the selected provider's ParamSpecs - see providers/params.py.
    stt_overrides = resolve_overrides(STT_PARAM_SPECS.get(stt_name, []), ws.query_params, "stt")
    tts_overrides = resolve_overrides(TTS_PARAM_SPECS.get(tts_name, []), ws.query_params, "tts")

    await _run_call(
        ws,
        lambda: VoiceSession(
            ws,
            stt_provider,
            tts_provider,
            stt_provider_name=stt_name,
            tts_provider_name=tts_name,
            stt_overrides=stt_overrides,
            tts_overrides=tts_overrides,
            user_id=shop_id,
        ),
        f"stt={stt_name}, tts={tts_name}",
    )


if CLIENT_DIR.exists():
    app.mount("/", StaticFiles(directory=str(CLIENT_DIR), html=True), name="client")
