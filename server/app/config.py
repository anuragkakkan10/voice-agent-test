"""Central runtime configuration, read from environment variables.

Kept as a plain dataclass so provider/model choice is a one-line env var
change - that's the whole point of the pluggable STT/TTS provider design.
`.env` (see .env.example) is loaded automatically here, at import time,
so `uvicorn app.main:app` picks it up without needing a manual `export`.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# Resolve .env relative to this file (server/.env) rather than relying on
# python-dotenv's cwd-upward search, so `.env` loads correctly no matter
# which directory `uvicorn`/pytest/etc. is invoked from.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    # --- Google Cloud / Vertex AI (used by the ADK agent, and by the "google" STT/TTS providers) ---
    google_cloud_project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT"))
    google_cloud_location: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_LOCATION", "us-central1"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))
    # Small/cheap model used only to pick a filler-phrase category from the
    # transcript (see agent/filler_classifier.py) - deliberately not the
    # main conversational model, since this call sits on the filler latency
    # path and must return fast.
    filler_classifier_model: str = field(
        default_factory=lambda: _env("FILLER_CLASSIFIER_MODEL", "gemini-2.5-flash-lite")
    )

    # --- agent runtime: where the ADK agent itself actually executes ---
    # "wings" runs the ADK Runner in-process (agent/wings_agent.py) -
    # offline dev, no deployed engine required. "agent_engine" calls a
    # Vertex AI Agent Engine instance deployed via terraform/ (see
    # terraform/README.md) instead - the agent runs on Google's managed
    # runtime ("GEAP"), not in this process (agent/agent_engine_client.py).
    # Selected by agent/runtime.py, mirroring the STT_PROVIDER/TTS_PROVIDER
    # selection pattern below.
    agent_runtime: str = field(default_factory=lambda: _env("AGENT_RUNTIME", "agent_engine").lower())
    # Full resource name of the deployed Agent Engine
    # (projects/*/locations/*/reasoningEngines/*), from terraform's
    # `agent_engine_resource_name` output. Required when agent_runtime is
    # "agent_engine".
    agent_engine_resource_name: str = field(
        default_factory=lambda: _env("AGENT_ENGINE_RESOURCE_NAME")
    )

    # --- Wings POC: mock enterprise datastore service URLs (see poc/) ---
    # Only used when agent_runtime="wings". All default to the ports
    # poc/docker-compose.yml publishes on localhost, since this whole
    # datastore layer is meant to run locally (see poc/README.md) even
    # while the voice pipeline itself still talks to real GCP for STT/TTS/
    # Gemini.
    wings_pricing_service_url: str = field(
        default_factory=lambda: _env("WINGS_PRICING_SERVICE_URL", "http://localhost:8101")
    )
    wings_inventory_service_url: str = field(
        default_factory=lambda: _env("WINGS_INVENTORY_SERVICE_URL", "http://localhost:8102")
    )
    wings_customer_service_url: str = field(
        default_factory=lambda: _env("WINGS_CUSTOMER_SERVICE_URL", "http://localhost:8103")
    )
    wings_rag_service_url: str = field(
        default_factory=lambda: _env("WINGS_RAG_SERVICE_URL", "http://localhost:8104")
    )
    # Region passed to inventory lookups - stands in for resolving a shop's
    # region from its customer-context fetch in a fuller implementation.
    wings_default_region: str = field(default_factory=lambda: _env("WINGS_DEFAULT_REGION", "Jakarta"))

    # --- voice pipeline: custom STT/TTS+turn-taking (session.py) vs.
    # in-process Gemini Live API (live_session.py, via ADK's Runner.run_live)
    # ---
    # Per-call override via /ws/call?pipeline=; this just sets the default.
    # "live" needs AGENT_RUNTIME to expose an in-process agent ('wings') -
    # runtime.py's live_runner is None for 'agent_engine'.
    voice_pipeline: str = field(default_factory=lambda: _env("VOICE_PIPELINE", "custom").lower())
    # Must be an actual Live-capable model (implements Gemini's
    # BidiGenerateContent API) - a plain gemini-2.5-flash does not support
    # Runner.run_live(). See agent/wings_agent.py's live_agent.
    live_model: str = field(default_factory=lambda: _env("LIVE_MODEL", "gemini-live-2.5-flash"))
    live_voice_name: str = field(default_factory=lambda: _env("LIVE_VOICE_NAME", "Aoede"))
    # Deliberately separate from google_cloud_location (used by the main
    # agent model / Agent Engine, which expects a real region): on Vertex
    # AI, gemini-live-2.5-flash is the half-cascade Live model (supports
    # TEXT output) but is only served at the "global" endpoint - a
    # *regional* location like "us-central1" apparently routes to the
    # regional native-audio-only deployment instead, which is what
    # produced "1007 ... Text output is not supported for native audio
    # output model." See agent/wings_agent.py's live_agent client_kwargs.
    google_live_location: str = field(default_factory=lambda: _env("GOOGLE_LIVE_LOCATION", "global"))

    # --- provider selection (this is the "plug and play" switch) ---
    stt_provider: str = field(default_factory=lambda: _env("STT_PROVIDER", "google").lower())
    tts_provider: str = field(default_factory=lambda: _env("TTS_PROVIDER", "google").lower())

    # --- audio formats ---
    input_sample_rate: int = field(default_factory=lambda: _env_int("INPUT_SAMPLE_RATE_HZ", 16000))
    output_sample_rate: int = field(default_factory=lambda: _env_int("OUTPUT_SAMPLE_RATE_HZ", 24000))
    language_code: str = field(default_factory=lambda: _env("LANGUAGE_CODE", "en-US"))

    # --- google STT/TTS specifics ---
    google_tts_voice: str = field(default_factory=lambda: _env("GOOGLE_TTS_VOICE", "en-US-Chirp3-HD-Aoede"))
    # Deliberately separate from google_cloud_location (used by Vertex
    # AI/Gemini, which expects a per-zone region like us-central1): Chirp 3
    # streaming recognition is only GA in the "us"/"eu" multi-regions, not
    # per-zone regions - see google_stt.py. Confirmed live: "us-central1"
    # 400s with 'The model "chirp_3" does not exist in the location named
    # "us-central1"'.
    google_stt_location: str = field(default_factory=lambda: _env("GOOGLE_STT_LOCATION", "us"))

    # --- deepgram (3rd party STT plug-in) ---
    deepgram_api_key: str = field(default_factory=lambda: _env("DEEPGRAM_API_KEY"))
    deepgram_model: str = field(default_factory=lambda: _env("DEEPGRAM_MODEL", "nova-3"))

    # --- elevenlabs (3rd party TTS plug-in) ---
    elevenlabs_api_key: str = field(default_factory=lambda: _env("ELEVENLABS_API_KEY"))
    elevenlabs_voice_id: str = field(default_factory=lambda: _env("ELEVENLABS_VOICE_ID"))
    elevenlabs_model_id: str = field(default_factory=lambda: _env("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5"))
    # "auto" | "on" | "off" - see elevenlabs_tts.py. "on" requires an
    # Enterprise plan for eleven_flash_v2_5 (the default model above), so
    # "auto" (let ElevenLabs decide) is the only default safe for all plans.
    elevenlabs_text_normalization: str = field(
        default_factory=lambda: _env("ELEVENLABS_TEXT_NORMALIZATION", "auto")
    )

    # --- sarvam (3rd party TTS plug-in, Indian-language voices) ---
    sarvam_api_key: str = field(default_factory=lambda: _env("SARVAM_API_KEY"))
    # Pinned to bulbul:v3, not made configurable: bulbul:v2 was retired
    # server-side (a live call gets a 400 "Model 'bulbul:v2' has been
    # deprecated"), and v3's speaker names + pace range are different from
    # v2's (see params.py) - exposing a model switch would need two whole
    # sets of ParamSpecs, not worth it for a reference provider.
    sarvam_model: str = field(default_factory=lambda: _env("SARVAM_MODEL", "bulbul:v3"))
    sarvam_speaker: str = field(default_factory=lambda: _env("SARVAM_SPEAKER", "shubh"))
    sarvam_language_code: str = field(default_factory=lambda: _env("SARVAM_LANGUAGE_CODE", "en-IN"))

    # --- turn-taking / interruption tuning ---
    silence_timeout_s: float = field(default_factory=lambda: float(_env("SILENCE_TIMEOUT_S", "0.7")))
    filler_delay_s: float = field(default_factory=lambda: float(_env("FILLER_DELAY_S", "0.4")))
    # Minimum interim-transcript length before speculatively starting the
    # (slow, ~0.5-1.5s) filler classifier mid-utterance - see
    # session.py's _maybe_start_speculative_classify. Too low wastes calls
    # on transcript fragments too short to classify meaningfully; too high
    # gives it too little of a head start before the turn finalizes.
    filler_classify_min_chars: int = field(
        default_factory=lambda: _env_int("FILLER_CLASSIFY_MIN_CHARS", 12)
    )
    # Extra, tightly bounded grace period to let the filler classifier
    # finish *after* filler_delay_s has already elapsed with no real audio
    # yet - a safety net for turns too short to have crossed
    # filler_classify_min_chars while interim; never lets a slow
    # classification call add unbounded latency to a turn that was already
    # going to play a filler anyway.
    filler_classify_grace_s: float = field(
        default_factory=lambda: float(_env("FILLER_CLASSIFY_GRACE_S", "0.2"))
    )
    barge_in_min_chars: int = field(default_factory=lambda: _env_int("BARGE_IN_MIN_CHARS", 4))

    # --- horizontal scaling ---
    # Hard cap on concurrent calls this process will accept. Each call holds
    # open STT/TTS/LLM streams and consumes real memory + upstream provider
    # quota, so unbounded accept() is how one noisy instance falls over and
    # takes the provider quota for every other instance down with it. Size
    # this to the instance and split load across more replicas rather than
    # raising it indefinitely.
    max_concurrent_calls: int = field(default_factory=lambda: _env_int("MAX_CONCURRENT_CALLS", 200))

    # On SIGTERM (rolling deploy / scale-down), how long to wait for
    # in-flight calls to finish on their own before the process exits anyway.
    shutdown_drain_timeout_s: float = field(
        default_factory=lambda: float(_env("SHUTDOWN_DRAIN_TIMEOUT_S", "30"))
    )


settings = Settings()
