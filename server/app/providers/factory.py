"""Provider selection - the single switch-point for the STT/TTS swap.

`STT_PROVIDER` / `TTS_PROVIDER` in the environment set the *defaults*, but
callers (the UI, via /ws/call query params) can request a specific
provider per call - `get_stt_provider`/`get_tts_provider` accept an
explicit name for that. `available_*_providers()` reports which vendors
are actually usable right now (i.e. have credentials configured), which
is what powers the provider dropdowns in the browser client and what the
websocket endpoint validates a requested provider against before using it.
"""
from __future__ import annotations

from ..config import settings
from .stt.base import STTProvider
from .tts.base import TTSProvider

STT_PROVIDER_NAMES = ("google", "deepgram")
TTS_PROVIDER_NAMES = ("google", "elevenlabs", "sarvam")


def stt_provider_configured(name: str) -> bool:
    if name == "google":
        return True
    if name == "deepgram":
        return bool(settings.deepgram_api_key)
    return False


def tts_provider_configured(name: str) -> bool:
    if name == "google":
        return True
    if name == "elevenlabs":
        return bool(settings.elevenlabs_api_key and settings.elevenlabs_voice_id)
    if name == "sarvam":
        return bool(settings.sarvam_api_key)
    return False


def available_stt_providers() -> list[str]:
    return [name for name in STT_PROVIDER_NAMES if stt_provider_configured(name)]


def available_tts_providers() -> list[str]:
    return [name for name in TTS_PROVIDER_NAMES if tts_provider_configured(name)]


def get_stt_provider(name: str | None = None) -> STTProvider:
    name = (name or settings.stt_provider).lower()
    if name == "google":
        from .stt.google_stt import GoogleSTTProvider

        return GoogleSTTProvider()
    if name == "deepgram":
        from .stt.deepgram_stt import DeepgramSTTProvider

        return DeepgramSTTProvider(api_key=settings.deepgram_api_key, model=settings.deepgram_model)
    raise ValueError(f"Unknown or unconfigured STT provider: {name!r}")


def get_tts_provider(name: str | None = None) -> TTSProvider:
    name = (name or settings.tts_provider).lower()
    if name == "google":
        from .tts.google_tts import GoogleTTSProvider

        return GoogleTTSProvider()
    if name == "elevenlabs":
        from .tts.elevenlabs_tts import ElevenLabsTTSProvider

        return ElevenLabsTTSProvider(
            api_key=settings.elevenlabs_api_key,
            voice_id=settings.elevenlabs_voice_id,
            model_id=settings.elevenlabs_model_id,
            text_normalization=settings.elevenlabs_text_normalization,
        )
    if name == "sarvam":
        from .tts.sarvam_tts import SarvamTTSProvider

        return SarvamTTSProvider(
            api_key=settings.sarvam_api_key,
            model=settings.sarvam_model,
            speaker=settings.sarvam_speaker,
            language_code=settings.sarvam_language_code,
        )
    raise ValueError(f"Unknown or unconfigured TTS provider: {name!r}")
