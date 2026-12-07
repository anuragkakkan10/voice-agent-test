"""Declarative per-provider tuning knobs.

Each STT/TTS provider can expose a handful of vendor-specific parameters
(recognition model, voice, stability, ...) that make sense to let a caller
pick per call rather than bake into one server-wide `.env` value. Rather
than hand-writing a form per provider on the client and a parsing branch
per provider on the server, both sides work off the same declarative
`ParamSpec` list: `GET /providers` serializes it so the client can render
matching controls, and `resolve_overrides` applies the exact same specs to
validate/coerce whatever the client sent back as `stt_<key>`/`tts_<key>`
query params on `/ws/call`.

Providers never see raw, untrusted query strings - by the time a provider's
`start_stream(overrides=...)` runs, every value has already been coerced to
its declared type and clamped/validated against its declared options or
range, so an invalid or missing value silently and safely becomes that
param's `default` instead of reaching a vendor API as garbage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

Kind = Literal["select", "range", "toggle"]


@dataclass(frozen=True)
class ParamSpec:
    key: str  # becomes the `stt_<key>` / `tts_<key>` query param name
    label: str
    kind: Kind
    default: str  # always a string - the wire format query params arrive in
    options: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (value, label), "select" only
    min: float | None = None  # "range" only
    max: float | None = None  # "range" only
    step: float | None = None  # "range" only

    def to_json(self) -> dict:
        out: dict = {"key": self.key, "label": self.label, "kind": self.kind, "default": self.default}
        if self.kind == "select":
            out["options"] = [{"value": v, "label": l} for v, l in self.options]
        elif self.kind == "range":
            out["min"] = self.min
            out["max"] = self.max
            out["step"] = self.step
        return out

    def coerce(self, raw: str | None) -> Any:
        if self.kind == "toggle":
            return (raw if raw is not None else self.default).lower() in ("1", "true", "on", "yes")
        if self.kind == "range":
            try:
                value = float(raw) if raw is not None else float(self.default)
            except ValueError:
                value = float(self.default)
            if self.min is not None:
                value = max(self.min, value)
            if self.max is not None:
                value = min(self.max, value)
            return value
        if self.kind == "select":
            allowed = {v for v, _ in self.options}
            return raw if raw in allowed else self.default
        return raw if raw is not None else self.default


def resolve_overrides(specs: list[ParamSpec], query_params: Mapping[str, str], prefix: str) -> dict[str, Any]:
    """Pull `{prefix}_{spec.key}` out of `query_params` for every spec,
    coerced/validated/defaulted per its ParamSpec - safe to hand straight to
    a provider's `start_stream(overrides=...)`."""
    return {spec.key: spec.coerce(query_params.get(f"{prefix}_{spec.key}")) for spec in specs}


# --- STT ---

STT_PARAM_SPECS: dict[str, list[ParamSpec]] = {
    "google": [
        ParamSpec(
            "model", "Recognition model", "select", default="chirp_3",
            options=(
                ("chirp_3", "Chirp 3"),
                ("chirp_2", "Chirp 2"),
                ("long", "Long"),
                ("short", "Short"),
                ("telephony", "Telephony"),
            ),
        ),
        ParamSpec(
            "language", "Language", "select", default="en-US",
            options=(
                ("en-US", "English (US)"), ("en-GB", "English (UK)"), ("en-IN", "English (India)"),
                ("es-US", "Spanish (US)"), ("fr-FR", "French"), ("de-DE", "German"), ("hi-IN", "Hindi"),
                # Preview status on Chirp 3 (not GA) - streaming is supported,
                # but expect lower accuracy than the GA languages above.
                ("id-ID", "Indonesian"), ("ms-MY", "Malay"),
            ),
        ),
        ParamSpec("punctuation", "Automatic punctuation", "toggle", default="true"),
    ],
    "deepgram": [
        ParamSpec(
            "model", "Recognition model", "select", default="nova-3",
            options=(("nova-3", "Nova 3"), ("nova-2", "Nova 2"), ("enhanced", "Enhanced"), ("base", "Base")),
        ),
        ParamSpec(
            "language", "Language", "select", default="en-US",
            options=(
                ("en-US", "English (US)"), ("en-GB", "English (UK)"), ("en-IN", "English (India)"),
                ("es", "Spanish"), ("fr", "French"), ("de", "German"), ("hi", "Hindi"),
                ("id", "Indonesian"),
                # No Malay in Nova-3's published language list - omitted
                # rather than added as a guess; add "ms" here once Deepgram
                # confirms support.
            ),
        ),
        ParamSpec("smart_format", "Smart formatting", "toggle", default="false"),
        ParamSpec("endpointing_ms", "Endpointing (ms)", "range", default="300", min=100, max=2000, step=100),
    ],
}

# --- TTS ---

TTS_PARAM_SPECS: dict[str, list[ParamSpec]] = {
    "google": [
        ParamSpec(
            "voice_name", "Voice", "select", default="Aoede",
            options=(
                ("Aoede", "Aoede (female)"), ("Kore", "Kore (female)"), ("Leda", "Leda (female)"),
                ("Zephyr", "Zephyr (female)"), ("Puck", "Puck (male)"), ("Charon", "Charon (male)"),
                ("Fenrir", "Fenrir (male)"), ("Orus", "Orus (male)"),
            ),
        ),
    ],
    "elevenlabs": [
        ParamSpec("stability", "Stability", "range", default="0.5", min=0.0, max=1.0, step=0.05),
        ParamSpec("similarity_boost", "Similarity boost", "range", default="0.8", min=0.0, max=1.0, step=0.05),
        ParamSpec("speed", "Speed", "range", default="1.0", min=0.7, max=1.2, step=0.05),
        ParamSpec(
            "text_normalization", "Text normalization", "select", default="auto",
            options=(("auto", "Auto"), ("on", "On"), ("off", "Off")),
        ),
    ],
    "sarvam": [
        # bulbul:v3 speaker names - a curated subset of the ~39 Sarvam
        # offers, not the full list, same spirit as the Google voice list
        # above. bulbul:v2 had an entirely different (shorter) speaker list;
        # since the provider is pinned to v3 (bulbul:v2 was retired
        # server-side - see sarvam_tts.py), only v3 names are valid here.
        ParamSpec(
            "speaker", "Speaker", "select", default="shubh",
            options=(
                ("shubh", "Shubh (male)"), ("aditya", "Aditya (male)"), ("rahul", "Rahul (male)"),
                ("kabir", "Kabir (male)"), ("anand", "Anand (male)"),
                ("ritu", "Ritu (female)"), ("priya", "Priya (female)"), ("neha", "Neha (female)"),
                ("kavya", "Kavya (female)"), ("shreya", "Shreya (female)"),
            ),
        ),
        ParamSpec(
            "language_code", "Language", "select", default="en-IN",
            options=(
                ("en-IN", "English (India)"), ("hi-IN", "Hindi"), ("bn-IN", "Bengali"),
                ("ta-IN", "Tamil"), ("te-IN", "Telugu"), ("kn-IN", "Kannada"), ("ml-IN", "Malayalam"),
                ("mr-IN", "Marathi"), ("gu-IN", "Gujarati"), ("pa-IN", "Punjabi"), ("od-IN", "Odia"),
            ),
        ),
        # bulbul:v3's pace range (0.5-2.0) is narrower than v2's (0.3-3.0);
        # v3 has no pitch/loudness knobs at all, so those ParamSpecs were
        # removed rather than kept as controls that would silently do nothing.
        ParamSpec("pace", "Pace", "range", default="1.0", min=0.5, max=2.0, step=0.1),
    ],
}
