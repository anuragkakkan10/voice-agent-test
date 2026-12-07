# Architecture

This document is the deep dive: the full system diagram, the turn-by-turn
mechanics of the voice pipeline, the wire protocol, and how the two
Terraform-managed deployments fit together. For setup/run instructions and
a quick overview, see [`README.md`](README.md).

## System diagram

```mermaid
flowchart LR
    subgraph Browser["Browser — client/app.js"]
        MIC["Mic in<br/>PCM16 mono · 16 kHz"]
        SPK["Speaker out<br/>PCM16 mono · 24 kHz"]
    end

    subgraph Server["FastAPI process — app/session.py (one VoiceSession per call)"]
        GATE["Admission gate<br/>active_calls &lt; MAX_CONCURRENT_CALLS"]
        STT["STT stream<br/>STT_PROVIDER: google · deepgram"]
        TURN["Turn-taking &amp; barge-in<br/>is_final decides both end-of-turn and interruption"]
        TTS["TTS stream<br/>TTS_PROVIDER: google · elevenlabs · sarvam"]
    end

    subgraph Seam["Agent runtime seam — app/agent/runtime.py"]
        ENGINE["agent_engine — default<br/>Vertex AI client, RPC"]
        WINGS["wings<br/>ADK Runner, in-process"]
    end

    subgraph Cloud["Google Cloud — Vertex AI"]
        GEMINI["Gemini 2.5 Flash<br/>via Vertex AI"]
        GEAP["Agent Engine — GEAP<br/>terraform-deployed · min 1 / max 3<br/>runs whatever ADK agent was last deployed<br/>(currently predates wings_agent.py - see agent_engine_client.py)"]
    end

    subgraph Wings["Mock enterprise datastores — poc/"]
        WTOOLS["6 tools — app/agent/wings_tools.py<br/>product search · pricing · stock ·<br/>product-knowledge search · add_to_order ·<br/>record_upsell_response"]
        PRICING["pricing-service :8101"]
        INVENTORY["inventory-service :8102"]
        CUSTOMER["customer-service :8103"]
        RAG["rag-service :8104"]
    end

    GATE -->|"admits call"| STT
    MIC -->|"binary PCM frames"| STT
    STT -->|"TranscriptEvent(text, is_final)"| TURN
    TURN -->|"user_text"| ENGINE
    TURN -->|"user_text"| WINGS
    ENGINE -->|"async_stream_query (RPC)"| GEAP
    WINGS -->|"in-process call"| GEMINI
    GEMINI -->|"tool calls"| WTOOLS
    WTOOLS -->|"HTTP"| PRICING
    WTOOLS -->|"HTTP"| INVENTORY
    WTOOLS -->|"HTTP"| CUSTOMER
    WTOOLS -->|"HTTP"| RAG
    ENGINE -.->|"agent_text_delta stream"| TTS
    WINGS -.->|"agent_text_delta stream"| TTS
    TTS -->|"audio_start → PCM chunks → audio_end"| SPK
    TURN -.->|"cancels in-flight response"| TTS
    TURN -.->|"interrupt message → flush queue"| SPK
```

**Reading the arrows:** solid lines are the two data paths — speech going
in (mic → STT → turn-taking → agent) and the reply coming back out (agent
→ TTS → speaker). Dashed lines are control signals: the agent's streamed
text feeding TTS, and the barge-in path that cancels the in-flight
response and tells the client to flush.

**Reading the boxes:** `STT_PROVIDER`/`TTS_PROVIDER` and `AGENT_RUNTIME`
are the three places this system is designed to be swapped without
touching the pipeline logic around them — see
[Provider abstraction](#provider-abstraction) and
[Agent runtime: Agent Engine vs. Wings](#agent-runtime-agent_engine-vs-wings)
below. (There's also a separate `live_session.py` pipeline driving Gemini's
Live API directly, selected per-call via `/ws/call?pipeline=live` - not
pictured here since it replaces the STT/turn-taking/TTS boxes entirely
rather than plugging into this seam; see that file's module docstring.)

## One call, end to end

1. Client presses the mic button and opens one WebSocket, `/ws/call`
   (`app/main.py`). Before anything else, the server checks it isn't
   shutting down or already at `MAX_CONCURRENT_CALLS` — a full instance
   rejects in a few lines, before touching any provider (`main.py:120-129`).
2. `?stt=`/`?tts=` query params (or the `STT_PROVIDER`/`TTS_PROVIDER` env
   defaults) pick a provider; an unconfigured/unknown name gets a clean
   `{"type": "error"}` + close instead of a crash (`main.py:131-143`).
3. The socket is accepted, the concurrency counter increments, and a
   `VoiceSession` is constructed (`session.py`). Its constructor opens the
   STT stream for the whole call up front — STT overrides are applied
   once, here; TTS overrides are stashed and re-applied per turn, since a
   fresh `TTSStream` starts on every response.
4. `session.run()` first calls `create_call_session()`
   (`app/agent/runtime.py`) to get a session id from whichever agent
   backend is active — a Vertex AI Agent Engine session by default, or an
   ADK `SessionService` if running `local` — then runs the receive loop
   and the transcript loop concurrently for the rest of the call
   (`asyncio.gather(self._recv_loop(), self._transcript_loop())`).
5. The client streams raw PCM16 mic audio continuously for the whole
   call — not push-to-talk per turn — which is what makes barge-in
   possible: the mic never stops listening, even while the bot is
   speaking.
6. Each STT transcript event updates the current turn's text and
   (re)arms a silence watchdog. The turn finalizes — is sent to the
   agent — the moment the STT provider sets `is_final`, with the silence
   watchdog (`SILENCE_TIMEOUT_S`, default 0.7s) as a fallback for a
   provider that's slow to finalize.
7. The finalized text goes to `run_agent_turn()`, which streams back
   plain-text deltas regardless of which runtime is behind it. Deltas are
   split on sentence boundaries and fed into the TTS stream incrementally,
   so the bot can start speaking sentence 1 before the LLM has finished
   generating sentence 3.
8. TTS audio chunks stream back to the client between `audio_start`/
   `audio_end` frames. The client paces playback to real audio duration
   (see `client/app.js`'s `nextPlayTime` scheduling) — it does not simply
   play chunks as fast as they arrive.
9. **Barge-in** (see the sequence diagram below) can cancel step 7/8 at
   any point while the bot is speaking, cutting off both the LLM
   generation and the TTS stream and telling the client to flush.
10. On disconnect, `_recv_loop` closes the STT stream, which ends the
    transcript loop and lets `run()` return; `_teardown()` cancels any
    pending timers/tasks, and a `call_ended` metrics line is emitted with
    the call's duration, turn count, and barge-in count.

## Turn-taking & barge-in, over time

Both mechanisms are driven off the same STT transcript stream — there is
no separate voice-activity detector.

```mermaid
sequenceDiagram
    participant U as Caller (mic)
    participant STT as STT stream
    participant T as session.py — turn-taking
    participant A as Agent runtime
    participant TTS as TTS stream
    participant C as Client (speaker)

    U->>STT: continuous PCM audio
    STT-->>T: interim transcript(s)
    STT-->>T: final transcript (is_final=true)
    T->>A: run_agent_turn(user_text)
    Note over T: bot_speaking = true
    A-->>TTS: agent_text_delta, sentence by sentence
    TTS-->>C: audio_start, then PCM chunks

    U->>STT: caller talks over the bot
    STT-->>T: final transcript, len >= BARGE_IN_MIN_CHARS
    T->>A: cancel in-flight response task
    T->>TTS: abort()
    T-->>C: {"type":"interrupt"} — flush queued audio now
    Note over T: bot_speaking = false
```

- **End-of-turn** is gated on the STT provider's own `is_final` flag —
  real endpointing, consistent across vendors — with the silence timeout
  purely as a fallback for a provider that never finalizes.
- **Barge-in is gated on `is_final` too**, not on interim fragments: a
  *finalized* transcript of at least `BARGE_IN_MIN_CHARS` characters
  (default 4) arriving while `bot_speaking` is true is what triggers
  `_interrupt()`. Reacting to a still-forming interim fragment risked
  cutting the bot off on noise, echo, or a false start the STT hadn't
  actually committed to yet.
- **`bot_speaking` doesn't clear the instant the server finishes
  streaming bytes.** A TTS provider can stream far faster than real-time
  (confirmed on Google and ElevenLabs), so the server tracks how much
  audio it's sent (`total_audio_s`, from PCM byte count) against how long
  it's actually been playing, and stays "speaking" for whatever playback
  time is still left client-side, plus a 0.3s scheduling buffer. Without
  this, a caller talking over audio that's still audibly playing on the
  client could silently fail to interrupt.
- `_interrupt()` cancels the in-flight response task, calls
  `tts_stream.abort()` (a hard stop, distinct from the graceful `close()`
  used at the end of a normal turn), and sends `{"type": "interrupt"}` —
  the client's cue to flush whatever's still queued.

### Filler audio: built, but currently dormant

`app/audio/filler.py` (pre-rendered filler phrases, grouped by category)
and `app/agent/filler_classifier.py` (a fast raw-Gemini call to pick a
category from the transcript) are fully implemented and unused —
`session.py` never invokes them today, and the client's `kind: "filler"`
handling (`client/app.js`) is correspondingly dormant. Revisit both
together before re-enabling; nothing needs to change on the wire protocol
to bring it back.

## Wire protocol (`/ws/call`)

One WebSocket per call.

**Client → server:**
| Frame | Payload |
|---|---|
| binary | raw PCM16 mono mic audio, `INPUT_SAMPLE_RATE_HZ` |
| json | `{"type": "call_end"}` — client hung up |

**Server → client:**
| Frame | Payload |
|---|---|
| json | `{"type": "final_transcript", "text": "..."}` |
| json | `{"type": "agent_text_delta", "text": "..."}` — for live captioning |
| json + binary | `{"type": "audio_start", "kind": "response", "sample_rate": N}`, then one or more binary PCM16 frames, then `{"type": "audio_end", "kind": "response"}` (`kind: "filler"` is defined but not currently emitted — see above) |
| json | `{"type": "interrupt"}` — client must stop/flush all queued audio now |
| json | `{"type": "error", "message": "..."}` |

## Provider abstraction

STT and TTS each sit behind a two-method interface
(`app/providers/stt/base.py`, `app/providers/tts/base.py`) — the pipeline
and the agent never import a vendor SDK directly:

- `STTProvider`/`TTSProvider`: a factory whose `start_stream(...)` returns
  a fresh stream for one call (STT) or one response turn (TTS).
- `STTStream`: `send_audio(bytes)` in, an async `events()` iterator of
  `TranscriptEvent`s out.
- `TTSStream`: `send_text(str)` in, an async `audio_chunks()` iterator of
  PCM16 bytes out, plus `close()` (graceful flush, end of a normal turn)
  and `abort()` (hard stop, used on barge-in).

`app/providers/factory.py` is the single switch-point: `STT_PROVIDER`/
`TTS_PROVIDER` set the defaults, `available_*_providers()` reports which
vendors actually have credentials configured (what `GET /providers`
exposes to the browser client's dropdowns), and provider instances are
constructed once per name and cached — they're stateless factories, so
there's no reason to rebuild a vendor client on every call.

| Kind | Provider | Configured via | Notes |
|---|---|---|---|
| STT | `google` (default) | — | Google Cloud Speech-to-Text, streaming |
| STT | `deepgram` | `DEEPGRAM_API_KEY` | model: `nova-3` |
| TTS | `google` (default) | — | voice: `en-US-Chirp3-HD-Aoede` |
| TTS | `elevenlabs` | `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` | model: `eleven_flash_v2_5` |
| TTS | `sarvam` | `SARVAM_API_KEY` | `bulbul:v3` · Indian-language voices |

**Per-provider tuning knobs** (recognition model, voice, stability, pace,
...) are declared once, per provider, as a list of `ParamSpec`s in
`app/providers/params.py` — not hand-written as a form per provider on the
client and a parsing branch per provider on the server. `GET /providers`
serializes that list so the browser client can render matching controls
with no provider-specific UI code; `resolve_overrides` applies the exact
same specs server-side to validate and coerce whatever the client sent
back as `stt_<key>`/`tts_<key>` query params — an invalid or missing value
silently falls back to that param's default rather than ever reaching a
vendor API as unvalidated input.

## Agent runtime: agent_engine vs. Wings

`app/agent/runtime.py` conditionally imports one of two implementations
of the same two-function seam (`create_call_session`, `run_agent_turn`)
based on `AGENT_RUNTIME` — `session.py` never knows which one it's
talking to, and only the selected one is ever imported (so `wings` never
needs `agent_engine_client.py`'s `vertexai` client setup, and vice versa).

| | `wings` | `agent_engine` (default) |
|---|---|---|
| Runs | ADK `Runner` in this process (`agent/wings_agent.py`) | Vertex AI Agent Engine — Google's managed runtime, marketed as the Gemini Enterprise Agent Platform (GEAP) |
| Reached via | direct in-process call | `agent_engine_client.py`'s `async_stream_query`/`async_create_session` RPCs |
| Session storage | `InMemorySessionService` only — a POC exercising conversation shape and latency, not built for multi-instance production | the engine's own TTL-managed session store — authoritative; the id `session.py` guessed is discarded in favor of it |
| Streaming | true progressive text deltas (`StreamingMode.SSE`) | currently returns each turn as **one final, non-partial event** — confirmed against a real deployed instance. `agent_engine_client.py`'s "no partials seen" fallback still works, but first real TTS audio can't start until the whole reply is ready |
| Best for | offline dev, evaluating conversation quality/tool-call latency against mock enterprise data | production, many replicas behind a load balancer |

**What actually runs for `wings`:** `agent/wings_agent.py`'s `root_agent` -
its own system prompt (an `InstructionProvider`, rendering the calling
shop's profile and this call's running upsell-guardrail counters into
context every turn) and six tools (`agent/wings_tools.py`): product
search, pricing, stock, product-knowledge search, order-building, and
upsell-response tracking. Each tool is one HTTP call to a mock enterprise
service in [`poc/`](poc/README.md) (pricing, inventory, customer, and a
small RAG service over product spec sheets, all seeded with synthetic
data). `create_call_session` prefetches the calling shop's customer
context once, up front — keyed by the `?shop_id=` query param on
`/ws/call`, threaded through by `session.py` — so the first turn already
has it instead of spending a mid-call round trip. Every tool call is
timed and attached to that turn's structured metrics line
(`app/metrics.py`), which is what makes it possible to confirm from the
logs whether Gemini actually batched independent tool calls into one
parallel round. `wings_agent.py` also defines `live_agent`/`live_runner` -
the same tools/instruction pointed at a Live-capable model instead
(`gemini-live-2.5-flash-native-audio` here), used by `live_session.py`'s
`pipeline=live` and `evals/`'s `--target live`.

**What actually runs on GEAP:** `agent_engine.tf` deploys an `AdkApp`
wrapping an ADK `Agent` (a bare `Agent` doesn't itself implement `query`/
`stream_query`/`async_stream_query` - confirmed by a real failed deploy:
`"Class LlmAgent is missing all methods..."` - `AdkApp` is the wrapper
that provides them), packaged into a tarball via Terraform's
`source_code_spec`; nothing else in this repo runs there — not the
FastAPI server, not STT/TTS, not the browser client. GEAP only ever sees
plain text in and streams plain text out. **This deployment currently
predates `wings_agent.py`** - the terraform entrypoint still points at an
earlier example agent that has since been removed from this repo (see
`agent_engine_client.py`'s module docstring). Re-running `terraform
apply` to redeploy will fail until either the entrypoint is repointed at
a `wings_agent.py` that defines its own `agent_engine_app` (it doesn't
yet), or this runtime path is retired. `AGENT_RUNTIME=wings` is
unaffected either way - it never touches GEAP.

## Deployment

Two independent pieces, both provisioned from `terraform/` (see
[`terraform/README.md`](terraform/README.md) for full detail):

```mermaid
flowchart TB
    subgraph CR["Cloud Run — cloud_run.tf"]
        SVC["voice-agent-server<br/>timeout 3600s · cpu_idle=false<br/>min 1 / max 3 instances"]
    end
    subgraph AE["Vertex AI Agent Engine — agent_engine.tf"]
        ENG["Reasoning Engine<br/>min 1 / max 3 instances"]
    end
    DEV["terraform apply"] --> CR
    DEV --> AE
    SVC -->|"async_stream_query / async_create_session"| ENG
    SVC -->|"Speech-to-Text streaming<br/>roles/speech.client"| STT_API["Cloud Speech-to-Text"]
```

- **`agent_engine.tf`** provisions the Reasoning Engine instance described
  above, plus a dedicated runtime service account
  (`voice-agent-engine-runtime`, `roles/aiplatform.user`).
- **`cloud_run.tf`** builds `server/` (the FastAPI app + the browser
  client it serves) into a container — via an idempotent
  content-hash-tagged Cloud Build step, since Terraform's Cloud Run
  resource needs a pre-built image, not a source directory — and deploys
  it with `timeout = "3600s"` (a call is one long-lived WebSocket, not a
  quick request; this is Cloud Run's max), `cpu_idle = false` (the app
  keeps persistent gRPC channels for STT/TTS shared *across* calls, which
  needs always-on CPU, not just during-request), and `min_instance_count
  = 1` (avoid cold starts on a latency-sensitive product). It runs under
  its own service account with `roles/aiplatform.user` (Gemini + Agent
  Engine calls) and `roles/speech.client` (STT streaming).
- Both default to `min=1`/`max=3` instances and are deliberately kept at
  **prototype-grade security**: Cloud Run allows public, unauthenticated
  invocation, and third-party API keys (Deepgram/ElevenLabs/Sarvam) are
  plain env vars rather than Secret Manager entries. See
  `terraform/README.md`'s "Secrets: kept simple for now" before treating
  this as more than a demo.

## Scaling to many concurrent calls

Each call is one long-lived WebSocket holding open an STT stream, a TTS
stream, and an LLM turn loop — "many concurrent users" is really "many
concurrent long-lived connections per instance, fanned out across
instances." Three things make that horizontally scalable:

1. **No per-call OS thread.** STT/TTS providers use async gRPC clients
   (`SpeechAsyncClient`/`TextToSpeechAsyncClient`, and the Deepgram/
   ElevenLabs/Sarvam providers' native websocket calls) directly on the
   event loop, with one shared client/channel across all calls — a
   concurrent call is an asyncio task, not a thread.
2. **Session state isn't process-local — except for `wings`.** The
   default `agent_engine` runtime's session store is already shared and
   managed by Vertex AI. `AGENT_RUNTIME=wings` currently always uses
   `InMemorySessionService` (see the runtime comparison table above) - a
   real limitation, not just a POC simplification: it pins a call to
   whichever process created its session, so it isn't yet safe to run
   across more than one instance. Fixing that would mean giving
   `wings_agent.py` its own shared session store (e.g. `ADK`'s
   `VertexAiSessionService`, the same mechanism `agent_engine` already
   gets from the managed engine), not just flipping a setting.
3. **Bounded concurrency, graceful shutdown.** `/ws/call` refuses new
   connections once `MAX_CONCURRENT_CALLS` is hit (a clean error + close,
   not unbounded accept degrading every other call), and stops accepting
   immediately on `SIGTERM` while draining in-flight calls for up to
   `SHUTDOWN_DRAIN_TIMEOUT_S`. `GET /healthz` reports `active_calls` and a
   `draining` status for a load balancer/autoscaler to watch.

Capacity planning is then `instances × MAX_CONCURRENT_CALLS`, bounded in
practice by upstream STT/TTS/LLM account quota.

## Observability

`app/metrics.py` emits structured JSON log lines via a dedicated
`voice_metrics` logger (bypassing the app's normal prefixed log format, so
each line is pure JSON — Cloud Logging auto-parses these on the Cloud Run
deployment with zero extra config):

- **`call_started`** — `call_id`, `stt_provider`, `tts_provider`.
- **`call_ended`** — `call_id`, `duration_s`, `turn_count`, `barge_in_count`.
- **`turn`** — one per user turn, emitted exactly once (idempotent
  `finish()`, since a barge-in and normal completion can race):
  - `finalized_by`: `"is_final"` or `"silence_timeout"`.
  - `llm_ttft_s` / `llm_total_s` — agent time-to-first-token and total
    generation time.
  - `response_ttfa_s` — time to first response *audio* from utterance
    finalization — the number that actually drives perceived latency.
  - `tts_component_s` — derived (`response_ttfa_s - llm_ttft_s`), roughly
    the TTS-attributable share of that latency.
  - `turn_total_s`, `barged_in`, `barge_in_at_s`, `error`.
  - `user_text_len`/`reply_text_len` — lengths only. This is call
    metadata, not a transcript store; no transcript or reply text is ever
    logged.
