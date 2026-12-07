# Voice Commerce Agent (R&D prototype)

A server-side, full-duplex voice pipeline — Speech-to-Text → LLM agent →
Text-to-Speech — with barge-in interruption, built to carry any ADK
agent. The agent runs on **Google's Agent Development Kit (ADK)**,
orchestrating **Gemini** via Vertex AI. STT and TTS each sit behind a
pluggable provider interface (Google Cloud Speech/TTS by default, with
Deepgram, ElevenLabs, and Sarvam wired up as drop-in alternatives), and
the agent itself can run in-process or on Google's managed Vertex AI
Agent Engine runtime — a one-line config switch either way.

The voice pipeline — turn-taking, barge-in, streaming STT/TTS, horizontal
scaling — is the point of this project. The current agent
(`agent/wings_agent.py`) is a B2B FMCG reorder/upsell voice agent for
shop owners: six tools (product search, pricing, stock, product-knowledge
search, order-building, upsell-response tracking) against synthetic
enterprise datastores in [`poc/`](poc/README.md) - see that directory's
README for the mock backend and [`evals/README.md`](server/evals/README.md)
for scripted conversation-quality/latency testing against it.

**→ [`ARCHITECTURE.md`](ARCHITECTURE.md)** has the full system diagram,
the turn-taking/barge-in sequence diagram, the wire protocol, and how the
two Terraform-managed deployments fit together. This file is setup,
day-to-day usage, and current status.

## At a glance

- One WebSocket per call, full-duplex: the mic never stops streaming,
  even while the bot is talking — that's what makes barge-in possible.
- Turn-taking and barge-in both run off the STT provider's own `is_final`
  flag, not a fixed timer.
- STT and TTS are swappable per call via query params or a browser
  dropdown, validated against the server's own declared config — never a
  vendor SDK import in the pipeline itself.
- The ADK agent can run in-process (`wings`, against `agent/wings_agent.py`)
  or on Vertex AI Agent Engine / GEAP (`agent_engine`, the default) —
  same two-function seam either way, picked by one env var.
- Structured per-call/per-turn JSON metrics (latency breakdown, barge-in
  rate) — no transcript content ever logged.
- Deploys to Cloud Run + Vertex AI Agent Engine via Terraform, both
  independently.

## Setup

```bash
cd server
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then edit it
```

You need a GCP project with the Vertex AI and Cloud Speech/Text-to-Speech
APIs enabled, and **Application Default Credentials** logged in locally:

```bash
gcloud auth application-default login
```

(or a service account key via `GOOGLE_APPLICATION_CREDENTIALS` in `.env`).
`.env` is loaded automatically at startup (`app/config.py` calls
`load_dotenv()`), so there's no need to `export` anything by hand — just
make sure `GOOGLE_GENAI_USE_VERTEXAI=true` is set in it, otherwise the
Gemini client falls back to Developer-API-key mode and errors with *"No
API key was provided"* instead of using your `gcloud` credentials.

By default (`AGENT_RUNTIME=agent_engine`) the agent runs on a deployed
Vertex AI Agent Engine instance — you need one deployed via Terraform
first (see [`terraform/README.md`](terraform/README.md)), and its
`agent_engine_resource_name` output copied into `AGENT_ENGINE_RESOURCE_NAME`
in `.env`. Set `AGENT_RUNTIME=wings` instead to run the ADK `Runner`
in-process against `agent/wings_agent.py`, with no deployed engine
required - the simplest path for offline dev, but you'll also need the
mock enterprise datastores running first (see
[`poc/README.md`](poc/README.md)).

Run it:

```bash
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000?shop_id=shop-00001` (a real seeded shop id -
see `poc/data_gen.py`) — the FastAPI server also hosts the minimal
browser client (`client/index.html`) as static files. Press the mic
button and talk; try *"I need to restock some toothpaste"* or *"what
noodles do you have?"*, and try talking over the agent mid-response to
test barge-in. Add `&pipeline=live` to the URL to drive the Gemini Live
API pipeline instead of the default custom STT/TTS one - see
`server/app/live_session.py`.

## Swapping providers

The browser client has **Speech-to-text** / **Text-to-speech** dropdowns
above the mic button — pick a provider there before starting a call (they
lock once a call is active; the choice is remembered in `localStorage`
and applies to your next call). The dropdowns only ever list vendors that
have credentials configured on the server, via `GET /providers`:

```json
{"stt": {"available": ["google"], "default": "google", "params": {"google": [...]}},
 "tts": {"available": ["google", "elevenlabs", "sarvam"], "default": "google", "params": {"...": [...]}}}
```

`STT_PROVIDER` / `TTS_PROVIDER` in `.env` just set that `default` (used
when the client omits `?stt=`/`?tts=` on `/ws/call`, or before a choice
is saved):

| Var | Values | Needs |
|---|---|---|
| `STT_PROVIDER` | `google` (default), `deepgram` | `DEEPGRAM_API_KEY` |
| `TTS_PROVIDER` | `google` (default), `elevenlabs`, `sarvam` | `ELEVENLABS_API_KEY`+`ELEVENLABS_VOICE_ID`, or `SARVAM_API_KEY` |

Set the corresponding API key(s) in `.env` and a provider automatically
becomes available — no other config needed. Requesting an unconfigured
provider gets a clean `{"type": "error", ...}` over the socket instead of
a crash.

Each provider can also declare vendor-specific tuning knobs (recognition
model, voice, stability, pace, ...) — see `app/providers/params.py` and
[`ARCHITECTURE.md`'s Provider abstraction section](ARCHITECTURE.md#provider-abstraction)
for how those reach the UI with zero provider-specific client code.

To add another vendor, implement `STTProvider`/`STTStream` or
`TTSProvider`/`TTSStream` (`app/providers/*/base.py`) in a new file under
`app/providers/stt/` or `app/providers/tts/`, and register it in
`app/providers/factory.py`.

## Where the agent runs: `AGENT_RUNTIME`

| | `wings` | `agent_engine` (default) |
|---|---|---|
| Runs | ADK `Runner` in this process, against `agent/wings_agent.py` | Vertex AI Agent Engine (GEAP) |
| Needs | the mock datastores in `poc/` running (`docker compose up`) | a deployed engine — `terraform apply` in `terraform/`, then `AGENT_ENGINE_RESOURCE_NAME` |
| Session storage | in-memory | the engine's own managed store |
| Fit | offline dev, evaluating conversation quality/tool-call latency against mock enterprise data | production, multiple replicas |

`agent/wings_agent.py` is a distributor reorder/upsell voice agent for
shop owners, with six tools (product search, pricing, stock,
product-knowledge search, order-building, upsell-response tracking)
calling the mock enterprise services in [`poc/`](poc/README.md) over
HTTP. It reads customer context via the `?shop_id=` query param on
`/ws/call`. See [`poc/README.md`](poc/README.md) for running the mock
datastores and seeding synthetic data, and
[`server/evals/README.md`](server/evals/README.md) for scripted
scenario testing against it.

**Note**: `agent_engine`'s deployed instance currently predates
`wings_agent.py` and still runs an earlier example agent - see
`terraform/agent_engine.tf`'s entrypoint and
`app/agent/agent_engine_client.py`'s module docstring for the pending
redeploy decision. `AGENT_RUNTIME=wings` is unaffected either way.

See [`ARCHITECTURE.md`](ARCHITECTURE.md#agent-runtime-agent_engine-vs-wings)
for what actually runs on the managed side, and
[`terraform/README.md`](terraform/README.md) for provisioning it.

## Deployment

Two independent pieces, both provisioned from `terraform/`:

- **Vertex AI Agent Engine** (`terraform/agent_engine.tf`) — the ADK agent.
- **Cloud Run** (`terraform/cloud_run.tf`) — `server/` itself (the FastAPI
  voice pipeline, serving the browser client too).

```bash
cd terraform
terraform init
terraform apply \
  -var="deepgram_api_key=..." \
  -var="elevenlabs_api_key=..." -var="elevenlabs_voice_id=..." \
  -var="sarvam_api_key=..."
```

Full detail — what each resource creates, IAM, secrets handling, and
notes from real deploy attempts — is in
[`terraform/README.md`](terraform/README.md).

## Observability

Structured, per-turn and per-call JSON log lines from `app/metrics.py`
(auto-parsed by Cloud Logging with zero extra config on the Cloud Run
deployment). Locally: `| grep '"event": "turn"'` or pipe through `jq`.
Full field reference in
[`ARCHITECTURE.md`'s Observability section](ARCHITECTURE.md#observability).

## Repo layout

```
server/app/
  main.py             FastAPI app, /ws/call, /providers, /healthz
  session.py          VoiceSession — the custom STT/TTS+turn-taking pipeline
  live_session.py      LiveVoiceSession — the Gemini Live API pipeline
  config.py           env-driven settings (server/.env)
  metrics.py          structured per-call/per-turn JSON logging
  agent/
    runtime.py        picks agent_engine vs. wings (AGENT_RUNTIME)
    agent_engine_client.py   client for the deployed Vertex AI Agent Engine
    wings_agent.py    the B2B reorder/upsell agent — see poc/README.md
    wings_tools.py    its tools, calling the mock datastores in poc/
    filler_classifier.py     dormant — see ARCHITECTURE.md
  audio/filler.py     dormant — see ARCHITECTURE.md
  providers/
    factory.py        the STT/TTS provider switch-point
    params.py          declarative per-provider tuning knobs (ParamSpec)
    stt/, tts/         provider interfaces + Google/Deepgram/ElevenLabs/Sarvam
  evals/              scripted scenario testing - see evals/README.md
client/               minimal browser client (mic capture, playback, settings UI)
poc/                  mock enterprise datastores for wings_agent.py's tools
terraform/            Agent Engine + Cloud Run infrastructure
Dockerfile            repo-root, builds server/ + client/ together
```

## Known limitations (it's a prototype)

- The deployed agent's `async_stream_query` returns each turn as one
  final, non-partial event rather than progressive deltas — so on
  `AGENT_RUNTIME=agent_engine`, first response audio only arrives once
  the whole reply is ready, not sentence-by-sentence like `wings`. Turns
  still work correctly either way.
- Google STT v1 streaming caps a single stream at ~5 minutes; long calls
  would need stream rotation or Speech V2's unlimited streaming
  recognizer.
- Barge-in has no real VAD/AEC beyond the browser's built-in echo
  cancellation — a finalized-transcript length threshold
  (`BARGE_IN_MIN_CHARS`) filters short noise/echo fragments, but speaker
  playback without a headset can still cause false interruptions in
  noisy conditions.
- Filler audio is fully implemented (`app/audio/filler.py`,
  `app/agent/filler_classifier.py`) but currently disabled — see
  `ARCHITECTURE.md`.
- `AGENT_RUNTIME=wings` runs against synthetic data on a single shared
  Postgres schema, not genuinely separate enterprise systems — see
  [`poc/README.md`'s own known simplifications](poc/README.md#known-simplifications-its-a-poc).
- The Deepgram, ElevenLabs, and Sarvam providers are reference
  implementations (direct websocket calls, no vendor SDK) to prove the
  abstraction is real — they haven't been load-tested.
- No auth/rate-limiting on `/ws/call` beyond the global concurrency cap,
  and the Cloud Run deployment allows public, unauthenticated invocation
  — fine for a prototype behind a trusted client, not for an open
  endpoint.
- `AGENT_RUNTIME=agent_engine`'s deployed instance predates
  `wings_agent.py` (see "Where the agent runs" above) — redeploying it to
  match would need `wings_agent.py` to define its own `agent_engine_app`,
  which it doesn't yet.
