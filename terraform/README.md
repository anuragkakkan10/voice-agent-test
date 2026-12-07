# Terraform: voice-agent infrastructure

Two independent pieces, both provisioned from this same `terraform/`
directory:
1. **The ADK agent on Vertex AI Agent Engine** (`agent_engine.tf`) - see
   below.
2. **The FastAPI voice server on Cloud Run** (`cloud_run.tf`) - see
   "Cloud Run" further down.

## Agent Engine

Provisions `product_agent.agent_engine_app` (an `AdkApp` wrapping the ADK
`root_agent`, both in `server/app/agent/product_agent.py`) as a running
Vertex AI Agent Engine (Reasoning Engine) instance - the
managed runtime Google markets as part of the "Gemini Enterprise Agent
Platform" (GEAP) - instead of running it in-process inside the FastAPI
voice server.

### What this creates

- `google_service_account.agent_engine_runtime` + IAM: `roles/aiplatform.user`
  (the deployed agent's own Gemini calls + its session API) and
  `roles/artifactregistry.reader` for Agent Engine's tenant service agent
  (needed to pull the image the platform builds for a `source_code_spec`
  deployment).
- `google_vertex_ai_reasoning_engine.product_agent` - the deployed agent
  itself, built from an inline source tarball (`data.external.agent_source`,
  produced by `scripts/package_agent_source.sh`) containing exactly
  `app/agent/product_agent.py`, `app/agent/catalog.py`, `app/config.py`,
  and a minimal `requirements.txt` (`agent_engine_requirements.txt` - not
  `server/requirements.txt`, which also pulls in fastapi/uvicorn/STT/TTS
  SDKs the deployed agent never touches).

### Usage

```bash
cd terraform
terraform init
terraform plan   # review carefully - this creates real, billable resources
terraform apply
```

Copy the `agent_engine_resource_name` output into `server/.env`:

```
AGENT_RUNTIME=agent_engine
AGENT_ENGINE_RESOURCE_NAME=<the output value>
```

Re-running `terraform apply` after editing `product_agent.py`/`catalog.py`
re-packages and redeploys automatically - `data.external.agent_source`
re-runs `scripts/package_agent_source.sh` on every plan.

Note: `AGENT_ENGINE_ID` (a separate, pre-existing `.env` setting) is
unrelated to this - it only backs conversation-session *storage* for the
`AGENT_RUNTIME=local` fallback (running the ADK `Runner` in-process). The
agent deployed here has its own session store built in.

### Confirmed against a real deploy attempt

- `google_vertex_ai_reasoning_engine` is a real, current resource in the
  `hashicorp/google` provider (checked the live provider docs, not
  memory) - field names all matched the installed provider's schema
  (`terraform providers schema -json`).
- The nested module path `app.agent.product_agent` **does** resolve inside
  the deployed container - the platform does put the tarball root on
  `sys.path`. Confirmed by the first real `apply`'s error, which got past
  import and failed one level deeper (see next point) - if the module
  itself hadn't resolved, the error would have been an `ImportError`
  instead.
- **`entrypoint_object` must already implement one of
  `query`/`async_query`/`stream_query`/`bidi_stream_query`/`async_stream_query`
  - a bare ADK `Agent` does not, and the platform does NOT auto-wrap it.**
  A real first `apply` failed at container startup with: `Class LlmAgent is
  missing all methods query, async_query, stream_query, bidi_stream_query
  and async_stream_query`. Fixed by adding `agent_engine_app =
  AdkApp(agent=root_agent, enable_tracing=True)` to `product_agent.py` and
  pointing `entrypoint_object` at that instead of `root_agent` - `AdkApp`
  provides `stream_query`/`async_stream_query` (verified locally:
  `hasattr(agent_engine_app, "async_stream_query") == True`).
- `GOOGLE_CLOUD_PROJECT` / `GOOGLE_CLOUD_LOCATION` are **reserved**
  `deployment_spec.env` names - a real `apply` failed with a 400 error
  setting `GOOGLE_CLOUD_PROJECT` explicitly. The platform sets both itself
  to match the deployed resource, so they were removed from this config's
  `env` block entirely; `product_agent.py`'s `_env(...)` reads still
  resolve correctly via the platform's own injected values.

Also verified end-to-end since: `async_create_session(user_id=...)` returns
a dict with an `"id"` field (`agent_engine_client.py` uses this directly),
and `async_stream_query` was confirmed to return a real, correct,
tool-grounded reply for a live product-search query.

### Notes

- `python_spec.version = "3.12"` is independent of whatever Python version
  runs the local dev venv - Agent Engine supports 3.9-3.13.
- `deployment_spec.min_instances = 1` keeps a warm instance running at all
  times (real ongoing cost, but avoids cold-start latency on the first
  call after idle). Lower to `0` if occasional cold starts are acceptable.
- `async_stream_query` returns each turn as one final, non-partial event
  rather than progressive deltas - see the main README's "Known
  limitations" for what that means for filler audio/TTS streaming.

## Cloud Run

Deploys `server/` (the FastAPI voice pipeline, which also serves the
browser client from `client/`) to Cloud Run, via `cloud_run.tf`.

### What this creates

- A dedicated Artifact Registry repo (`voice-agent`) and runtime service
  account (`google_service_account.cloud_run_runtime`), granted
  `roles/aiplatform.user` (Gemini + Agent Engine calls) and
  `roles/speech.client` (Speech-to-Text streaming - a real, GA, narrow
  role, confirmed via `gcloud iam roles describe`).
- `data.external.built_image` (`scripts/build_and_push_image.sh`) -
  hashes `server/app/`, `server/requirements.txt`, `client/`, and the
  repo-root `Dockerfile`, and builds+pushes that exact tag via Cloud
  Build **only if it doesn't already exist** in Artifact Registry -
  idempotent, so re-`apply`ing with unchanged source is a no-op here.
  Terraform's `google_cloud_run_v2_service` has no native source-build
  support (confirmed) - it needs a pre-built image URI, hence this step.
- `google_cloud_run_v2_service.voice_agent` - `timeout = "3600s"` (Cloud
  Run's max, since a call is one long-lived WebSocket request, not a
  quick API call - confirmed via Cloud Run's own WebSocket docs),
  `cpu_idle = false` (this app keeps persistent gRPC channels for STT/TTS
  shared *across* calls - cross-request background state is exactly what
  Google's guidance says needs always-allocated CPU), `min_instance_count
  = 1` (avoid cold starts, same tradeoff as Agent Engine).
- `google_cloud_run_v2_service_iam_member` granting `roles/run.invoker` to
  `allUsers` - **public, unauthenticated access**, matching the main
  README's existing "prototype behind a trusted client" posture.

### Secrets: kept simple for now

The 3rd-party API keys (Deepgram, ElevenLabs, Sarvam) are passed as
**plain Cloud Run env vars** (`variables.tf`'s `sensitive = true` only
hides them from Terraform's own CLI/plan output, not from the deployed
service's revision config) - this is a demo-appropriate simplification,
not a security-hardened setup. Revisit with Secret Manager
(`google_secret_manager_secret` + `secret_key_ref` in the container's
`env` block) if this ever needs to be more than a demo.

### Usage

```bash
cd terraform
terraform apply \
  -var="deepgram_api_key=..." \
  -var="elevenlabs_api_key=..." \
  -var="elevenlabs_voice_id=..." \
  -var="sarvam_api_key=..."
```

(or put those in a gitignored `secrets.auto.tfvars` so you don't have to
retype them - **never commit real key values into any checked-in file**.)
Copy real values from your local `server/.env`. The `cloud_run_url` output
is the service's public URL - open it directly, it serves the browser
client too.

### Not yet verified (verify on first real deploy)

- **No usable predefined IAM role exists for Text-to-Speech** -
  `roles/texttospeech.{editor,viewer}` exist but are ALPHA with zero
  included permissions (confirmed via `gcloud iam roles describe`), and
  `gcloud iam list-testable-permissions` returns no `texttospeech.*`
  permissions on this project at all. Working assumption: the TTS
  synthesize API needs no dedicated IAM role, just the API enabled -
  consistent with local dev already calling it successfully with no
  special role granted anywhere in this project. If a deployed call fails
  with a permission error, that's the thing to dig into (likely needs a
  narrowly-scoped custom role).
- No local Docker available in this environment, so the image was never
  build-tested locally before being wired into Terraform - the real test
  is the first `gcloud builds submit` a real `apply` triggers.
