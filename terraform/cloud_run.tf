# Deploys server/ (the FastAPI voice pipeline + the browser client it
# serves) to Cloud Run. See terraform/README.md's "Cloud Run" section for
# the full picture. Independent of agent_engine.tf - not a hard
# dependency, just deployed from the same Terraform config.

resource "google_project_service" "run" {
  project            = var.google_cloud_project
  service            = "run.googleapis.com"
  disable_on_destroy = false
}

resource "google_project_service" "artifactregistry" {
  project            = var.google_cloud_project
  service            = "artifactregistry.googleapis.com"
  disable_on_destroy = false
}

resource "google_project_service" "cloudbuild" {
  project            = var.google_cloud_project
  service            = "cloudbuild.googleapis.com"
  disable_on_destroy = false
}

resource "google_project_service" "speech" {
  project            = var.google_cloud_project
  service            = "speech.googleapis.com"
  disable_on_destroy = false
}

resource "google_project_service" "texttospeech" {
  project            = var.google_cloud_project
  service            = "texttospeech.googleapis.com"
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "voice_agent" {
  project       = var.google_cloud_project
  location      = var.google_cloud_location
  repository_id = "voice-agent"
  format        = "DOCKER"
  description   = "Container images for the voice-agent Cloud Run service, built via terraform/scripts/build_and_push_image.sh."
  depends_on    = [google_project_service.artifactregistry]
}

# Dedicated runtime identity for the Cloud Run service - least privilege
# instead of the default compute service account.
resource "google_service_account" "cloud_run_runtime" {
  project      = var.google_cloud_project
  account_id   = "voice-agent-cloud-run"
  display_name = "Voice agent Cloud Run service - runtime identity"
}

# Gemini calls (the filler classifier's direct call, when that path is
# reconnected) and calling the deployed Agent Engine's query/session
# methods - same role already granted to Agent Engine's own runtime SA
# in agent_engine.tf.
resource "google_project_iam_member" "cloud_run_aiplatform_user" {
  project = var.google_cloud_project
  role    = "roles/aiplatform.user"
  member  = google_service_account.cloud_run_runtime.member
}

# Speech-to-Text streaming. Confirmed via `gcloud iam roles describe` -
# a real, GA, narrow predefined role (unlike Text-to-Speech, which has no
# equivalent - see terraform/README.md's "Confirmed against a real deploy
# attempt"/verification notes for why no TTS role is granted here).
resource "google_project_iam_member" "cloud_run_speech_client" {
  project = var.google_cloud_project
  role    = "roles/speech.client"
  member  = google_service_account.cloud_run_runtime.member
}

# Computes a content-hash image tag and builds+pushes it via Cloud Build
# only if that exact tag doesn't already exist - re-running plan/apply
# with unchanged source is a no-op here, not a rebuild. See the script
# for why this can't just be a `docker build` Terraform doesn't have a
# native equivalent for (google_cloud_run_v2_service needs a pre-built
# image URI, confirmed - no source/buildpack support in the resource).
data "external" "built_image" {
  program = ["bash", "${path.module}/scripts/build_and_push_image.sh"]
  query = {
    project    = var.google_cloud_project
    region     = var.google_cloud_location
    repo_id    = google_artifact_registry_repository.voice_agent.repository_id
    image_name = "server"
  }
}

resource "google_cloud_run_v2_service" "voice_agent" {
  project  = var.google_cloud_project
  location = var.google_cloud_location
  name     = var.cloud_run_service_name
  ingress  = "INGRESS_TRAFFIC_ALL"

  template {
    service_account = google_service_account.cloud_run_runtime.email
    # Max Cloud Run allows - a call is a single long-lived WebSocket
    # request, not a quick API call; confirmed via Cloud Run's own
    # WebSocket docs that this is the setting that matters for it.
    timeout = "3600s"
    # Headroom above the app's own MAX_CONCURRENT_CALLS (200, below) -
    # Cloud Run itself shouldn't be what cuts a call off first.
    max_instance_request_concurrency = 250

    scaling {
      # Avoids cold-start latency on the first call after idle - same
      # min_instances=1 tradeoff already made for Agent Engine.
      min_instance_count = 1
      max_instance_count = 3
    }

    containers {
      image = data.external.built_image.result.image
      ports {
        container_port = 8080
      }
      resources {
        # This app keeps persistent gRPC channels for STT/TTS shared
        # across calls (see README's "Scaling to many concurrent calls") -
        # cross-request background state is exactly the case Google's own
        # guidance says needs always-allocated CPU, not just
        # during-request.
        cpu_idle = false
      }

      # Unlike Agent Engine (which reserves these two names - see
      # agent_engine.tf's note - and sets them itself), Cloud Run does NOT
      # auto-populate GOOGLE_CLOUD_PROJECT/GOOGLE_CLOUD_LOCATION, so they
      # have to be set explicitly here.
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.google_cloud_project
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.google_cloud_location
      }
      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "true"
      }
      env {
        name  = "GEMINI_MODEL"
        value = var.gemini_model
      }
      env {
        name  = "AGENT_RUNTIME"
        value = "agent_engine"
      }
      env {
        name  = "AGENT_ENGINE_RESOURCE_NAME"
        value = var.agent_engine_resource_name
      }
      env {
        name  = "STT_PROVIDER"
        value = var.stt_provider
      }
      env {
        name  = "TTS_PROVIDER"
        value = var.tts_provider
      }
      env {
        name  = "GOOGLE_TTS_VOICE"
        value = var.google_tts_voice
      }
      env {
        name  = "DEEPGRAM_API_KEY"
        value = var.deepgram_api_key
      }
      env {
        name  = "DEEPGRAM_MODEL"
        value = var.deepgram_model
      }
      env {
        name  = "ELEVENLABS_API_KEY"
        value = var.elevenlabs_api_key
      }
      env {
        name  = "ELEVENLABS_VOICE_ID"
        value = var.elevenlabs_voice_id
      }
      env {
        name  = "ELEVENLABS_MODEL_ID"
        value = var.elevenlabs_model_id
      }
      env {
        name  = "SARVAM_API_KEY"
        value = var.sarvam_api_key
      }
      env {
        name  = "SARVAM_SPEAKER"
        value = var.sarvam_speaker
      }
      # GOOGLE_APPLICATION_CREDENTIALS is deliberately left unset - the
      # attached service account provides ADC automatically.
    }
  }

  depends_on = [
    google_project_service.run,
    google_project_service.speech,
    google_project_service.texttospeech,
  ]
}

# Public, unauthenticated access - matches the README's existing
# "prototype behind a trusted client" posture (no auth layer on /ws/call
# today beyond the app's own MAX_CONCURRENT_CALLS cap).
resource "google_cloud_run_v2_service_iam_member" "public_invoker" {
  project  = google_cloud_run_v2_service.voice_agent.project
  location = google_cloud_run_v2_service.voice_agent.location
  name     = google_cloud_run_v2_service.voice_agent.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}
