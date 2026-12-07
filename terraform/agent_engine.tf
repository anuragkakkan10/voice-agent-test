# Dedicated runtime identity for the deployed agent - least privilege
# instead of running as the default compute service account.
resource "google_service_account" "agent_engine_runtime" {
  project      = var.google_cloud_project
  account_id   = "voice-agent-engine-runtime"
  display_name = "Voice commerce product agent - Agent Engine runtime"
}

# The deployed agent calls Gemini via Vertex AI on every turn (and uses
# Agent Engine's own session API) as this identity.
resource "google_project_iam_member" "runtime_aiplatform_user" {
  project = var.google_cloud_project
  role    = "roles/aiplatform.user"
  member  = google_service_account.agent_engine_runtime.member
}

# Agent Engine's own tenant service agent needs to pull the container
# image the platform builds for a source_code_spec deployment - without
# this the deploy gets stuck in IMAGE_PULL_BACKOFF. Pattern confirmed from
# the google_vertex_ai_reasoning_engine provider docs' own BYOC example.
resource "google_project_iam_member" "tenant_ar_reader" {
  project = var.google_cloud_project
  role    = "roles/artifactregistry.reader"
  member  = "serviceAccount:service-${data.google_project.current.number}@gcp-sa-aiplatform-re.iam.gserviceaccount.com"
}

# IAM bindings need a few minutes to propagate before the Agent Engine
# build can rely on them - same wait pattern the provider docs use around
# their own IAM-dependent reasoning-engine examples.
resource "time_sleep" "iam_propagation" {
  create_duration = "2m"
  depends_on = [
    google_project_iam_member.runtime_aiplatform_user,
    google_project_iam_member.tenant_ar_reader,
  ]
}

# Packages exactly the source files the deployed agent needs (see
# scripts/package_agent_source.sh) into a base64 tar.gz - re-runs on every
# plan, so editing product_agent.py/catalog.py and re-applying naturally
# redeploys the agent with the new source.
data "external" "agent_source" {
  program = ["bash", "${path.module}/scripts/package_agent_source.sh"]
}

resource "google_vertex_ai_reasoning_engine" "product_agent" {
  project      = var.google_cloud_project
  region       = var.google_cloud_location
  display_name = var.display_name
  description  = "Voice commerce product-search ADK agent, deployed via Terraform (source_code_spec)."

  spec {
    agent_framework = "google-adk"
    service_account = google_service_account.agent_engine_runtime.email
    # Terraform's source_code_spec deployment path doesn't auto-populate
    # this the way vertexai.agent_engines.create() does - without it, the
    # client SDK's agent_engines.get(...) has no operation schemas to
    # dynamically attach stream_query/async_stream_query/session methods
    # from (confirmed against a real deployed instance: operation_schemas()
    # came back empty). Computed from the exact deployed agent_engine_app
    # object - see scripts/generate_class_methods.py.
    class_methods = data.external.agent_source.result.class_methods_json

    source_code_spec {
      inline_source {
        source_archive = data.external.agent_source.result.base64_tar_gz
      }
      python_spec {
        entrypoint_module = "app.agent.product_agent"
        entrypoint_object = "agent_engine_app"
        requirements_file = "requirements.txt"
        version           = "3.12"
      }
    }

    deployment_spec {
      min_instances = 1
      max_instances = 3

      # GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION are reserved env var
      # names on Agent Engine - the platform sets them itself (matching
      # wherever the engine is actually deployed), and setting them here
      # gets a 400 "reserved" error. product_agent.py's `_env(...)` reads
      # still resolve correctly via the platform's own injected values.
      env {
        name  = "GEMINI_MODEL"
        value = var.gemini_model
      }
      env {
        name  = "GOOGLE_GENAI_USE_VERTEXAI"
        value = "true"
      }
    }
  }

  depends_on = [
    google_project_service.aiplatform,
    time_sleep.iam_propagation,
  ]
}
