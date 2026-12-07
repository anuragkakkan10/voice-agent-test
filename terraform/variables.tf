variable "google_cloud_project" {
  description = "GCP project the agent is deployed into - must match server/.env's GOOGLE_CLOUD_PROJECT."
  type        = string
  default     = "nitin-workspace-504514"
}

variable "google_cloud_location" {
  description = "Vertex AI region for the deployed Agent Engine - must match server/.env's GOOGLE_CLOUD_LOCATION."
  type        = string
  default     = "us-central1"
}

variable "gemini_model" {
  description = "Gemini model id the deployed agent uses - must match server/.env's GEMINI_MODEL."
  type        = string
  default     = "gemini-2.5-flash"
}

variable "display_name" {
  description = "Display name for the deployed Agent Engine resource."
  type        = string
  default     = "voice-commerce-product-agent"
}

# --- Cloud Run (server/) ---

variable "cloud_run_service_name" {
  description = "Name of the Cloud Run service running the voice server."
  type        = string
  default     = "voice-agent-server"
}

variable "agent_engine_resource_name" {
  description = "Full resource name of the deployed Agent Engine (see agent_engine.tf's output) - passed to the Cloud Run service as AGENT_ENGINE_RESOURCE_NAME."
  type        = string
  default     = "projects/nitin-workspace-504514/locations/us-central1/reasoningEngines/6998608664340725760"
}

# Plain (non-secret) server config, mirroring server/.env.example's
# defaults - see server/app/config.py for what each controls.
variable "stt_provider" {
  type    = string
  default = "google"
}

variable "tts_provider" {
  type    = string
  default = "google"
}

variable "google_tts_voice" {
  type    = string
  default = "en-US-Chirp3-HD-Aoede"
}

variable "deepgram_model" {
  type    = string
  default = "nova-3"
}

variable "elevenlabs_voice_id" {
  description = "Not secret (an account-specific voice id, not a credential) - but has no sane default, so no value ships unless set."
  type        = string
  default     = ""
}

variable "elevenlabs_model_id" {
  type    = string
  default = "eleven_flash_v2_5"
}

variable "sarvam_speaker" {
  type    = string
  default = "shubh"
}

# --- 3rd-party API keys ---
# Demo-simple: passed straight through as plain Cloud Run env vars (no
# Secret Manager) - `sensitive = true` only keeps them out of Terraform's
# own CLI/plan output, it does NOT hide them from anyone who can read the
# deployed Cloud Run service's revision config. Deliberately no defaults -
# supply via `-var`, a gitignored *.auto.tfvars file, or TF_VAR_* env
# vars. Never commit real values into a checked-in .tf/.tfvars file.
variable "deepgram_api_key" {
  type      = string
  sensitive = true
  default   = ""
}

variable "elevenlabs_api_key" {
  type      = string
  sensitive = true
  default   = ""
}

variable "sarvam_api_key" {
  type      = string
  sensitive = true
  default   = ""
}
