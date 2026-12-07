output "agent_engine_resource_name" {
  description = "Full resource name of the deployed Agent Engine - copy into server/.env's AGENT_ENGINE_RESOURCE_NAME."
  # NOTE: .name on this resource is just the trailing numeric ID (confirmed
  # via `terraform state show` against a real deploy) - .id is the actual
  # full "projects/.../locations/.../reasoningEngines/..." path the
  # vertexai SDK's agent_engines.get() needs.
  value = google_vertex_ai_reasoning_engine.product_agent.id
}

output "cloud_run_url" {
  description = "Public URL of the deployed voice-agent Cloud Run service - open this directly, it also serves the browser client."
  value       = google_cloud_run_v2_service.voice_agent.uri
}
