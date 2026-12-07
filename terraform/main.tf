terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0"
    }
  }
}

provider "google" {
  project = var.google_cloud_project
  region  = var.google_cloud_location
}

data "google_project" "current" {
  project_id = var.google_cloud_project
}

# Vertex AI Agent Engine (Reasoning Engine) deployment needs this enabled -
# a no-op if it already is.
resource "google_project_service" "aiplatform" {
  project            = var.google_cloud_project
  service            = "aiplatform.googleapis.com"
  disable_on_destroy = false
}
