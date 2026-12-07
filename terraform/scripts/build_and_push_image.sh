#!/usr/bin/env bash
# Computes a content-hash tag for the voice-agent server image (hashing
# server/app/, server/requirements.txt, client/, and Dockerfile - the
# actual build inputs), then builds + pushes that exact tag via Cloud
# Build ONLY if it doesn't already exist in Artifact Registry. Idempotent:
# re-running `terraform plan`/`apply` with unchanged source doesn't
# trigger a pointless rebuild. Prints {"image": "<full-uri>"} for
# Terraform's `data "external"`, which supplies project/region/repo/image
# name via its `query` argument (JSON on stdin).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TERRAFORM_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(dirname "$TERRAFORM_DIR")"

QUERY_JSON="$(cat)"
read_query() {
  python3 -c "import json,sys; print(json.load(sys.stdin)['$1'])" <<< "$QUERY_JSON"
}
PROJECT="$(read_query project)"
REGION="$(read_query region)"
REPO_ID="$(read_query repo_id)"
IMAGE_NAME="$(read_query image_name)"

if command -v shasum >/dev/null 2>&1; then
  SHASUM_CMD=(shasum -a 256)
else
  SHASUM_CMD=(sha256sum)
fi

# Sorted so the combined hash doesn't depend on filesystem iteration order.
TAG="$(
  { find "$REPO_ROOT/server/app" -type f
    echo "$REPO_ROOT/server/requirements.txt"
    find "$REPO_ROOT/client" -type f
    echo "$REPO_ROOT/Dockerfile"
  } | sort | while IFS= read -r f; do "${SHASUM_CMD[@]}" "$f"; done \
    | "${SHASUM_CMD[@]}" | cut -c1-12
)"

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT}/${REPO_ID}/${IMAGE_NAME}:${TAG}"

# Redirect all gcloud output to stderr - data "external" requires stdout
# to be exactly one JSON object, nothing else.
if ! gcloud artifacts docker images describe "$IMAGE_URI" --project="$PROJECT" >/dev/null 2>&1; then
  echo "Image $IMAGE_URI not found - building and pushing via Cloud Build..." >&2
  gcloud builds submit "$REPO_ROOT" --tag="$IMAGE_URI" --project="$PROJECT" >&2
else
  echo "Image $IMAGE_URI already exists - skipping rebuild." >&2
fi

printf '{"image": "%s"}' "$IMAGE_URI"
