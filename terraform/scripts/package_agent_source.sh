#!/usr/bin/env bash
# Packages exactly the source files the deployed ADK agent needs
# (product_agent.py, its catalog tool, and the config module it imports)
# into a base64-encoded tar.gz, plus computes the class_methods schema
# Agent Engine needs to expose stream_query/async_stream_query/session
# methods on the deployed resource (see generate_class_methods.py) - both
# printed as the JSON object Terraform's `data "external"` expects. Re-run
# on every `terraform plan`/`apply` - editing the agent's source and
# re-applying naturally redeploys it with updated schemas.
set -euo pipefail

# Without this, macOS's tar sneaks AppleDouble sidecar files (._catalog.py
# etc, resource-fork/xattr metadata) into the archive - those aren't
# importable Python and would confuse entrypoint resolution.
export COPYFILE_DISABLE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TERRAFORM_DIR="$(dirname "$SCRIPT_DIR")"
SERVER_DIR="$(dirname "$TERRAFORM_DIR")/server"

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR" "$WORKDIR.tar.gz"' EXIT

mkdir -p "$WORKDIR/app/agent"
cp "$SERVER_DIR/app/__init__.py"            "$WORKDIR/app/__init__.py"
cp "$SERVER_DIR/app/config.py"              "$WORKDIR/app/config.py"
cp "$SERVER_DIR/app/agent/__init__.py"      "$WORKDIR/app/agent/__init__.py"
cp "$SERVER_DIR/app/agent/catalog.py"       "$WORKDIR/app/agent/catalog.py"
cp "$SERVER_DIR/app/agent/product_agent.py" "$WORKDIR/app/agent/product_agent.py"
cp "$TERRAFORM_DIR/agent_engine_requirements.txt" "$WORKDIR/requirements.txt"

# Reproducibility: without this, every run embeds fresh mtimes (from `cp`)
# and gzip embeds its own timestamp/filename header, so source_archive
# would show a spurious diff - and trigger a full Agent Engine redeploy -
# on every `terraform plan`/`apply` even with byte-identical source files
# (confirmed empirically: two back-to-back runs produced different
# base64 output before this fix). Fixed mtime + `gzip -n` (no name/time in
# the header) makes the archive a pure function of file content.
find "$WORKDIR" -exec touch -t 202001010000.00 {} +

TARBALL="$WORKDIR.tar.gz"
tar -cf - -C "$WORKDIR" app requirements.txt | gzip -n > "$TARBALL"

BASE64_TAR_GZ="$(base64 < "$TARBALL" | tr -d '\n')"

# Terraform's source_code_spec deployment path (unlike the classic
# vertexai.agent_engines.create() SDK call) never populates
# spec.class_methods itself - without it, the client SDK's
# agent_engines.get(...) has no operation schemas to dynamically attach
# stream_query/async_stream_query/async_create_session etc from (confirmed
# against a real deployed instance: operation_schemas() came back empty,
# and every dynamically-registered method was missing). Computed here from
# the exact same agent_engine_app object that gets deployed - see
# generate_class_methods.py.
PYTHON_BIN="$SERVER_DIR/.venv/bin/python3"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="python3"
fi
CLASS_METHODS_JSON="$(cd "$SERVER_DIR" && PYTHONPATH="$SERVER_DIR" "$PYTHON_BIN" "$SCRIPT_DIR/generate_class_methods.py")"

# Built with Python's own json.dumps (not printf/string interpolation) -
# CLASS_METHODS_JSON is itself JSON text full of quotes/backslashes that
# would corrupt a hand-rolled printf-based JSON string.
python3 -c "
import json, sys
print(json.dumps({'base64_tar_gz': sys.argv[1], 'class_methods_json': sys.argv[2]}))
" "$BASE64_TAR_GZ" "$CLASS_METHODS_JSON"
