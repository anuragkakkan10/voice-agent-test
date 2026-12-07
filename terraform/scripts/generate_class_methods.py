#!/usr/bin/env python3
"""Computes the Agent Engine `class_methods` schema for
`product_agent.agent_engine_app`, exactly the way `vertexai.agent_engines
.create()` computes it internally - Terraform's `source_code_spec`
deployment path has no equivalent step, so `spec.class_methods` is left
empty and the client SDK's `agent_engines.get(...)` then has no operation
schemas to dynamically attach methods (async_stream_query,
async_create_session, ...) from, per `AgentEngine.operation_schemas()`
reading `spec.get("class_methods", [])`.

Run with the project's own venv Python (so `google-adk`/`vertexai` resolve)
and PYTHONPATH pointed at server/, invoked from package_agent_source.sh.
Prints a compact JSON array to stdout - the exact string
`agent_engine.tf`'s `spec.class_methods` needs.
"""
from __future__ import annotations

import json

from google.protobuf.json_format import MessageToDict
from vertexai.agent_engines._agent_engines import _generate_class_methods_spec_or_raise

from app.agent.product_agent import agent_engine_app

operations = agent_engine_app.register_operations()
specs = _generate_class_methods_spec_or_raise(agent_engine=agent_engine_app, operations=operations)
# sort_keys: MessageToDict()'s output key order isn't stable across runs
# (backed by a protobuf Struct map, not an ordered dict) even though the
# content is identical - without this, Terraform would see a spurious
# string diff (and redeploy) on every plan/apply. Confirmed empirically:
# two runs produced different JSON text for identical, order-independent
# dict content.
print(json.dumps([MessageToDict(spec) for spec in specs], sort_keys=True))
