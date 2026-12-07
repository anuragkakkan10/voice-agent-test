"""Client for calling the ADK agent deployed on Vertex AI Agent Engine
(see terraform/) instead of running it in-process.

Same seam as agent/wings_agent.py (create_call_session/run_agent_turn) -
agent/runtime.py picks between the two based on settings.agent_runtime, so
session.py never knows which one it's talking to.

STALE DEPLOYMENT NOTE: terraform/agent_engine.tf's entrypoint currently
points at `app.agent.product_agent`, which no longer exists in this repo
(removed - the project now standardizes on wings_agent.py). Whatever is
still running on the deployed Agent Engine resource is whatever was last
packaged there, unaffected by local deletions - but re-running
`terraform apply` to redeploy will fail until either the entrypoint is
repointed at a wings_agent.py that defines its own `agent_engine_app`
(wings_agent.py doesn't have one yet), or this runtime path is retired
entirely. Not fixed here - a real decision, not a pure removal.

Agent Engine's `AdkApp` wraps whatever root_agent was deployed server-side
(see terraform/agent_engine.tf's `agent_framework = "google-adk"` +
`entrypoint_object = "root_agent"`) and streams back JSON-serialized ADK
events (plain dicts), not the attribute-style Event objects a local
`Runner.run_async()` yields - hence the `.get()`/`[...]` access below
instead of `event.content.parts`/`event.partial`.
"""
from __future__ import annotations

import logging

import vertexai
from vertexai import agent_engines

from ..config import settings

logger = logging.getLogger(__name__)

vertexai.init(project=settings.google_cloud_project, location=settings.google_cloud_location)

_engine = None


def _get_engine():
    global _engine
    if _engine is None:
        if not settings.agent_engine_resource_name:
            raise RuntimeError(
                "AGENT_RUNTIME=agent_engine but AGENT_ENGINE_RESOURCE_NAME is not "
                "set - deploy via terraform/ (see terraform/README.md) and copy "
                "its agent_engine_resource_name output into .env."
            )
        _engine = agent_engines.get(settings.agent_engine_resource_name)
    return _engine


async def create_call_session(user_id: str, session_id: str) -> str:
    """Must be called once before the first `run_agent_turn` for a given
    call. Returns the effective session id - the deployed engine's own
    session store is authoritative, not the id passed in."""
    session = await _get_engine().async_create_session(user_id=user_id)
    return session["id"]


async def run_agent_turn(user_id: str, session_id: str, user_text: str):
    """Send one user utterance to the deployed agent, yield plain-text
    response deltas - same partial/thought-skipping logic as
    wings_agent.run_agent_turn, just over JSON-dict events instead of
    attribute-style ones (see module docstring)."""
    saw_partial_text = False
    final_text = ""

    async for event in _get_engine().async_stream_query(
        message=user_text, user_id=user_id, session_id=session_id
    ):
        content = event.get("content") or {}
        parts = content.get("parts") or []
        for part in parts:
            if part.get("thought"):
                continue
            text_val = part.get("text")
            if not text_val:
                continue
            if event.get("partial"):
                saw_partial_text = True
                yield text_val
            else:
                final_text += text_val

    # Not just a defensive fallback in practice: verified against a real
    # deployed instance that async_stream_query currently returns each turn
    # as a single non-partial event, not progressive deltas like the local
    # Runner - so this path is the normal one for agent_engine, not an edge
    # case. Turns still work, but filler audio plays longer than on the
    # local runtime since first real TTS audio can't start until the whole
    # reply is ready. Deliberately left as-is - see README's "Known
    # limitations" for the tradeoff and what to look into if it matters.
    if not saw_partial_text and final_text:
        yield final_text
