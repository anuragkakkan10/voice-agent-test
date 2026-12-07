"""Picks which agent implementation session.py talks to - the in-process
ADK Runner (agent/wings_agent.py) or the Vertex AI Agent Engine instance
deployed via terraform/ (agent/agent_engine_client.py) - based on
settings.agent_runtime. Mirrors providers/factory.py's STT/TTS provider
selection pattern; session.py only ever imports from here, never directly
from wings_agent or agent_engine_client.

Imports are deliberately conditional (not both eagerly imported) so
running with AGENT_RUNTIME=wings never requires agent_engine_client's
vertexai client setup, and vice versa.
"""
from __future__ import annotations

from ..config import settings

if settings.agent_runtime == "wings":
    from .wings_agent import create_call_session, live_runner, run_agent_turn
elif settings.agent_runtime == "agent_engine":
    from .agent_engine_client import create_call_session, run_agent_turn

    # No in-process agent exists for this runtime (it talks to an already-
    # deployed Agent Engine instance over the network) - Runner.run_live()
    # needs a local Agent/Runner pair to drive, so the Live pipeline simply
    # isn't available here. main.py checks for this and returns a clean
    # error rather than letting it be None deeper in the call.
    live_runner = None
else:
    raise ValueError(
        f"Unknown AGENT_RUNTIME {settings.agent_runtime!r} - expected "
        "'wings' or 'agent_engine'."
    )

__all__ = ["create_call_session", "run_agent_turn", "live_runner"]
