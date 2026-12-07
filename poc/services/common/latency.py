"""Injects artificial delay (and, optionally, occasional failures) into
every request a mock service handles, so it behaves like a real ERP/CRM/
vector-search backend under load instead of an instant in-memory lookup.

This is the entire point of mocking these datastores locally instead of
just using Python dicts: latency (and its variance/tail, and its failure
modes) is the thing we're actually trying to learn about before this
agent ever touches a real enterprise backend. Every knob is env-driven so
a latency profile can be tuned per experiment without touching code.
"""
from __future__ import annotations

import asyncio
import os
import random

from starlette.types import ASGIApp, Receive, Scope, Send


class SimulatedLatencyMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        mean_ms: float,
        jitter_ms: float,
        error_rate: float,
    ) -> None:
        self.app = app
        self.mean_ms = mean_ms
        self.jitter_ms = jitter_ms
        self.error_rate = error_rate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        delay_ms = max(0.0, random.gauss(self.mean_ms, self.jitter_ms))
        await asyncio.sleep(delay_ms / 1000)

        if self.error_rate and random.random() < self.error_rate:
            # A real enterprise integration will be flaky sometimes - an
            # agent that's only ever been tested against a happy path will
            # hang or crash a turn the first time a real ERP times out.
            await send(
                {
                    "type": "http.response.start",
                    "status": 503,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": b'{"error":"simulated upstream failure"}',
                }
            )
            return

        await self.app(scope, receive, send)


def install(app, *, service_name: str) -> None:
    """Reads `<SERVICE_NAME>_LATENCY_MS` etc. (falling back to
    `SIMULATED_LATENCY_MS` etc.) and registers the middleware."""
    prefix = service_name.upper()

    def _float_env(specific: str, generic: str, default: str) -> float:
        return float(os.environ.get(specific, os.environ.get(generic, default)))

    app.add_middleware(
        SimulatedLatencyMiddleware,
        mean_ms=_float_env(f"{prefix}_LATENCY_MS", "SIMULATED_LATENCY_MS", "150"),
        jitter_ms=_float_env(f"{prefix}_LATENCY_JITTER_MS", "SIMULATED_LATENCY_JITTER_MS", "40"),
        error_rate=_float_env(f"{prefix}_ERROR_RATE", "SIMULATED_ERROR_RATE", "0.0"),
    )
