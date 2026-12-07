"""Shared async Postgres connection pool for the mock datastore services.

All four services point at the same Postgres container in this POC (see
docker-compose.yml) but only ever touch their own tables - simulating
"separate enterprise systems" through separate schemas-by-convention and
independent latency profiles, without the operational overhead of four
actual database instances. Splitting into real separate instances later
is a one-line DATABASE_URL change per service, not a redesign.
"""
from __future__ import annotations

import os

from psycopg_pool import AsyncConnectionPool

_pool: AsyncConnectionPool | None = None


def _dsn() -> str:
    return os.environ.get(
        "DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/wings_poc"
    )


async def get_pool() -> AsyncConnectionPool:
    global _pool
    if _pool is None:
        _pool = AsyncConnectionPool(_dsn(), open=False, min_size=1, max_size=10)
        await _pool.open()
    return _pool
