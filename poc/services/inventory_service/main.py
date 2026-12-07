"""Mock regional inventory service - stands in for a warehouse/ERP stock feed.

GET /stock?sku=...&region=... -> availability in that region only. A SKU
with no row for a region is treated as out of stock there rather than an
error, matching how a real inventory feed usually behaves (absence means
zero, not unknown).
"""
from __future__ import annotations

from fastapi import FastAPI

from common.db import get_pool
from common.latency import install

app = FastAPI(title="inventory-service")
install(app, service_name="inventory")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/stock")
async def check_stock(sku: str, region: str) -> dict:
    pool = await get_pool()
    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT quantity_available FROM inventory WHERE sku = %s AND region = %s",
                (sku, region),
            )
        ).fetchone()

    quantity = row[0] if row else 0
    return {
        "sku": sku,
        "region": region,
        "in_stock": quantity > 0,
        "quantity_available": quantity,
    }
