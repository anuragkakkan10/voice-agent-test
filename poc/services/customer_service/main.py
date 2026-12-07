"""Mock Customer 360 service - stands in for a CRM + order-history join.

GET /customers/{shop_id}/context -> profile, region, credit limit, the
opt-out flag (a shop that has declined upsells repeatedly - see
wings_agent.py's guardrails), and its 10 most recently ordered SKUs. This
is the one lookup the voice pipeline prefetches eagerly at call start
(see wings_agent.create_call_session) instead of spending a mid-call tool
round-trip on it.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from common.db import get_pool
from common.latency import install

app = FastAPI(title="customer-service")
install(app, service_name="customer")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/customers/{shop_id}/context")
async def get_context(shop_id: str) -> dict:
    pool = await get_pool()
    async with pool.connection() as conn:
        shop = await (
            await conn.execute(
                "SELECT name, region, credit_limit, upsell_opt_out "
                "FROM shops WHERE shop_id = %s",
                (shop_id,),
            )
        ).fetchone()
        if shop is None:
            raise HTTPException(404, f"Unknown shop {shop_id!r}")

        history = await (
            await conn.execute(
                """
                SELECT p.sku, p.name, SUM(oi.quantity) AS total_qty, MAX(o.placed_at) AS last_ordered
                FROM order_items oi
                JOIN orders o ON o.order_id = oi.order_id
                JOIN products p ON p.sku = oi.sku
                WHERE o.shop_id = %s
                GROUP BY p.sku, p.name
                ORDER BY last_ordered DESC
                LIMIT 10
                """,
                (shop_id,),
            )
        ).fetchall()

    name, region, credit_limit, opt_out = shop
    return {
        "shop_id": shop_id,
        "name": name,
        "region": region,
        "credit_limit": float(credit_limit),
        "upsell_opt_out": opt_out,
        "recent_purchases": [
            {
                "sku": sku,
                "name": product_name,
                "total_qty": int(total_qty),
                "last_ordered": last_ordered.isoformat(),
            }
            for sku, product_name, total_qty, last_ordered in history
        ],
    }
