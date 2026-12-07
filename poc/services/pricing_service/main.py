"""Mock pricing/promotions service - stands in for an ERP's pricing module.

GET /price?sku=...&quantity=... -> unit price at that quantity, applying
the best volume tier at or below the requested quantity, plus the next
tier up (if any) so the agent can decide whether a volume-tier upsell is
genuinely worth offering rather than inventing one.

GET /search?query=... -> real {sku, name} matches for a product name or
category, so an agent can resolve what a customer said into a real SKU
before calling /price or /stock. Lives here (not rag-service) because
this is a structured catalog lookup by name, not a semantic search over
unstructured spec-sheet text - added after a live test against
wings_agent.py showed the model inventing plausible-looking SKUs
(e.g. "BD18", "MERCED01") when it had no real lookup path for an item
outside the customer's own purchase history.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException

from common.db import get_pool
from common.latency import install

app = FastAPI(title="pricing-service")
install(app, service_name="pricing")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/price")
async def get_price(sku: str, quantity: int = 1) -> dict:
    pool = await get_pool()
    async with pool.connection() as conn:
        row = await (
            await conn.execute(
                "SELECT name, base_unit_price, currency FROM products WHERE sku = %s",
                (sku,),
            )
        ).fetchone()
        if row is None:
            raise HTTPException(404, f"Unknown SKU {sku!r}")
        name, base_price, currency = row

        tiers = await (
            await conn.execute(
                "SELECT min_qty, unit_price FROM price_tiers "
                "WHERE sku = %s ORDER BY min_qty",
                (sku,),
            )
        ).fetchall()

        promo = await (
            await conn.execute(
                "SELECT label, discount_pct FROM promotions "
                "WHERE sku = %s AND active_until >= CURRENT_DATE",
                (sku,),
            )
        ).fetchone()

    unit_price = float(base_price)
    for min_qty, tier_price in tiers:
        if quantity >= min_qty:
            unit_price = float(tier_price)

    next_tier = next(
        ((min_qty, float(tier_price)) for min_qty, tier_price in tiers if min_qty > quantity),
        None,
    )

    result = {
        "sku": sku,
        "name": name,
        "quantity": quantity,
        "unit_price": unit_price,
        "currency": currency,
        "next_tier_qty": next_tier[0] if next_tier else None,
        "next_tier_unit_price": next_tier[1] if next_tier else None,
    }
    if promo:
        result["active_promotion"] = {"label": promo[0], "discount_pct": float(promo[1])}
    return result


@app.get("/search")
async def search_products(query: str) -> dict:
    like = f"%{query}%"
    pool = await get_pool()
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT sku, name, category, product_line, base_unit_price, currency
                FROM products
                WHERE name ILIKE %s OR product_line ILIKE %s OR category ILIKE %s
                ORDER BY name
                LIMIT 10
                """,
                (like, like, like),
            )
        ).fetchall()
    return {
        "results": [
            {
                "sku": sku,
                "name": name,
                "category": category,
                "product_line": product_line,
                "base_unit_price": float(price),
                "currency": currency,
            }
            for sku, name, category, product_line, price, currency in rows
        ]
    }
