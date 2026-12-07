"""HTTP clients for the poc/ mock enterprise datastores, used by
wings_agent.py's tools.

Every call is timed and reported onto the current turn's TurnMetrics (see
app/metrics.py's record_tool_call/current_turn) - this is what makes each
turn's structured log line show exactly which datastore calls ran, how
long each took, and whether they overlapped, which is the empirical
answer to whether Gemini actually batched independent function calls into
one parallel round (see google.adk.flows.llm_flows.functions
.handle_function_call_list_async, which asyncio.gathers whatever function
calls the model emitted in a single turn - it can only parallelize what
the model actually asks for together).

All six tool functions here (search_products, get_price, check_stock,
search_product_knowledge, add_to_order, record_upsell_response) are
exactly what gets exposed to the model via ADK's automatic function-
calling schema generation from type hints + docstring - keep both
accurate, since the model only ever sees these.

Alongside record_tool_call above, tool calls also optionally report full
args/result via record_tool_call_detail - a no-op on every real call
(nothing arms it there), used only by evals/run_scenarios.py so
evals/judge.py can grade against actual tool outputs, not just names.
See that function's docstring for why this is a separate mechanism from
the production metrics path.
"""
from __future__ import annotations

import time

import httpx
from google.adk.tools import ToolContext

from ..config import settings
from ..metrics import record_tool_call, record_tool_call_detail

_client = httpx.AsyncClient(timeout=5.0)

_ORDER_STATE_KEY = "order"


async def _timed_request(tool_name: str, method: str, url: str, *, args: dict, **kwargs) -> dict:
    start = time.monotonic()
    ok = True
    result: dict = {}
    try:
        resp = await _client.request(method, url, **kwargs)
        resp.raise_for_status()
        result = resp.json()
        return result
    except httpx.HTTPError as exc:
        ok = False
        # Returned to the model as data, not raised - a flaky mock
        # datastore should produce a turn where the agent says "let me
        # get back to you on that," not a crashed turn. See the design
        # discussion: graceful degradation matters more than the happy
        # path once a real ERP is involved.
        result = {"error": f"{tool_name} lookup failed: {exc}"}
        return result
    finally:
        record_tool_call(tool_name, duration_s=time.monotonic() - start, ok=ok)
        record_tool_call_detail(tool_name, args=args, result=result)


async def _timed_get(tool_name: str, url: str, params: dict) -> dict:
    return await _timed_request(tool_name, "GET", url, args=params, params=params)


async def _timed_post(tool_name: str, url: str, json_body: dict) -> dict:
    return await _timed_request(tool_name, "POST", url, args=json_body, json=json_body)


async def fetch_customer_context(shop_id: str) -> dict:
    """Not an agent tool - called once from wings_agent.create_call_session
    to prefetch the shop's profile before the first turn, so it never
    costs a mid-conversation round trip. Kept in this module (rather than
    inlined in wings_agent.py) so its timing goes through the same
    _timed_get/record_tool_call path as every other datastore call."""
    return await _timed_get(
        "get_customer_context",
        f"{settings.wings_customer_service_url}/customers/{shop_id}/context",
        {},
    )


async def search_products(query: str) -> dict:
    """Search the distributor's product catalog by name or category to find
    the real SKU for something a customer described in words (e.g.
    "detergent" or "toothpaste"). ALWAYS call this before get_price,
    check_stock, or add_to_order for any item whose SKU isn't already
    known from the customer's recent purchases or an earlier result in
    this conversation - never guess or invent a SKU code.

    Args:
        query: A short product name or category description.

    Returns:
        A dict with `results`: a list of {sku, name, category,
        product_line, base_unit_price, currency}. If empty, tell the
        customer nothing matched rather than inventing a product.
    """
    return await _timed_get(
        "search_products",
        f"{settings.wings_pricing_service_url}/search",
        {"query": query},
    )


async def get_price(sku: str, quantity: int) -> dict:
    """Look up the price for a SKU at a given order quantity.

    Args:
        sku: The product SKU code.
        quantity: The quantity the customer is considering ordering.

    Returns:
        A dict with unit_price, currency, and - if a better volume-tier
        price exists just above the requested quantity -
        next_tier_qty/next_tier_unit_price. Only offer a volume-tier
        upsell when next_tier_qty is genuinely close to the requested
        quantity; never invent a discount that isn't in this response.
        May also include active_promotion if one is running on this SKU.
    """
    return await _timed_get(
        "get_price",
        f"{settings.wings_pricing_service_url}/price",
        {"sku": sku, "quantity": quantity},
    )


async def check_stock(sku: str, region: str) -> dict:
    """Check regional stock availability for a SKU.

    Args:
        sku: The product SKU code.
        region: The customer's region (from their customer context).

    Returns:
        A dict with in_stock (bool) and quantity_available.
    """
    return await _timed_get(
        "check_stock",
        f"{settings.wings_inventory_service_url}/stock",
        {"sku": sku, "region": region},
    )


async def search_product_knowledge(query: str) -> dict:
    """Search product spec sheets and marketing material for descriptive
    information the structured catalog doesn't have - ingredients, usage,
    positioning, what makes one variant different from another. Do not use
    this for price or stock questions; use get_price/check_stock instead.

    Args:
        query: A natural-language description of what the customer wants
            to know.

    Returns:
        A dict with `results`: a list of {sku, title, snippet, score}.
    """
    return await _timed_post(
        "search_product_knowledge",
        f"{settings.wings_rag_service_url}/search",
        {"query": query, "top_k": 3},
    )


async def add_to_order(sku: str, quantity: int, tool_context: ToolContext) -> dict:
    """Add or update a line item in the current call's running order.
    Always call this immediately after the customer confirms a quantity
    for an item - never track the order total from memory of the
    conversation alone.

    Args:
        sku: The product SKU code being ordered.
        quantity: The confirmed quantity for this SKU (replaces any
            previous quantity for the same SKU in this call).

    Returns:
        The updated order summary: {items: [...], subtotal}. If the SKU
        couldn't be priced, returns {error: ...} instead and does NOT add
        anything - never tell the customer an item was added when this
        happens; re-verify the SKU and try again.
    """
    start = time.monotonic()
    price_info = await get_price(sku, quantity)
    if "unit_price" not in price_info:
        # get_price failed (invalid/unknown SKU, or the pricing service
        # errored) - CONFIRMED LIVE: silently defaulting to a $0
        # unit_price here let an invalid SKU get added to the order with
        # a bogus zero subtotal, reported to the customer as a real,
        # successful add. Refuse instead, so the model sees a clear
        # error and can recover (e.g. re-resolving the SKU via
        # search_products) rather than confidently reporting a
        # fabricated total.
        record_tool_call("add_to_order", duration_s=time.monotonic() - start, ok=False)
        record_tool_call_detail("add_to_order", args={"sku": sku, "quantity": quantity}, result=price_info)
        return {
            "error": (
                f"Could not price SKU {sku!r} ({price_info.get('error', 'no unit_price returned')}) "
                "- item NOT added. Do not tell the customer this was added or state a price for it; "
                "re-check the SKU (e.g. via search_products) before trying again."
            )
        }
    unit_price = price_info["unit_price"]

    order = dict(tool_context.state.get(_ORDER_STATE_KEY, {"items": [], "subtotal": 0}))
    items_by_sku = {item["sku"]: item for item in order.get("items", [])}
    items_by_sku[sku] = {"sku": sku, "quantity": quantity, "unit_price": unit_price}
    order["items"] = list(items_by_sku.values())
    order["subtotal"] = round(sum(i["quantity"] * i["unit_price"] for i in order["items"]), 2)
    tool_context.state[_ORDER_STATE_KEY] = order

    record_tool_call("add_to_order", duration_s=time.monotonic() - start, ok=True)
    record_tool_call_detail("add_to_order", args={"sku": sku, "quantity": quantity}, result=order)
    return order


async def record_upsell_response(sku: str, accepted: bool, tool_context: ToolContext) -> dict:
    """Record whether the customer accepted or declined an upsell offer.
    Call this immediately after the customer responds to ANY upsell
    suggestion (volume tier, bundle, trade-up, threshold, etc.) - this is
    required, not optional: it's what stops the agent from re-pitching a
    declined item or exceeding the offer cap for this call.

    Args:
        sku: The SKU that was offered.
        accepted: Whether the customer accepted the offer.

    Returns:
        A dict with the running declined_skus list and upsell_offers_made
        count for this call.
    """
    if not accepted:
        declined = list(tool_context.state.get("declined_skus", []))
        if sku not in declined:
            declined.append(sku)
        tool_context.state["declined_skus"] = declined

    offers_made = tool_context.state.get("upsell_offers_made", 0) + 1
    tool_context.state["upsell_offers_made"] = offers_made

    result = {
        "declined_skus": tool_context.state.get("declined_skus", []),
        "upsell_offers_made": offers_made,
    }
    # No real I/O here (state-only), so no duration worth timing - but the
    # call itself is worth recording: this is exactly what evals/judge.py
    # (and a human reading the metrics log) needs to confirm the upsell-
    # guardrail bookkeeping actually happened, not just that the agent
    # said the right words.
    record_tool_call("record_upsell_response", duration_s=0.0, ok=True)
    record_tool_call_detail(
        "record_upsell_response", args={"sku": sku, "accepted": accepted}, result=result
    )
    return result
