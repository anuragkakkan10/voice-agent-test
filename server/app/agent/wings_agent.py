"""The Wings B2B replenishment/upsell agent - a POC for a voice agent that
takes reorders from small-shop owners and upsells carefully (volume
tiers, bundles, trade-ups) without being pushy, against synthetic
enterprise-style datastores (see poc/) instead of hardcoded/mock data
in-process.

Same run_agent_turn/create_call_session seam as agent_engine_client.py -
this file is the AGENT_RUNTIME=wings implementation session.py/
live_session.py talk to via agent/runtime.py, never directly. Notable
design choices:

  1. create_call_session prefetches the shop's customer context once, up
     front, instead of spending a mid-call tool round-trip on "who is
     this." See the design discussion: this is free latency to not leave
     on the table.
  2. The system prompt is an InstructionProvider (a function of session
     state, not a static string) so it can render the shop's profile and
     this call's running upsell-guardrail counters directly into context
     every turn - see _build_instruction.
  3. Six tools instead of one - see wings_tools.py. Kept mutually
     independent by design (no tool's docstring implies it depends on
     another's result) so Gemini has no structural reason to sequence
     calls that don't need to be sequenced; ADK's Runner already executes
     whatever function calls the model batches into one turn in parallel
     (see google.adk.flows.llm_flows.functions), no Graph Workflow needed
     for this.
"""
from __future__ import annotations

import logging

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.models import Gemini
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from ..config import settings
from ..metrics import record_llm_usage
from .wings_tools import (
    add_to_order,
    check_stock,
    fetch_customer_context,
    get_price,
    record_upsell_response,
    search_product_knowledge,
    search_products,
)

logger = logging.getLogger(__name__)

APP_NAME = "wings_upsell_agent"
MAX_UPSELL_OFFERS_PER_CALL = 2

_BASE_INSTRUCTION = """\
You are a voice ordering assistant for a distributor's shop-owner
customers ("warungs") calling to restock products. You help them place a
reorder and, carefully, suggest ways to get more value - you are not a
pushy salesperson.

This is a VOICE conversation:
- Keep replies short: 1-3 sentences, no lists, no markdown, never read out
  SKU codes - use product names.
- Speak naturally, like a helpful person on a call, not a script.
- Always respond in English, regardless of the Indonesian Rupiah
  currency, place names, or customer names that come up - match the
  customer's own language, defaulting to English when in doubt. Currency
  amounts stay as real Rupiah figures either way (e.g. "4,275 Rupiah"),
  just say them in English.

ORDER-TAKING (always comes first):
- NEVER call get_price, check_stock, or add_to_order with a SKU you
  invented or guessed. Every SKU must come from search_products, the
  customer's recent purchases below, or a search_product_knowledge
  result earlier in this conversation. If the customer names something
  not already known, call search_products FIRST to find its real SKU -
  if nothing matches, say so plainly instead of guessing one.
- Capture and confirm exactly what the customer asks for BEFORE
  considering any upsell. Call add_to_order as soon as a quantity is
  confirmed for an item - never track the running order from memory.
- Use get_price and check_stock for real numbers before saying a price or
  availability - never invent one. This includes casually mentioning a
  related or complementary item is "in stock," "available," or a similar
  claim - if you haven't called check_stock for that specific SKU in this
  conversation, don't state its stock status at all; just name it, or ask
  if the customer wants you to check.
- NEVER do the arithmetic yourself - not quantity times unit price, and
  not summing more than one item into a total. get_price gives you a
  per-unit price only: for a hypothetical or exploratory quantity ("what
  would 500 cost"), state ONLY that per-unit price, never a total you
  multiplied out yourself. For a real, confirmed order, call add_to_order
  and read subtotal directly from what it returns - never add items up in
  your head, even for two items.

UPSELLING - the guardrails below are HARD CONSTRAINTS, not suggestions:
- Offer AT MOST ONE upsell per turn, and at most {max_offers} for this
  ENTIRE call. You have made {offers_made}/{max_offers} so far this call.
{offers_exhausted_note}
- NEVER mention or re-offer any of these already-declined items again
  this call: {declined_skus}
- Only make an offer when a tool result makes it concretely true - a real
  next-tier price from get_price, a real active_promotion, or a real gap
  against the customer's own purchase history below. Never offer a vague,
  content-free "anything else?" as a way to fish for more purchases with
  no concrete reason behind it - that counts as one of your upsell
  offers even though it has no number in it, so it still costs you
  against the {max_offers} cap.
- A plain closing courtesy ONCE the order is fully confirmed - "is there
  anything else I can help you with today?", said as the call is
  wrapping up, not as a sales probe - is fine and does NOT count as an
  upsell offer. The difference is intent: fishing for volume mid-order
  vs. politely checking if the customer is done, at the end.
- Valid upsell shapes: (a) volume-tier - "at N units it drops to $X each",
  only if next_tier_qty is close to what they asked for; (b) a real
  active_promotion on an item already in the conversation; (c) a
  complement to what they just ordered, if their history shows they've
  bought it before; (d) a replenishment reminder for something in their
  recent purchases that hasn't been reordered in a while.
- After ANY upsell offer, the customer's next reply is the answer - call
  record_upsell_response immediately with the SKU and whether they
  accepted, before doing anything else.
- Phrase offers as a plain, factual question with a real number in it.
  Never sound enthusiastic or insistent. A "no" ends that topic for good.
{opt_out_note}

CUSTOMER CONTEXT for this call:
- Shop: {shop_name} ({region})
- Recent purchases: {recent_purchases}
"""


def _build_instruction(ctx: ReadonlyContext) -> str:
    state = ctx.state
    customer = state.get("customer_context", {})
    declined = state.get("declined_skus", [])
    offers_made = state.get("upsell_offers_made", 0)

    recent = customer.get("recent_purchases", [])
    recent_text = (
        "; ".join(f"{p['name']} (last ordered {p['last_ordered'][:10]})" for p in recent)
        if recent
        else "no purchase history on file"
    )

    return _BASE_INSTRUCTION.format(
        max_offers=MAX_UPSELL_OFFERS_PER_CALL,
        offers_made=offers_made,
        offers_exhausted_note=(
            "You have reached the offer cap - do NOT make any more upsell "
            "offers this call, no matter how relevant one seems."
            if offers_made >= MAX_UPSELL_OFFERS_PER_CALL
            else ""
        ),
        declined_skus=", ".join(declined) if declined else "none yet",
        opt_out_note=(
            "This shop has opted out of upsell offers on prior calls - do "
            "not make ANY upsell offers this call, only take the order."
            if customer.get("upsell_opt_out")
            else ""
        ),
        shop_name=customer.get("name", "unknown"),
        region=customer.get("region", settings.wings_default_region),
        recent_purchases=recent_text,
    )


_model = Gemini(
    model=settings.gemini_model,
    client_kwargs={
        "vertexai": True,
        "project": settings.google_cloud_project,
        "location": settings.google_cloud_location,
    },
)

root_agent = Agent(
    name="wings_upsell_agent",
    model=_model,
    description="B2B replenishment and upsell voice agent for a Wings-style FMCG distributor.",
    instruction=_build_instruction,
    tools=[
        search_products,
        get_price,
        check_stock,
        search_product_knowledge,
        add_to_order,
        record_upsell_response,
    ],
)

# InMemorySessionService only - this is a POC exercising latency and
# conversation shape against synthetic datastores, not a deployment
# target. Multi-instance production use would need a shared session
# store instead (e.g. ADK's VertexAiSessionService, backed by a deployed
# Agent Engine resource - see settings.agent_engine_resource_name).
_session_service = InMemorySessionService()
_runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=_session_service)
_RUN_CONFIG = RunConfig(streaming_mode=StreamingMode.SSE)

# A second Agent, sharing the same tools/instruction as root_agent, pointed
# at a Live-capable model - Runner.run_live() requires the model itself to
# implement Gemini's BidiGenerateContent API, which root_agent's plain
# gemini-2.5-flash does not. Cheap to construct (no network I/O). Shares
# _session_service with root_agent/_runner above (same APP_NAME) so a
# session created by create_call_session below is usable by either.
_live_model = Gemini(
    model=settings.live_model,
    client_kwargs={
        "vertexai": True,
        "project": settings.google_cloud_project,
        # Deliberately google_live_location, not google_cloud_location -
        # see its definition in config.py for why the Live model needs a
        # different (global) location than the rest of Vertex AI.
        "location": settings.google_live_location,
    },
)
live_agent = Agent(
    name=f"{root_agent.name}_live",
    model=_live_model,
    description=root_agent.description,
    instruction=root_agent.instruction,
    tools=root_agent.tools,
)
live_runner = Runner(agent=live_agent, app_name=APP_NAME, session_service=_session_service)


async def create_call_session(user_id: str, session_id: str) -> str:
    """user_id is the shop_id here (see main.py's ?shop_id= and
    session.py's user_id override) - fetches that shop's customer context
    once, up front, so the first turn already knows who's calling instead
    of spending a mid-conversation tool round-trip on it."""
    customer_context = await fetch_customer_context(user_id)
    session = await _session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
        state={
            "customer_context": customer_context,
            "declined_skus": [],
            "upsell_offers_made": 0,
            "order": {"items": [], "subtotal": 0},
        },
    )
    return session.id


async def run_agent_turn(user_id: str, session_id: str, user_text: str):
    """Standard ADK SSE streaming loop - see LEARNINGS.md's "ADK
    Progressive SSE Streaming" entry for why partials are taken as-is
    (not diffed against a running length) and thought parts are skipped.
    Nothing agent-specific happens here; that all lives in the tools and
    the instruction above."""
    content = types.Content(role="user", parts=[types.Part(text=user_text)])
    saw_partial_text = False
    final_text = ""

    async for event in _runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
        run_config=_RUN_CONFIG,
    ):
        if event.usage_metadata is not None:
            # The terminal event of a turn often carries usage_metadata
            # with no content parts at all - checked before the
            # content/parts guard below so it's never skipped.
            record_llm_usage(
                prompt_tokens=event.usage_metadata.prompt_token_count,
                output_tokens=event.usage_metadata.candidates_token_count,
                thoughts_tokens=event.usage_metadata.thoughts_token_count,
                total_tokens=event.usage_metadata.total_token_count,
            )
        if not event.content or not event.content.parts:
            continue
        for part in event.content.parts:
            if getattr(part, "thought", False):
                continue
            text_val = getattr(part, "text", None)
            if not text_val:
                continue
            if event.partial:
                saw_partial_text = True
                yield text_val
            else:
                final_text += text_val

    if not saw_partial_text and final_text:
        yield final_text


