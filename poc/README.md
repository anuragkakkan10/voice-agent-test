# Wings upsell-agent POC: mock enterprise datastores

Synthetic replacement for a real enterprise's ERP/CRM/product-knowledge
systems, so `server/app/agent/wings_agent.py` can be exercised for
conversation quality *and* latency without access to any real company's
data. Runs entirely on your machine (Postgres + pgvector, four small
FastAPI services) - the voice pipeline itself still needs real GCP
credentials for STT/TTS/Gemini, that split is intentional (see the
design discussion in-session: cloud-for-voice, local-for-data).

Every service injects artificial latency (and, optionally, occasional
failures) via `services/common/latency.py` - that's the actual point.
Fake data behind an instant in-memory dict would prove nothing about
whether this agent's multi-tool-call shape holds up once real network
hops are involved.

## 1. Start the datastores

```bash
cd poc
docker compose up -d --build
```

This brings up Postgres (with pgvector) and the four services:

| Service | Port | Stands in for |
|---|---|---|
| `pricing-service` | 8101 | ERP pricing/promotions module |
| `inventory-service` | 8102 | Warehouse/ERP stock feed |
| `customer-service` | 8103 | CRM + order-history join ("Customer 360") |
| `rag-service` | 8104 | Managed vector search over product spec sheets |

## 2. Seed synthetic data

```bash
pip install -r data_gen/requirements.txt   # first time only
python data_gen/generate.py
```

Seeds 30 SKUs (3 pack-size variants each) across 10 invented FMCG product lines, 2,000 synthetic
shops with power-law-distributed order history (a few high-frequency
shops, a long tail of occasional ones - real customer bases aren't
uniform, and this is what makes cache-hit-rate a real thing to measure
later), and embeds each product line's spec sheet into `rag-service`'s
pgvector index using a local `sentence-transformers` model (downloads
~90MB on first run, no cloud call).

Sanity-check it worked:

```bash
curl "http://localhost:8101/price?sku=WG-011&quantity=12"
curl "http://localhost:8103/customers/shop-00001/context"
curl -X POST http://localhost:8104/search -H 'content-type: application/json' \
  -d '{"query": "which soap comes in a bulk pack"}'
```

## 3. Run the voice pipeline against it

```bash
cd ../server
# .env: AGENT_RUNTIME=wings, plus your usual GCP creds for STT/TTS/Gemini
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000` with a `shop_id` so the agent has a real
customer to prefetch context for, e.g. by connecting the WS client with
`?shop_id=shop-00001` (any id from `shop-00000` to `shop-01999` - see
`NUM_SHOPS` in `generate.py`). Without `shop_id`, the pipeline falls back
to a random per-call id, which `customer-service` won't recognize (404 on
`get_customer_context` inside `fetch_customer_context` -> the agent
starts the call with an empty customer context instead of crashing, so
you can still test the ordering flow, just without personalization).

## 4. What to actually look at

Every turn logs a `"turn"` JSON line (see `app/metrics.py`) with a
`tool_calls` array: `[{name, duration_ms, started_at_s, ok}, ...]`.
`started_at_s` is relative to the turn's start, so two tool calls with
overlapping `[started_at_s, started_at_s + duration_ms]` ranges is the
empirical proof Gemini batched them into one parallel round (see the
`handle_function_call_list_async` discussion) - non-overlapping ranges
mean they were sequential, whatever the instruction says to encourage
batching.

```bash
# assuming you're piping server logs through jq
grep '"event": "turn"' | jq '{turn_index, response_ttfa_s, tool_calls}'
```

Latency knobs to experiment with (either edit `poc/.env.example` -> `.env`
and re-`up`, or export before `docker compose up`):

- Raise `PRICING_LATENCY_MS`/`INVENTORY_LATENCY_MS` toward 400-800ms to
  simulate a slow legacy ERP and see how much it costs a turn.
- Set `RAG_ERROR_RATE=0.2` and confirm the agent says something like "let
  me get back to you on that" instead of hanging or erroring the turn.
- Compare a `shop_id` with a long `recent_purchases` history against one
  with none, to see how upsell offers change with real purchase context.

## Known simplifications (it's a POC)

- All four services share one Postgres instance/schema rather than four
  genuinely separate systems - the injected latency middleware is what
  actually matters for the latency question; splitting into real separate
  instances later is a one-line `DATABASE_URL` change per service.
- `rag-service` uses a small local embedding model (`all-MiniLM-L6-v2`)
  instead of a managed vector search API - keeps this layer fully local;
  swapping to Vertex AI Search is a real, separate latency/recall
  comparison worth doing once the conversation shape is validated, not a
  prerequisite for it.
- Product/brand names and spec sheets are invented, not real Wings data -
  standing in for an enterprise catalog we don't have access to.
- No outbound/telephony - this POC assumes a webapp voice client, per the
  session's design decision.
