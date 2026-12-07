"""Mock product-knowledge RAG service - stands in for Vertex AI Search /
a managed vector search over spec sheets and marketing docs.

Uses pgvector + a small local sentence-transformers model (all-MiniLM-L6-v2,
384-dim) instead of a managed embedding API - keeps this whole datastore
layer runnable with zero cloud dependency, per the local-data/cloud-voice
split for this POC. Swapping to Vertex AI Search later is a real,
worthwhile comparison (managed vector search has a different latency and
recall profile) - not required to validate the conversation/latency shape.
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from common.db import get_pool
from common.latency import install

app = FastAPI(title="rag-service")
install(app, service_name="rag")

_model: SentenceTransformer | None = None


@app.on_event("startup")
async def _load_model() -> None:
    global _model
    # Loaded once at process startup (also warmed at image build time - see
    # the Dockerfile) so query-time latency reflects only embedding +
    # search, not a one-off model load mistaken for steady-state latency.
    _model = SentenceTransformer("all-MiniLM-L6-v2")


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


@app.post("/search")
async def search(payload: SearchRequest) -> dict:
    assert _model is not None
    embedding = _model.encode(payload.query).tolist()
    embedding_str = "[" + ",".join(f"{x:.6f}" for x in embedding) + "]"

    pool = await get_pool()
    async with pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT sku, title, chunk, 1 - (embedding <=> %s::vector) AS score
                FROM product_docs
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, payload.top_k),
            )
        ).fetchall()

    return {
        "results": [
            {"sku": sku, "title": title, "snippet": chunk, "score": float(score)}
            for sku, title, chunk, score in rows
        ]
    }
