"""FastAPI service: /query (RAG) + /health (monitoring probe)."""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import config

logging.basicConfig(level=logging.INFO)


def _store_populated() -> bool:
    """Deferred import: keeps /health usable without the heavy RAG stack."""
    try:
        from app.retrieval import store_is_populated

        return store_is_populated()
    except Exception:  # noqa: BLE001 - deps absent or store missing
        return False

app = FastAPI(title="MLOps RAG Platform", version=config.config_version)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)


class QueryResponse(BaseModel):
    answer: str
    groundedness: float
    precision: float
    iterations: int
    sources: list[str]
    store_empty: bool


@app.get("/health")
def health() -> dict:
    """Liveness + readiness. Used by Step 2 (Azure) and Step 4 (monitoring)."""
    return {
        "status": "ok",
        "version": config.config_version,
        "store_populated": _store_populated(),
        "openai_key_present": bool(os.getenv("OPENAI_API_KEY")),
        "config": config.public_dict(),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")
    # Import here so the module loads even without the key (health check works).
    from app.agent import answer

    try:
        result = answer(req.query)
    except Exception as e:  # noqa: BLE001
        logging.exception("query failed")
        raise HTTPException(status_code=500, detail=str(e)) from e
    return QueryResponse(**result)
