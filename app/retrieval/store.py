"""Vector store + retrieval.

Handles the "No persisted store" cold-start case decided in handoff:
- If a Chroma collection exists on disk, load it.
- If not, the store is empty; /query returns a clear "store not ingested" signal
  rather than crashing. Build it via `python -m app.retrieval.ingest`.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import config

log = logging.getLogger("retrieval")


@lru_cache(maxsize=1)
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=config.embedding_model)


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    os.makedirs(config.chroma_dir, exist_ok=True)
    return Chroma(
        collection_name=config.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=config.chroma_dir,
    )


def store_is_populated() -> bool:
    try:
        return get_vectorstore()._collection.count() > 0
    except Exception:  # noqa: BLE001 - cold start / missing collection
        return False


def _maybe_rerank(query: str, docs: List[Document]) -> List[Document]:
    if not config.use_reranker or not docs:
        return docs[: config.rerank_top_n]
    try:
        from sentence_transformers import CrossEncoder

        ce = _get_cross_encoder()
        pairs = [(query, d.page_content) for d in docs]
        scores = ce.predict(pairs)
        ranked = [d for _, d in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)]
        return ranked[: config.rerank_top_n]
    except Exception as e:  # noqa: BLE001 - degrade gracefully if model unavailable
        log.warning("Reranker unavailable (%s); falling back to similarity order", e)
        return docs[: config.rerank_top_n]


@lru_cache(maxsize=1)
def _get_cross_encoder():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.reranker_model)


def retrieve(query: str) -> List[Document]:
    """Similarity search + optional cross-encoder rerank."""
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=config.top_k)
    return _maybe_rerank(query, docs)
